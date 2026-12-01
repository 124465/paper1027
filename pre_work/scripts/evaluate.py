import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large,
    lraspp_mobilenet_v3_large,
)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.rugd_dataset import RUGDDataset, read_split_file
from navigation.label_mapping import (
    apply_lookup,
    build_navigation_lookups,
    get_binary_traversable_map,
    load_navigation_config,
)
from navigation.metrics import (
    compute_binary_metrics_from_counts,
    init_confusion,
    summarize_multiclass_confusion,
    update_multiclass_confusion,
)
from utils.segmentation import (
    build_label_map,
    compute_segmentation_metrics,
    save_json,
    unwrap_model_output,
    update_confusion_matrix,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a RUGD segmentation checkpoint")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "segmentation_baseline" / "best_model.pt"
    )
    parser.add_argument(
        "--navigation-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "navigation_label_map.json"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-file", type=Path, default=None)
    return parser.parse_args()


def build_model(model_name, num_classes):
    if model_name == "deeplabv3":
        return deeplabv3_mobilenet_v3_large(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes,
        )

    return lraspp_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
    )


def evaluate(model, loader, criterion, device, num_classes, ignore_index, navigation_config, label_values):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    nav_lookups = None
    raw_lookup = None
    nav_confusion = None
    binary_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    if navigation_config is not None:
        nav_lookups = build_navigation_lookups(navigation_config, label_values=label_values)
        raw_lookup = torch.tensor(label_values, dtype=torch.long)
        nav_confusion = init_confusion(len(navigation_config["nav_class_ids"]))

    with torch.inference_mode():
        for images, masks in tqdm(loader, desc="eval", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = unwrap_model_output(model(images))
            loss = criterion(logits, masks)
            preds = torch.argmax(logits, dim=1).cpu()

            update_confusion_matrix(
                confusion_matrix,
                preds,
                masks.cpu(),
                num_classes=num_classes,
                ignore_index=ignore_index,
            )

            total_loss += loss.item()
            total_batches += 1

            if nav_lookups is not None:
                pred_raw = raw_lookup[preds]
                target_raw = torch.full_like(masks.cpu(), fill_value=ignore_index)
                valid_target = (masks.cpu() >= 0) & (masks.cpu() < len(raw_lookup))
                if torch.any(valid_target):
                    target_raw[valid_target] = raw_lookup[masks.cpu()[valid_target]]

                pred_nav = apply_lookup(
                    pred_raw,
                    nav_lookups["nav_class"],
                    fallback_value=navigation_config["nav_class_ids"].get("unknown", 3),
                )
                target_nav = apply_lookup(
                    target_raw,
                    nav_lookups["nav_class"],
                    fallback_value=navigation_config["nav_class_ids"].get("unknown", 3),
                )
                update_multiclass_confusion(
                    nav_confusion,
                    pred_nav,
                    target_nav,
                    num_classes=len(navigation_config["nav_class_ids"]),
                    ignore_index=navigation_config["nav_class_ids"].get("unknown", 3),
                )

                pred_trav = get_binary_traversable_map(pred_nav, navigation_config)
                target_trav = get_binary_traversable_map(target_nav, navigation_config)
                valid = target_trav != 255
                if torch.any(valid):
                    pred_positive = pred_trav[valid] == 1
                    target_positive = target_trav[valid] == 1
                    binary_counts["tp"] += int(torch.sum(pred_positive & target_positive))
                    binary_counts["fp"] += int(torch.sum(pred_positive & (~target_positive)))
                    binary_counts["fn"] += int(torch.sum((~pred_positive) & target_positive))
                    binary_counts["tn"] += int(torch.sum((~pred_positive) & (~target_positive)))

    metrics = compute_segmentation_metrics(confusion_matrix)
    metrics["loss"] = total_loss / max(total_batches, 1)
    if nav_confusion is not None:
        metrics["navigation"] = {
            "nav_class_metrics": summarize_multiclass_confusion(nav_confusion),
            "traversability_metrics": compute_binary_metrics_from_counts(
                binary_counts["tp"],
                binary_counts["fp"],
                binary_counts["fn"],
                binary_counts["tn"],
            ),
        }
    return metrics


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    model_name = checkpoint["model_name"]
    label_values = checkpoint["label_values"]
    ignore_index = checkpoint.get("ignore_index", 255)
    image_size = checkpoint.get("image_size", 512)
    label_map = build_label_map(label_values)

    split_path = args.split or (args.data_root / "val.txt")
    sample_ids = read_split_file(split_path)

    dataset = RUGDDataset(
        sample_ids,
        img_dir=str(args.data_root / "images"),
        mask_dir=str(args.data_root / "masks"),
        size=image_size,
        label_map=label_map,
        ignore_index=ignore_index,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(model_name, num_classes=len(label_values)).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    navigation_config = None
    if args.navigation_config.exists():
        navigation_config = load_navigation_config(args.navigation_config)

    metrics = evaluate(
        model,
        loader,
        criterion,
        args.device,
        num_classes=len(label_values),
        ignore_index=ignore_index,
        navigation_config=navigation_config,
        label_values=label_values,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "split": str(split_path),
        "num_samples": len(sample_ids),
        "model": model_name,
        "num_classes": len(label_values),
        "label_values": label_values,
        "metrics": metrics,
    }

    print(
        f"loss={metrics['loss']:.4f}, "
        f"pixel_acc={metrics['pixel_accuracy']:.4f}, "
        f"mIoU={metrics['mean_iou']:.4f}"
    )
    if "navigation" in metrics:
        nav_metrics = metrics["navigation"]["traversability_metrics"]
        print(
            f"traversability_acc={nav_metrics['accuracy']:.4f}, "
            f"traversability_iou={nav_metrics['iou']:.4f}"
        )

    output_file = args.output_file or args.checkpoint.with_name("eval_metrics.json")
    save_json(output_file, result)


if __name__ == "__main__":
    main()
