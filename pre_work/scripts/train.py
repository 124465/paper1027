import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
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
from utils.segmentation import (
    build_label_map,
    compute_segmentation_metrics,
    rugd_active_label_values,
    save_json,
    unwrap_model_output,
    update_confusion_matrix,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a RUGD segmentation baseline")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    parser.add_argument("--train-split", type=Path, default=None)
    parser.add_argument("--val-split", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument(
        "--model",
        choices=("lraspp", "deeplabv3"),
        default="lraspp"
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "segmentation_baseline")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def build_dataloaders(args, label_map):
    data_root = args.data_root
    train_split = args.train_split or (data_root / "train.txt")
    val_split = args.val_split or (data_root / "val.txt")

    train_ids = read_split_file(train_split)
    val_ids = read_split_file(val_split)

    train_set = RUGDDataset(
        train_ids,
        img_dir=str(data_root / "images"),
        mask_dir=str(data_root / "masks"),
        size=args.image_size,
        label_map=label_map,
        ignore_index=args.ignore_index,
    )
    val_set = RUGDDataset(
        val_ids,
        img_dir=str(data_root / "images"),
        mask_dir=str(data_root / "masks"),
        size=args.image_size,
        label_map=label_map,
        ignore_index=args.ignore_index,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_ids, val_ids, train_loader, val_loader


def infer_label_map(mask_dir, sample_ids, ignore_index):
    """Build the single source of truth for label encoding.

    Returns ``(label_values, label_map)`` where ``label_values[i]`` is the raw
    RUGD class id of training index ``i`` (void excluded).  ``label_map`` maps
    raw id -> training index and is passed to :class:`RUGDDataset`, which must
    NOT apply any additional offset of its own.

    The previous implementation fed the dataset a map produced from *all*
    observed ids (including void) while the dataset also subtracted one from
    every raw id, so labels were shifted twice and the trained model learned a
    scrambled class assignment (val mIoU collapsed to ~0.002).
    """
    label_values = rugd_active_label_values(mask_dir, sample_ids, ignore_index=ignore_index)
    if not label_values:
        raise RuntimeError("No valid labels were found in the training split")
    return label_values, build_label_map(label_values)


def run_epoch(model, loader, criterion, optimizer, device, num_classes, ignore_index, training):
    model.train(training)
    total_loss = 0.0
    total_batches = 0
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    progress = tqdm(loader, desc="train" if training else "val", leave=False)
    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            logits = unwrap_model_output(model(images))
            loss = criterion(logits, masks)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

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
        progress.set_postfix(loss=f"{loss.item():.4f}")

    metrics = compute_segmentation_metrics(confusion_matrix)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics


def save_checkpoint(file_path, model, optimizer, epoch, best_metric, args, label_values):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_mean_iou": best_metric,
            "label_values": label_values,
            "ignore_index": args.ignore_index,
            "image_size": args.image_size,
        },
        file_path,
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_split = args.train_split or (args.data_root / "train.txt")
    train_ids = read_split_file(train_split)
    label_values, label_map = infer_label_map(
        args.data_root / "masks",
        train_ids,
        ignore_index=args.ignore_index,
    )

    train_ids, val_ids, train_loader, val_loader = build_dataloaders(args, label_map)
    num_classes = len(label_values)

    model = build_model(args.model, num_classes=num_classes).to(args.device)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = []
    best_mean_iou = -1.0
    best_ckpt = args.output_dir / "best_model.pt"
    last_ckpt = args.output_dir / "last_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            args.device,
            num_classes,
            args.ignore_index,
            training=True,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            args.device,
            num_classes,
            args.ignore_index,
            training=False,
        )

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss={train_metrics['loss']:.4f}, train mIoU={train_metrics['mean_iou']:.4f} | "
            f"val loss={val_metrics['loss']:.4f}, val mIoU={val_metrics['mean_iou']:.4f}, "
            f"val pixel_acc={val_metrics['pixel_accuracy']:.4f}"
        )

        save_checkpoint(last_ckpt, model, optimizer, epoch, best_mean_iou, args, label_values)
        if val_metrics["mean_iou"] > best_mean_iou:
            best_mean_iou = val_metrics["mean_iou"]
            save_checkpoint(best_ckpt, model, optimizer, epoch, best_mean_iou, args, label_values)

    metadata = {
        "model": args.model,
        "train_split": str(train_split),
        "val_split": str(args.val_split or (args.data_root / "val.txt")),
        "num_classes": num_classes,
        "label_values": label_values,
        "ignore_index": args.ignore_index,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "history": history,
        "best_mean_iou": best_mean_iou,
        "num_train_samples": len(train_ids),
        "num_val_samples": len(val_ids),
    }
    save_json(args.output_dir / "train_metrics.json", metadata)


if __name__ == "__main__":
    main()
