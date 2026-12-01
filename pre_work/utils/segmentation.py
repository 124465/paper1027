from pathlib import Path
import json
import numpy as np
import torch

from navigation.rugd_labels import load_annotation


def load_mask_ids(mask_path, ignore_index=255):
    """Load an RUGD annotation as an ``(H, W)`` class-id map.

    RUGD ships annotations as **RGB colormap PNGs**, so ``np.array(Image.open())``
    returns ``(H, W, 3)`` colours rather than class ids.  Everything must go
    through :func:`navigation.rugd_labels.load_annotation`; reading the PNG
    directly silently yields channel values (20, 64, 102, ...) instead of the
    real class ids (0-24).
    """
    return load_annotation(mask_path, ignore_index=ignore_index)


def collect_label_values(mask_dir, sample_ids, ignore_index=255):
    values = set()

    for sample_id in sample_ids:
        mask_path = Path(mask_dir) / sample_id
        mask = load_mask_ids(mask_path, ignore_index=ignore_index)
        values.update(int(value) for value in np.unique(mask) if int(value) != ignore_index)

    return sorted(values)


def build_label_map(label_values):
    return {src_label: dst_label for dst_label, src_label in enumerate(sorted(label_values))}


def rugd_active_label_values(mask_dir, sample_ids, ignore_index=255):
    """Raw RUGD class ids that actually occur in a split, **excluding void**.

    ``void`` (raw id 0) is background and is never a training target.  Removing
    it here keeps the invariant used everywhere in this project:

    * ``label_values[i]`` is the raw RUGD id of training index ``i``
    * the dataset maps ``raw_id -> i`` via :func:`navigation.rugd_labels`-aware
      decoding plus a contiguous lookup built from this list
    * ``len(label_values)`` is the network's number of output channels

    Anything outside this list (void, pixels not in the colormap) is decoded to
    ``ignore_index`` and excluded from the loss.
    """
    present = collect_label_values(mask_dir, sample_ids, ignore_index=ignore_index)
    return [value for value in present if value != 0]


def update_confusion_matrix(confusion_matrix, pred, target, num_classes, ignore_index=255):
    pred = pred.view(-1)
    target = target.view(-1)
    valid = target != ignore_index

    if not torch.any(valid):
        return confusion_matrix

    pred = pred[valid]
    target = target[valid]
    indices = target * num_classes + pred
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    confusion_matrix += counts.view(num_classes, num_classes)
    return confusion_matrix


def compute_segmentation_metrics(confusion_matrix):
    confusion = confusion_matrix.float()
    correct = torch.diag(confusion).sum()
    total = confusion.sum().clamp_min(1.0)
    pixel_accuracy = (correct / total).item()

    union = confusion.sum(dim=1) + confusion.sum(dim=0) - torch.diag(confusion)
    iou = torch.diag(confusion) / union.clamp_min(1.0)
    valid_classes = union > 0
    miou = iou[valid_classes].mean().item() if torch.any(valid_classes) else 0.0

    return {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": miou,
        "per_class_iou": iou.tolist(),
    }


def unwrap_model_output(output):
    if isinstance(output, dict):
        return output["out"]
    return output


def save_json(file_path, payload):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
