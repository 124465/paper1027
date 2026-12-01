import torch

from utils.segmentation import compute_segmentation_metrics, update_confusion_matrix


def compute_binary_metrics_from_counts(tp, fp, fn, tn):
    tp = torch.as_tensor(tp).float()
    fp = torch.as_tensor(fp).float()
    fn = torch.as_tensor(fn).float()
    tn = torch.as_tensor(tn).float()

    accuracy = ((tp + tn) / (tp + tn + fp + fn).clamp_min(1.0)).item()
    iou = (tp / (tp + fp + fn).clamp_min(1.0)).item()
    precision = (tp / (tp + fp).clamp_min(1.0)).item()
    recall = (tp / (tp + fn).clamp_min(1.0)).item()

    return {
        "accuracy": accuracy,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }


def compute_binary_metrics(pred, target, positive_value=1, ignore_index=255):
    pred = pred.view(-1)
    target = target.view(-1)
    valid = target != ignore_index

    if not torch.any(valid):
        return {
            "accuracy": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }

    pred = pred[valid]
    target = target[valid]
    pred_positive = pred == positive_value
    target_positive = target == positive_value

    tp = torch.sum(pred_positive & target_positive).float()
    fp = torch.sum(pred_positive & (~target_positive)).float()
    fn = torch.sum((~pred_positive) & target_positive).float()
    tn = torch.sum((~pred_positive) & (~target_positive)).float()
    return compute_binary_metrics_from_counts(tp, fp, fn, tn)


def init_confusion(num_classes):
    return torch.zeros((num_classes, num_classes), dtype=torch.int64)


def update_multiclass_confusion(confusion_matrix, pred, target, num_classes, ignore_index=255):
    return update_confusion_matrix(
        confusion_matrix,
        pred,
        target,
        num_classes=num_classes,
        ignore_index=ignore_index,
    )


def summarize_multiclass_confusion(confusion_matrix):
    return compute_segmentation_metrics(confusion_matrix)
