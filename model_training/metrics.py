import torch
from sklearn.metrics import confusion_matrix
from dataset_classes import DAMAGE_CLASSES

def count_metrics(logits, masks, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold)
    truth = masks.bool()
    tp = (preds & truth).sum().item()
    fp = (preds & ~truth).sum().item()
    fn = (~preds & truth).sum().item()

    return tp, fp, fn

def compute_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0   # tp + fp is 0 when nothing is predicted as building
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0 

    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}

# Part 2
def compute_damage_metrics(preds, targets):
    """
    Compute accuracy, macro F1, per-class F1, and 4x4 confusion matrix
    from integer class predictions and ground-truth labels (0..3).
    """
    num_classes = len(DAMAGE_CLASSES)
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))

    tp = cm.diagonal()
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    denom = 2 * tp + fp + fn
    per_class_f1 = [
        float(2 * tp[c] / denom[c]) if denom[c] > 0 else 0.0
        for c in range(num_classes)
    ]
    macro_f1 = sum(per_class_f1) / num_classes
    accuracy = float(tp.sum() / cm.sum()) if cm.sum() > 0 else 0.0

    metrics = {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
    }
    for name, class_id in DAMAGE_CLASSES.items():
        metrics[f"f1_{name}"] = per_class_f1[class_id]
    return metrics

# Part 2
def compute_per_disaster_metrics(preds, targets, disasters):
    """Break down damage classification metrics separately by disaster type."""
    grouped = {}
    for pred, target, disaster in zip(preds, targets, disasters):
        bucket = grouped.setdefault(disaster, ([], []))
        bucket[0].append(pred)
        bucket[1].append(target)

    results = {}
    for disaster in sorted(grouped):
        d_preds, d_targets = grouped[disaster]
        d_metrics = compute_damage_metrics(d_preds, d_targets)
        d_metrics["count"] = len(d_targets)
        results[disaster] = d_metrics
    return results