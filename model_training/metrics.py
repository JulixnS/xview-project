import torch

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
