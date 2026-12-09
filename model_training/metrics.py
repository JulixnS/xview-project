import numpy as np
import torch

def count_metrics(logits, masks, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold)
    truth = masks.bool()
    tp = (preds & truth).sum().item()
    fp = (preds & ~truth).sum().item()
    fn = (~preds & truth).sum().item()

    return tp, fp, fn

def building_counts(pred_labels, gt_labels, iou_thresh=0.5):
    """Building-level tp, fp, fn from two instance label maps (0 = background, each building its own id)."""
    g_ids, g = np.unique(gt_labels.ravel(), return_inverse=True)
    p_ids, p = np.unique(pred_labels.ravel(), return_inverse=True)
    inter = np.bincount(g * len(p_ids) + p, minlength=len(g_ids) * len(p_ids)).reshape(len(g_ids), len(p_ids))
    g_area, p_area = inter.sum(1), inter.sum(0)
    g_keep, p_keep = g_ids != 0, p_ids != 0
    inter = inter[g_keep][:, p_keep]
    iou = inter / (g_area[g_keep][:, None] + p_area[p_keep][None, :] - inter)
    tp = int((iou > iou_thresh).sum())  # instances don't overlap, so IoU > 0.5 matches are one-to-one
    return tp, int(p_keep.sum()) - tp, int(g_keep.sum()) - tp

def compute_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0   # tp + fp is 0 when nothing is predicted as building
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0 

    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}
