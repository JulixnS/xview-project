import os
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy import ndimage
from torch.utils.data import DataLoader

from model_training.models import UNet, MaskRCNN, OurCNN
from model_training.metrics import compute_metrics
from model_training.train_maskrcnn import MASK_THRESHOLD
from model_training.evaluate_test import gt_label_map, instance_label_map
from dataset_classes import SegmentationDataset, load_buildings, polygon_to_bbox
from preprocessing import build_pairs


def drop_small(labels, min_area):
    """Remove regions smaller than min_area pixels and renumber the rest 1..n."""
    areas = np.bincount(labels.ravel())
    keep = np.flatnonzero(areas >= min_area)
    keep = keep[keep != 0]
    remap = np.zeros(len(areas), dtype=np.int64)
    remap[keep] = np.arange(1, len(keep) + 1)
    return remap[labels], keep


def match_buildings(pred_labels, gt_labels, iou_thresh):
    """{pred_id: (gt_id, iou)} for every pair with IoU above iou_thresh."""
    g_ids, g = np.unique(gt_labels.ravel(), return_inverse=True)
    p_ids, p = np.unique(pred_labels.ravel(), return_inverse=True)
    inter = np.bincount(g * len(p_ids) + p, minlength=len(g_ids) * len(p_ids)).reshape(len(g_ids), len(p_ids))
    iou = inter / (inter.sum(1)[:, None] + inter.sum(0)[None, :] - inter)
    matches = {}
    for pi in np.flatnonzero(p_ids):
        gi = int(np.argmax(np.where(g_ids != 0, iou[:, pi], -1)))
        if g_ids[gi] != 0 and iou[gi, pi] > iou_thresh:
            matches[int(p_ids[pi])] = (int(g_ids[gi]), float(iou[gi, pi]))
    return matches, set(int(i) for i in g_ids if i != 0)


def region_boxes(labels):
    """{id: [x_min, y_min, x_max, y_max]} for every labeled region."""
    return {i + 1: [float(s[1].start), float(s[0].start), float(s[1].stop), float(s[0].stop)]
            for i, s in enumerate(ndimage.find_objects(labels)) if s is not None}


if __name__ == "__main__":

    # === Arguments ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["unet", "maskrcnn", "ourcnn"])
    parser.add_argument("--run-name", required=True, help="checkpoint folder under model_training/checkpoints/")
    parser.add_argument("--threshold", type=float, default=0.5, help="pixel threshold (unet/ourcnn) or score threshold (maskrcnn)")
    parser.add_argument("--building-iou", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=20, help="drop predicted regions smaller than this many pixels")
    parser.add_argument("--test-dir", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = min(4, max(1, len(os.sched_getaffinity(0)) - 1))
    checkpoint_dir = Path(__file__).resolve().parent / "checkpoints" / args.run_name
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
    config = checkpoint["config"]

    # === Test pairs ===
    test_pairs = build_pairs(Path(args.test_dir))
    if args.limit:
        test_pairs = test_pairs[:args.limit]

    # === Model and Data ===
    if args.model == "maskrcnn":
        anchors = tuple(int(s) for s in config.get("anchor_sizes", "32,64,128,256,512").split(","))
        model = MaskRCNN(anchor_sizes=anchors)
        transform = A.Compose([A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0), ToTensorV2()])
    else:
        model = UNet(encoder_name=config.get("encoder", "resnet34")) if args.model == "unet" else OurCNN()
        transform = None
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    loader = DataLoader(SegmentationDataset(test_pairs, transform), batch_size=args.batch_size or (2 if args.model == "maskrcnn" else 8),
                        shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"Exporting buildings from {args.run_name} (best epoch {checkpoint['epoch']}) on {len(test_pairs)} test images | "
          f"threshold {args.threshold} | building IoU > {args.building_iou} | min area {args.min_area}", flush=True)

    # === Predict, label, and match each image ===
    images_out = []
    idx = 0
    with torch.no_grad():
        for images, _ in loader:
            if args.model == "maskrcnn":
                preds = model([img.to(device) for img in images])
                batch = []
                for p in preds:
                    keep = p["scores"] >= args.threshold
                    labels = instance_label_map(p["masks"][:, 0] > MASK_THRESHOLD, p["scores"], args.threshold)
                    batch.append((labels, p["scores"][keep].cpu().numpy()))
            else:
                probs = torch.sigmoid(model(images.to(device)))
                batch = [(ndimage.label((pr[0] > args.threshold).cpu().numpy())[0], None) for pr in probs]

            for labels, scores in batch:
                pair = test_pairs[idx]
                idx += 1
                labels, old_ids = drop_small(labels, args.min_area)
                gt_labels = gt_label_map(pair)

                pre_buildings = load_buildings(pair["before_label"])
                damage_by_uid = {b["uid"]: b["damage"] for b in load_buildings(pair["after_label"])}
                matches, gt_present = match_buildings(labels, gt_labels, args.building_iou)
                areas = np.bincount(labels.ravel())

                predicted = []
                for pid, box in region_boxes(labels).items():
                    gt = matches.get(pid)
                    uid = pre_buildings[gt[0] - 1]["uid"] if gt else None
                    predicted.append({
                        "id": pid,
                        "box": box,
                        "area": int(areas[pid]),
                        "score": float(scores[old_ids[pid - 1] - 1]) if scores is not None else None,
                        "match_uid": uid,
                        "iou": round(gt[1], 4) if gt else None,
                        "damage": damage_by_uid.get(uid) if uid else None,
                    })

                matched_gt = {g for g, _ in matches.values()}
                missed = []
                for gid in sorted(gt_present - matched_gt):
                    b = pre_buildings[gid - 1]
                    x0, y0, x1, y1 = polygon_to_bbox(b["polygon"])
                    missed.append({"uid": b["uid"], "box": [max(x0, 0.0), max(y0, 0.0), min(x1, 1024.0), min(y1, 1024.0)],
                                   "damage": damage_by_uid.get(b["uid"])})

                images_out.append({"stem": pair["before_image"].name.replace("_pre_disaster.png", ""),
                                   "disaster": pair["disaster"], "predicted": predicted, "missed": missed})

            if idx % 200 < len(batch):
                print(f"  {idx}/{len(test_pairs)} images", flush=True)

    # === Summary and save ===
    tp = sum(1 for im in images_out for b in im["predicted"] if b["match_uid"])
    fp = sum(1 for im in images_out for b in im["predicted"] if not b["match_uid"])
    fn = sum(len(im["missed"]) for im in images_out)
    m = compute_metrics(tp, fp, fn)
    print(f"Buildings: {tp + fp} predicted, {tp} matched, {fp} false, {fn} missed | "
          f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}", flush=True)

    out_path = checkpoint_dir / "test_buildings.json"
    with open(out_path, "w") as f:
        json.dump({"run_name": args.run_name, "model": args.model, "threshold": args.threshold,
                   "building_iou": args.building_iou, "min_area": args.min_area,
                   "num_images": len(images_out), "images": images_out}, f)
    print(f"Saved {out_path}", flush=True)
