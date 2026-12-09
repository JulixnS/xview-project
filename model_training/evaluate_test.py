import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from torch.utils.data import DataLoader

from model_training.models import UNet, MaskRCNN, OurCNN
from model_training.metrics import compute_metrics, building_counts
from model_training.train_maskrcnn import collate_detection, MASK_THRESHOLD
from dataset_classes import SegmentationDataset, InstanceDataset, load_buildings
from preprocessing import build_pairs


def gt_label_map(pair, height=1024, width=1024):
    """Each labeled building painted with its own id."""
    canvas = Image.new("I", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for k, b in enumerate(load_buildings(pair["before_label"]), start=1):
        draw.polygon([tuple(pt) for pt in b["polygon"]], fill=k)
    return np.array(canvas)


def instance_label_map(masks, scores, thresh):
    """Mask R-CNN detections as one label map; where they overlap the higher score wins."""
    masks = masks[scores >= thresh]
    if len(masks) == 0:
        return np.zeros(masks.shape[1:], dtype=np.int64)
    first = masks.to(torch.uint8).argmax(dim=0)  # detections are sorted by score, so the first hit is the best
    return torch.where(masks.any(dim=0), first + 1, 0).cpu().numpy()


if __name__ == "__main__":
    # === Arguments ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["unet", "maskrcnn", "ourcnn"])
    parser.add_argument("--run-name", required=True, help="checkpoint folder under model_training/checkpoints/")
    parser.add_argument("--thresholds", default="0.5", help="fixed thresholds chosen on val, e.g. 0.45,0.5")
    parser.add_argument("--building-iou", type=float, default=0.5, help="IoU for a predicted building to count as found")
    parser.add_argument("--test-dir", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only use this many test images (for smoke tests)")
    args = parser.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = min(4, max(1, len(os.sched_getaffinity(0)) - 1))
    checkpoint_dir = Path(__file__).resolve().parent / "checkpoints" / args.run_name
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
    config = checkpoint["config"]

    # === Test pairs ===
    test_pairs = build_pairs(Path(args.test_dir))
    for pair in test_pairs:
        for key in ("before_image", "before_mask", "before_label"):
            assert pair[key].exists(), f"Missing {key}: {pair[key]}"
    if args.limit:
        test_pairs = test_pairs[:args.limit]
    disasters = [p["disaster"] for p in test_pairs]

    # === Model and Data ===
    if args.model == "maskrcnn":
        anchors = tuple(int(s) for s in config.get("anchor_sizes", "32,64,128,256,512").split(","))
        model = MaskRCNN(anchor_sizes=anchors)
        loader = DataLoader(InstanceDataset(test_pairs), batch_size=args.batch_size or 2,
                            shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=collate_detection)
    else:
        model = UNet(encoder_name=config.get("encoder", "resnet34")) if args.model == "unet" else OurCNN()
        loader = DataLoader(SegmentationDataset(test_pairs), batch_size=args.batch_size or 8,
                            shuffle=False, num_workers=num_workers, pin_memory=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    print(f"Evaluating {args.run_name} (best epoch {checkpoint['epoch']}, val F1 {checkpoint['metrics']['f1']:.3f}) "
          f"on {len(test_pairs)} test images | thresholds {thresholds} | building IoU > {args.building_iou}", flush=True)

    # === One pass over test: pixel and building counts per threshold and disaster ===
    pixel = {t: defaultdict(lambda: [0, 0, 0]) for t in thresholds}
    building = {t: defaultdict(lambda: [0, 0, 0]) for t in thresholds}
    idx = 0
    with torch.no_grad():
        for images, targets in loader:
            if args.model == "maskrcnn":
                preds = model([img.to(device) for img in images])
                truths = [t["masks"].to(device).bool().any(dim=0) for t in targets]
                masks = [p["masks"][:, 0] > MASK_THRESHOLD for p in preds]
                per_t = lambda t: [m[p["scores"] >= t].any(dim=0) for m, p in zip(masks, preds)]
                labels_t = lambda t, i, _: instance_label_map(masks[i], preds[i]["scores"], t)
            else:
                probs = torch.sigmoid(model(images.to(device)))
                truths = [m[0] for m in targets.to(device).bool()]
                per_t = lambda t: [p[0] > t for p in probs]
                labels_t = lambda t, i, pred: ndimage.label(pred.cpu().numpy())[0]
            gt_labels = [gt_label_map(test_pairs[idx + i]) for i in range(len(truths))]
            for t in thresholds:
                for i, (pred, truth) in enumerate(zip(per_t(t), truths)):
                    d = disasters[idx + i]
                    c = pixel[t][d]
                    c[0] += (pred & truth).sum().item()
                    c[1] += (pred & ~truth).sum().item()
                    c[2] += (~pred & truth).sum().item()
                    for k, v in enumerate(building_counts(labels_t(t, i, pred), gt_labels[i], args.building_iou)):
                        building[t][d][k] += v
            idx += len(truths)
            if idx % 200 < len(truths):
                print(f"  {idx}/{len(test_pairs)} images", flush=True)

    # === Results ===
    n_images = defaultdict(int)
    for d in disasters:
        n_images[d] += 1
    total = lambda counts: [sum(c[k] for c in counts.values()) for k in range(3)]
    results = []
    for t in thresholds:
        per_disaster = {d: {"images": n_images[d], **compute_metrics(*pixel[t][d]),
                            "buildings": {"tp": building[t][d][0], "fp": building[t][d][1], "fn": building[t][d][2],
                                          **compute_metrics(*building[t][d])}}
                        for d in sorted(pixel[t])}
        b_total = total(building[t])
        results.append({"threshold": t, **compute_metrics(*total(pixel[t])),
                        "buildings": {"tp": b_total[0], "fp": b_total[1], "fn": b_total[2], **compute_metrics(*b_total)},
                        "per_disaster": per_disaster})

        print(f"\n=== Threshold {t:.2f} ===   pixel metrics | building metrics (IoU > {args.building_iou})")
        print(f"{'disaster':24s} {'n':>4} {'P':>6} {'R':>6} {'F1':>6} {'IoU':>6} | {'bldgs':>6} {'bP':>6} {'bR':>6} {'bF1':>6}")
        rows = list(per_disaster.items()) + [("OVERALL", {"images": len(test_pairs), **results[-1]})]
        for d, m in rows:
            b = m["buildings"]
            print(f"{d:24s} {m['images']:>4} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['iou']:>6.3f} | "
                  f"{b['tp'] + b['fn']:>6} {b['precision']:>6.3f} {b['recall']:>6.3f} {b['f1']:>6.3f}")

    with open(checkpoint_dir / "test_metrics.json", "w") as f:
        json.dump({"run_name": args.run_name, "model": args.model, "val_f1": checkpoint["metrics"]["f1"],
                   "num_images": len(test_pairs), "building_iou": args.building_iou, "results": results}, f, indent=2)
    print(f"\nSaved {checkpoint_dir / 'test_metrics.json'}", flush=True)
