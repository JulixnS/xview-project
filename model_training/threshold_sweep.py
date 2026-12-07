import os
import json
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from model_training.models import UNet, MaskRCNN
from model_training.metrics import compute_metrics
from model_training.train_maskrcnn import collate_detection, MASK_THRESHOLD
from dataset_classes import SegmentationDataset, InstanceDataset
from preprocessing import pairs


if __name__ == "__main__":
    # === Arguments ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["unet", "maskrcnn"])
    parser.add_argument("--run-name", required=True, help="checkpoint folder under model_training/checkpoints/")
    parser.add_argument("--thresholds", default="0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only use this many val images (for smoke tests)")
    args = parser.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = min(4, max(1, len(os.sched_getaffinity(0)) - 1))
    checkpoint_dir = Path(__file__).resolve().parent / "checkpoints" / args.run_name
    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
    config = checkpoint["config"]

    # === Same validation split as training ===
    _, val_pairs = train_test_split(pairs, test_size=0.15, train_size=0.85, random_state=42,
                                    stratify=[p["disaster"] for p in pairs])
    if args.limit:
        val_pairs = val_pairs[:args.limit]

    # === Model and Data ===
    if args.model == "unet":
        model = UNet(encoder_name=config.get("encoder", "resnet34"))
        loader = DataLoader(SegmentationDataset(val_pairs), batch_size=args.batch_size or 8,
                            shuffle=False, num_workers=num_workers, pin_memory=True)
    else:
        anchors = tuple(int(s) for s in config.get("anchor_sizes", "32,64,128,256,512").split(","))
        model = MaskRCNN(anchor_sizes=anchors)
        loader = DataLoader(InstanceDataset(val_pairs), batch_size=args.batch_size or 2,
                            shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=collate_detection)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    print(f"Sweeping {args.run_name} (best epoch {checkpoint['epoch']}, saved F1 {checkpoint['metrics']['f1']:.3f}) "
          f"on {len(val_pairs)} val images | thresholds {thresholds}", flush=True)

    # === One pass over val, counting every threshold at once ===
    counts = {t: [0, 0, 0] for t in thresholds}
    with torch.no_grad():
        for images, targets in loader:
            if args.model == "unet":
                probs = torch.sigmoid(model(images.to(device)))
                truths = [targets.to(device).bool()]
                per_t = lambda t: [probs > t]
            else:
                preds = model([img.to(device) for img in images])
                truths = [t["masks"].to(device).bool().any(dim=0) for t in targets]
                masks = [p["masks"][:, 0] > MASK_THRESHOLD for p in preds]
                per_t = lambda t: [m[p["scores"] >= t].any(dim=0) for m, p in zip(masks, preds)]
            for t in thresholds:
                for pred, truth in zip(per_t(t), truths):
                    counts[t][0] += (pred & truth).sum().item()
                    counts[t][1] += (pred & ~truth).sum().item()
                    counts[t][2] += (~pred & truth).sum().item()

    # === Results ===
    results = [{"threshold": t, **compute_metrics(*counts[t])} for t in thresholds]
    best = max(results, key=lambda r: r["f1"])
    print(f"{'thresh':>6} {'P':>6} {'R':>6} {'F1':>6} {'IoU':>6}")
    for r in results:
        mark = "  <- best F1" if r is best else ""
        print(f"{r['threshold']:>6.2f} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} {r['iou']:>6.3f}{mark}")
    with open(checkpoint_dir / "threshold_sweep.json", "w") as f:
        json.dump({"run_name": args.run_name, "model": args.model, "best": best, "results": results}, f, indent=2)
    print(f"Saved {checkpoint_dir / 'threshold_sweep.json'}", flush=True)
