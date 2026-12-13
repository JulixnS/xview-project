import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset_classes import DAMAGE_CLASSES
from dataset_classes import BuildingCropDataset
from model_training.metrics import compute_per_disaster_metrics
from model_training.train_damage import MODELS, build_splits, evaluate
from preprocessing import build_pairs, pairs as train_pairs_all


def print_confusion_matrix(cm):
    short = ["NoDmg", "Minor", "Major", "Destr"]
    header = "True \\ Pred | " + " | ".join(f"{name:>7}" for name in short)
    print("\n" + header)
    print("-" * len(header))
    for name, row in zip(short, cm):
        print(f"{name:>11} | " + " | ".join(f"{val:>7d}" for val in row))


def print_per_disaster_table(per_disaster):
    print("\nPer-disaster breakdown:")
    header = f"{'Disaster':<28} {'Count':>7} {'MacroF1':>8} {'NoDmg':>7} {'Minor':>7} {'Major':>7} {'Destr':>7}"
    print(header)
    print("-" * len(header))
    for disaster, m in per_disaster.items():
        print(
            f"{disaster:<28} {m['count']:>7d} {m['macro_f1']:>8.3f} "
            f"{m['f1_no-damage']:>7.3f} {m['f1_minor-damage']:>7.3f} "
            f"{m['f1_major-damage']:>7.3f} {m['f1_destroyed']:>7.3f}"
        )


if __name__ == "__main__":
    # Usage:
    #   python -m model_training.eval_damage --checkpoint model_training/checkpoints/cnn_baseline/best.pt --split test
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="path to best.pt")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default=None, help="output JSON path (default: next to checkpoint)")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    if args.split == "test":
        eval_pairs = build_pairs(Path("test"))
        if not eval_pairs:
            raise FileNotFoundError("No images found in test/images/. Check dataset path.")
    else:
        _, _, eval_pairs = build_splits(train_pairs_all, cfg.get("folds", 1), cfg.get("fold"))[0]

    num_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    num_workers = min(8, max(1, num_cpus - 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = BuildingCropDataset(eval_pairs)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MODELS[cfg["model"]](dropout=cfg.get("dropout", 0.4)).to(device)
    model.load_state_dict(ckpt["model_state"])

    _, overall, preds, targets = evaluate(model, loader, loss_fn=None, device=device)
    disasters = [s["pair"]["disaster"] for s in dataset.samples]
    per_disaster = compute_per_disaster_metrics(preds, targets, disasters)

    print(f"Evaluated {ckpt_path} on {args.split} ({len(dataset)} buildings)")
    print(f"Macro F1: {overall['macro_f1']:.4f} | Accuracy: {overall['accuracy']:.4f}")
    for name in DAMAGE_CLASSES.keys():
        print(f"  F1 ({name}): {overall[f'f1_{name}']:.4f}")
    print_confusion_matrix(overall["confusion_matrix"])
    print_per_disaster_table(per_disaster)

    out_path = Path(args.output) if args.output else ckpt_path.parent / f"{args.split}_results.json"
    with open(out_path, "w") as f:
        json.dump({"split": args.split, "overall": overall, "per_disaster": per_disaster}, f, indent=2)
    print(f"\nSaved {out_path}")