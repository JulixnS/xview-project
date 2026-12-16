import argparse
import json
import os
from collections import Counter
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from dataset_classes import BuildingCropDataset
from model_training.metrics import compute_damage_metrics, compute_per_disaster_metrics
from model_training.models import DamageCNN
from preprocessing import pairs

MODELS = {"cnn": DamageCNN}
SCHEDULERS = ["none", "step", "cosine", "plateau", "onecycle"]
AUGMENTATIONS = {
    "none": [],
    "fliprot": [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),
    ],
    "fliprot_color": [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    ],
}


def build_splits(all_pairs, num_folds, fold_idx=None):
    """
    Split location pairs so all buildings from one image stay together (no leakage).
    num_folds=1 mirrors Part 1's 85/15 split; num_folds>1 returns stratified k-fold splits.
    """
    disasters = [p["disaster"] for p in all_pairs]
    if num_folds == 1:
        train_pairs, val_pairs = train_test_split(
            all_pairs, test_size=0.15, train_size=0.85, random_state=42, stratify=disasters
        )
        return [(None, train_pairs, val_pairs)]

    # Group any rare disaster with fewer than num_folds images so StratifiedKFold cannot fail
    counts = Counter(disasters)
    strat_labels = [d if counts[d] >= num_folds else "rare" for d in disasters]
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    splits = [
        (i, [all_pairs[idx] for idx in train_idx], [all_pairs[idx] for idx in val_idx])
        for i, (train_idx, val_idx) in enumerate(skf.split(all_pairs, strat_labels))
    ]
    if fold_idx is not None:
        return [splits[fold_idx]]
    return splits


def compute_class_weights(samples, mode, num_classes=4):
    """Compute per-class CrossEntropyLoss weights strictly from training samples."""
    if mode == "none":
        return None
    counts = np.bincount([s["damage"] for s in samples], minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = counts.sum() / (num_classes * counts)
    weights = np.sqrt(raw) if mode == "sqrt" else raw
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_scheduler(optimizer, name, num_epochs, steps_per_epoch):
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 3), gamma=0.1)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=optimizer.param_groups[0]["lr"], epochs=num_epochs, steps_per_epoch=steps_per_epoch
        )
    return None


def evaluate(model, loader, loss_fn, device):
    """Run one eval pass and return (avg_loss, metrics_dict, preds_list, targets_list)."""
    model.eval()
    loss_total = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for before, after, targets in loader:
            before, after = before.to(device), after.to(device)
            targets_dev = targets.to(device)
            logits = model(before, after)
            if loss_fn is not None:
                loss_total += loss_fn(logits, targets_dev).item()
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(targets.tolist())

    avg_loss = loss_total / len(loader) if loss_fn is not None and len(loader) > 0 else 0.0
    metrics = compute_damage_metrics(all_preds, all_targets)
    return avg_loss, metrics, all_preds, all_targets


def train_one_fold(fold_num, train_pairs, val_pairs, args, device, num_workers, checkpoint_root):
    torch.manual_seed(42)
    run_dir = checkpoint_root if fold_num is None else checkpoint_root / f"fold_{fold_num}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.limit:
        train_pairs = train_pairs[:args.limit]
        val_pairs = val_pairs[:max(4, args.limit // 4)]

    # === Loading the Data ===
    train_transform = A.Compose(
        [A.Resize(128, 128)] + AUGMENTATIONS[args.augment] + [A.Normalize(), ToTensorV2()],
        additional_targets={"after": "image"},
    )
    train_dataset = BuildingCropDataset(train_pairs, train_transform)
    val_dataset = BuildingCropDataset(val_pairs)
    if len(train_dataset) < 2 or len(val_dataset) == 0:
        raise RuntimeError(f"Not enough building crops ({len(train_dataset)} train, {len(val_dataset)} val). Try a larger --limit.")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=(len(train_dataset) >= args.batch_size), **loader_kwargs
    )
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    # === Model, Loss, Optimizer, Scheduler ===
    model = MODELS[args.model](dropout=args.dropout).to(device)
    weights = compute_class_weights(train_dataset.samples, args.class_weights)
    if weights is not None:
        weights = weights.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args.scheduler, args.epochs, len(train_loader))

    fold_label = f"fold {fold_num + 1}/{args.folds}" if fold_num is not None else "single 85/15 split"
    print(
        f"Training {args.model} ({fold_label}) on {device} | "
        f"{len(train_dataset)} train, {len(val_dataset)} val buildings | "
        f"batch {args.batch_size}, lr {args.lr:g}, wd {args.weight_decay:g}, "
        f"weights {args.class_weights}, augment {args.augment} | saving to {run_dir}",
        flush=True,
    )

    history = []
    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    # === Training Loop ===
    for epoch in range(args.epochs):
        model.train()
        train_loss_total = 0.0
        epoch_lr = optimizer.param_groups[0]["lr"]

        for before, after, targets in train_loader:
            before, after, targets = before.to(device), after.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(before, after), targets)
            loss.backward()
            optimizer.step()
            if args.scheduler == "onecycle":
                scheduler.step()
            train_loss_total += loss.item()

        val_loss, metrics, _, _ = evaluate(model, val_loader, loss_fn, device)
        metrics["train_loss"] = train_loss_total / len(train_loader)
        metrics["val_loss"] = val_loss
        metrics["lr"] = epoch_lr
        metrics["epoch"] = epoch + 1
        history.append(metrics)

        if args.scheduler == "plateau":
            scheduler.step(metrics["val_loss"])
        elif scheduler is not None and args.scheduler != "onecycle":
            scheduler.step()

        is_best = metrics["macro_f1"] > best_macro_f1
        if is_best:
            best_macro_f1, best_epoch = metrics["macro_f1"], epoch + 1
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": best_epoch,
                    "metrics": metrics,
                    "config": vars(args) | {"fold": fold_num},
                },
                run_dir / "best.pt",
            )
        else:
            epochs_no_improve += 1

        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss: {metrics['train_loss']:.4f}  Val Loss: {metrics['val_loss']:.4f} | "
            f"Macro F1 {metrics['macro_f1']:.3f}  Acc {metrics['accuracy']:.3f} | "
            f"F1 (ND {metrics['f1_no-damage']:.3f}, Min {metrics['f1_minor-damage']:.3f}, "
            f"Maj {metrics['f1_major-damage']:.3f}, Dst {metrics['f1_destroyed']:.3f}) | "
            f"lr {epoch_lr:.2e}{'  <- best, saved' if is_best else ''}",
            flush=True,
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping after {args.patience} epochs without macro F1 improvement.", flush=True)
            break

    # Restore best weights (matching planout) and save per-disaster summary on val
    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    _, best_metrics, preds, targets = evaluate(model, val_loader, loss_fn, device)
    disasters = [s["pair"]["disaster"] for s in val_dataset.samples]
    per_disaster = compute_per_disaster_metrics(preds, targets, disasters)
    with open(run_dir / "val_summary.json", "w") as f:
        json.dump({"overall": best_metrics, "per_disaster": per_disaster}, f, indent=2)

    print(f"Finished fold: best epoch {best_epoch}, val Macro F1 {best_macro_f1:.3f}", flush=True)
    return best_macro_f1


if __name__ == "__main__":
    # Quick local smoke test:
    #   python -m model_training.train_damage --epochs 2 --limit 20 --batch-size 16 --folds 1
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn", choices=list(MODELS))
    parser.add_argument("--run-name", default=None, help="folder under model_training/checkpoints/ (default: <model>_baseline)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience on validation macro F1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--scheduler", default="cosine", choices=SCHEDULERS)
    parser.add_argument("--augment", default="fliprot_color", choices=list(AUGMENTATIONS))
    parser.add_argument("--class-weights", default="balanced", choices=["none", "balanced", "sqrt"])
    parser.add_argument("--folds", type=int, default=1, help="1 = 85/15 split matching Part 1; 4 = 4-fold CV")
    parser.add_argument("--fold", type=int, default=None, help="run only this fold index (0..folds-1) when folds > 1")
    parser.add_argument("--limit", type=int, default=None, help="only use this many image pairs (smoke tests)")
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = f"{args.model}_baseline"

    num_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    NUM_WORKERS = min(8, max(1, num_cpus - 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_root = Path(__file__).resolve().parent / "checkpoints" / args.run_name

    splits = build_splits(pairs, args.folds, args.fold)
    scores = [
        train_one_fold(fold_num, tr_pairs, va_pairs, args, device, NUM_WORKERS, checkpoint_root)
        for fold_num, tr_pairs, va_pairs in splits
    ]
    if len(scores) > 1:
        print(f"CV summary across {len(scores)} folds | Macro F1: {np.mean(scores):.3f} +/- {np.std(scores):.3f}", flush=True)