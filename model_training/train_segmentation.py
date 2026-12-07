import torch
import torch.nn as nn
import os
import json
import argparse
from pathlib import Path

from model_training.models import UNet, OurCNN
from model_training.models import *
from model_training.metrics import count_metrics, compute_metrics
from dataset_classes import SegmentationDataset
from torch.utils.data import DataLoader
from preprocessing import pairs
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2

MODELS = {"unet": UNet, "ourcnn": OurCNN}
SCHEDULERS = ["none", "step", "cosine", "plateau", "onecycle"]
AUGMENTATIONS = {
    "none": [],
    "fliprot": [A.HorizontalFlip(p=0.5), A.RandomRotate90(p=1.0)],
    "fliprotcolor": [A.HorizontalFlip(p=0.5), A.RandomRotate90(p=1.0),
                     A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5)],
}

if __name__ == "__main__":

    # Command line options, so a quick local test doesn't need code edits:
    #   python -m model_training.train_segmentation --epochs 1 --limit 8 --batch-size 2
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="unet", choices=list(MODELS), help="which segmentation model to train")
    parser.add_argument("--run-name", default=None, help="folder name under model_training/checkpoints/ (default: <model>_baseline)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3, help="starting learning rate (the peak for onecycle)")
    parser.add_argument("--scheduler", default="none", choices=SCHEDULERS, help="how the learning rate changes during training")
    parser.add_argument("--augment", default="none", choices=list(AUGMENTATIONS), help="training set augmentation (val is never augmented)")
    parser.add_argument("--pos-weight", type=float, default=1.0, help="loss weight on building pixels (1 = unweighted)")
    parser.add_argument("--encoder", default="resnet34", help="UNet encoder backbone (ignored for other models)")
    parser.add_argument("--encoder-lr", type=float, default=None, help="UNet encoder learning rate (default: same as --lr)")
    parser.add_argument("--limit", type=int, default=None, help="only use this many training pairs (for smoke tests)")
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = f"{args.model}_baseline"

    torch.manual_seed(42)

    NUM_WORKERS = max(1, len(os.sched_getaffinity(0)) - 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Best model and per-epoch history are saved here
    checkpoint_dir = Path(__file__).resolve().parent / "checkpoints" / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)


    # === Loading the Data ===
    train_pairs, val_pairs = train_test_split(pairs,
                        test_size=0.15,
                        train_size=0.85,
                        random_state=42,
                        stratify= [p["disaster"] for p in pairs])

    if args.limit:   # smoke test: keep the same split, just use fewer pairs from each side
        train_pairs = train_pairs[:args.limit]
        val_pairs = val_pairs[:max(2, args.limit // 4)]

    train_transform = A.Compose(AUGMENTATIONS[args.augment] + [A.Normalize(), ToTensorV2()])
    train_dataset = SegmentationDataset(train_pairs, train_transform)
    val_dataset = SegmentationDataset(val_pairs)

    train_loader = DataLoader(train_dataset,
                            batch_size = args.batch_size,
                            shuffle = True,
                            num_workers=NUM_WORKERS,
                            pin_memory=True,
                            persistent_workers=True,
                            drop_last=True)

    val_loader = DataLoader(val_dataset,
                            batch_size = args.batch_size,
                            shuffle = False,
                            num_workers=NUM_WORKERS,
                            pin_memory=True,
                            persistent_workers=True,
                            drop_last=False)

    # === Training Paramaters ===
    num_epochs = args.epochs
    learning_rate = args.lr
    history = []          # one dict of losses and metrics per epoch, saved to history.json
    best_epoch = 0
    best_f1 = -1.0        # below any real F1, so the first epoch always saves

    # === Model and Functions ===
    model_kwargs = {"encoder_name": args.encoder} if args.model == "unet" else {}
    model = MODELS[args.model](**model_kwargs).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    if args.model == "unet" and args.encoder_lr is not None:
        optimizer = torch.optim.Adam([
            {"params": list(model.net.decoder.parameters()) + list(model.net.segmentation_head.parameters()),
             "lr": learning_rate},  # group 0 is the logged lr
            {"params": model.net.encoder.parameters(), "lr": args.encoder_lr},
        ])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr= learning_rate)

    # === Learning Rate Scheduler ===
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 3), gamma=0.1)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    elif args.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g["lr"] for g in optimizer.param_groups], epochs=num_epochs,
                                                        steps_per_epoch=len(train_loader))
    else:
        scheduler = None

    model_label = f"{args.model} ({args.encoder})" if args.model == "unet" else args.model
    if args.model == "unet" and args.encoder_lr is not None:
        model_label += f" | encoder lr {args.encoder_lr:g}"
    print(f"Training {model_label} on {device} | {len(train_dataset)} train, {len(val_dataset)} val images | "
          f"{num_epochs} epochs | lr {learning_rate:g}, scheduler {args.scheduler}, augment {args.augment}, pos_weight {args.pos_weight:g} | "
          f"saving to {checkpoint_dir}", flush=True)

    # === Training Loop ===

    for epoch in range(num_epochs):
        model.train()
        train_loss_total = 0.0
        epoch_lr = optimizer.param_groups[0]["lr"]
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            if args.scheduler == "onecycle":   # onecycle steps every batch, the others once per epoch
                scheduler.step()

            train_loss_total += loss.item()

        # === Validation, once per epoch ===
        # Add up TP, FP, FN over every val pixel, then compute the metrics once for the whole set
        model.eval()
        val_loss_total = 0.0
        tp = fp = fn = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss_total += loss_fn(logits, masks).item()

                batch_tp, batch_fp, batch_fn = count_metrics(logits, masks)
                tp += batch_tp
                fp += batch_fp
                fn += batch_fn

        metrics = compute_metrics(tp, fp, fn)
        metrics["train_loss"] = train_loss_total / len(train_loader)
        metrics["val_loss"] = val_loss_total / len(val_loader)
        metrics["lr"] = epoch_lr
        metrics["epoch"] = epoch + 1
        history.append(metrics)

        if args.scheduler == "plateau":
            scheduler.step(metrics["val_loss"])
        elif scheduler is not None and args.scheduler != "onecycle":
            scheduler.step()

        # === Keep the epoch with the best validation F1 ===
        is_best = metrics["f1"] > best_f1
        if is_best:
            best_f1, best_epoch = metrics["f1"], epoch + 1
            torch.save({
                "model_state": model.state_dict(),
                "epoch": best_epoch,
                "metrics": metrics,
                "config": vars(args),
            }, checkpoint_dir / "best.pt")

        # Rewrite the history every epoch, so it's there even if the job is cut off
        with open(checkpoint_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
              f"Train Loss: {metrics['train_loss']:.4f}  Val Loss: {metrics['val_loss']:.4f} | "
              f"P {metrics['precision']:.3f}  R {metrics['recall']:.3f}  "
              f"F1 {metrics['f1']:.3f}  IoU {metrics['iou']:.3f} | lr {epoch_lr:.2e}"
              f"{'  <- best, saved' if is_best else ''}", flush=True)

    print(f"Done. Best epoch {best_epoch} with val F1 {best_f1:.3f}, saved to {checkpoint_dir / 'best.pt'}", flush=True)
