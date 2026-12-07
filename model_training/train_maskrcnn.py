import torch
import os
import json
import argparse
from pathlib import Path

from model_training.models import *
from model_training.metrics import compute_metrics
from dataset_classes import InstanceDataset
from torch.utils.data import DataLoader
from preprocessing import pairs
from sklearn.model_selection import train_test_split
import albumentations as A


# A detection must score at least this to count as a building,
# and a pixel inside its mask must be above MASK_THRESHOLD to count as part of it
SCORE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5

# Pixel-level only: InstanceDataset does not move boxes or masks
AUGMENTATIONS = {
    "none": None,
    "color": A.Compose([A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5)]),
}


def collate_detection(batch):
    """
    Each image has a different number of buildings, so the targets can't be stacked into one tensor.
    Keep the batch as (tuple of images, tuple of target dicts), the format Mask R-CNN expects.
    Defined at module level, not as a lambda, so DataLoader workers can use it.
    """
    return tuple(zip(*batch))


def count_mask_metrics(pred_mask, true_mask):
    tp = (pred_mask & true_mask).sum().item()
    fp = (pred_mask & ~true_mask).sum().item()
    fn = (~pred_mask & true_mask).sum().item()
    return tp, fp, fn


if __name__ == "__main__":

    # Command line options, so a quick local test doesn't need code edits:
    #   python -m model_training.train_maskrcnn --epochs 1 --limit 4 --batch-size 1
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="maskrcnn_baseline", help="folder name under model_training/checkpoints/")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4, help="starting learning rate for all trainable layers")
    parser.add_argument("--scheduler", default="none", choices=["none", "cosine"], help="how the learning rate changes during training")
    parser.add_argument("--augment", default="none", choices=list(AUGMENTATIONS), help="training set augmentation (val is never augmented)")
    parser.add_argument("--anchor-sizes", default="8,16,32,64,128", help="one anchor size per FPN level, in pixels (torchvision default: 32,64,128,256,512)")
    parser.add_argument("--limit", type=int, default=None, help="only use this many training pairs (for smoke tests)")
    args = parser.parse_args()
    anchor_sizes = tuple(int(s) for s in args.anchor_sizes.split(","))

    torch.manual_seed(42)

    NUM_WORKERS = min(4, max(1, len(os.sched_getaffinity(0)) - 1))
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

    if args.limit: 
        train_pairs = train_pairs[:args.limit]
        val_pairs = val_pairs[:max(2, args.limit // 4)]

    train_dataset = InstanceDataset(train_pairs, AUGMENTATIONS[args.augment])
    val_dataset = InstanceDataset(val_pairs)

    train_loader = DataLoader(train_dataset,
                            batch_size = args.batch_size,
                            shuffle = True,
                            num_workers=NUM_WORKERS,
                            pin_memory=True,
                            persistent_workers=True,
                            drop_last=True,
                            collate_fn=collate_detection)

    val_loader = DataLoader(val_dataset,
                            batch_size = args.batch_size,
                            shuffle = False,
                            num_workers=NUM_WORKERS,
                            pin_memory=True,
                            persistent_workers=True,
                            drop_last=False,
                            collate_fn=collate_detection)

    # === Training Paramaters ===
    num_epochs = args.epochs
    learning_rate = args.lr
    history = []             
    best_epoch = 0
    best_f1 = -1.0           

    # === Model and Functions ===
    # No loss function here: in training mode Mask R-CNN computes its own five losses
    model = MaskRCNN(anchor_sizes=anchor_sizes).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]   # the first backbone layers stay frozen
    optimizer = torch.optim.Adam(trainable, lr= learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs) if args.scheduler == "cosine" else None

    print(f"Training on {device} | {len(train_dataset)} train, {len(val_dataset)} val images | "
          f"{num_epochs} epochs | lr {learning_rate:g}, scheduler {args.scheduler}, augment {args.augment} | anchors {anchor_sizes} | "
          f"saving to {checkpoint_dir}", flush=True)

    # === Training Loop ===

    for epoch in range(num_epochs):
        model.train()
        epoch_lr = optimizer.param_groups[0]["lr"]
        train_loss_total = 0.0
        loss_parts_total = {}    # each of the five losses, summed over the epoch
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            loss_dict = model(images, targets)   # loss_classifier, loss_box_reg, loss_mask, loss_objectness, loss_rpn_box_reg
            loss = sum(loss_dict.values())
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            for name, value in loss_dict.items():
                loss_parts_total[name] = loss_parts_total.get(name, 0.0) + value.item()

        # === Validation ===
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for images, targets in val_loader:
                preds = model([img.to(device) for img in images])
                for pred, target in zip(preds, targets):
                    keep = pred["scores"] >= SCORE_THRESHOLD
                    pred_mask = (pred["masks"][keep, 0] > MASK_THRESHOLD).any(dim=0)
                    true_mask = target["masks"].to(device).bool().any(dim=0)

                    image_tp, image_fp, image_fn = count_mask_metrics(pred_mask, true_mask)
                    tp += image_tp
                    fp += image_fp
                    fn += image_fn
                del preds

        metrics = compute_metrics(tp, fp, fn)
        metrics["train_loss"] = train_loss_total / len(train_loader)
        for name, total in loss_parts_total.items():
            metrics[name] = total / len(train_loader)
        metrics["lr"] = epoch_lr
        metrics["epoch"] = epoch + 1
        history.append(metrics)
        if scheduler is not None:
            scheduler.step()

        # === Keep the epoch with the best validation F1 ===
        is_best = metrics["f1"] > best_f1
        if is_best:
            best_f1, best_epoch = metrics["f1"], epoch + 1
            torch.save({
                "model_state": model.state_dict(),
                "epoch": best_epoch,
                "metrics": metrics,
                "config": vars(args) | {"learning_rate": learning_rate, "model": "MaskRCNN",
                                        "score_threshold": SCORE_THRESHOLD, "mask_threshold": MASK_THRESHOLD},
            }, checkpoint_dir / "best.pt")

        # Rewrite the history every epoch, so it's there even if the job is cut off
        with open(checkpoint_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
              f"Train Loss: {metrics['train_loss']:.4f} "
              f"(mask {metrics.get('loss_mask', 0):.3f}, cls {metrics.get('loss_classifier', 0):.3f}, "
              f"box {metrics.get('loss_box_reg', 0):.3f}) | "
              f"P {metrics['precision']:.3f}  R {metrics['recall']:.3f}  "
              f"F1 {metrics['f1']:.3f}  IoU {metrics['iou']:.3f} | lr {epoch_lr:.2e}"
              f"{'  <- best, saved' if is_best else ''}", flush=True)

    print(f"Done. Best epoch {best_epoch} with val F1 {best_f1:.3f}, saved to {checkpoint_dir / 'best.pt'}", flush=True)
