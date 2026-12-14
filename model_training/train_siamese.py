import argparse
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset_classes import BuildingCropDataset
from model_training.metrics import compute_damage_metrics
from model_training.models import SiameseCNN
from preprocessing import pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None, help="use only this many image pairs")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Split by image, so buildings from one image never land in both sets
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=0.15, random_state=42, stratify=[p["disaster"] for p in pairs]
    )
    if args.limit:
        train_pairs = train_pairs[:args.limit]
        val_pairs = val_pairs[:max(4, args.limit // 4)]

    # Datasets and loaders. Before and after get the same random flips
    transform = A.Compose(
        [A.Resize(128, 128), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
         A.Normalize(), ToTensorV2()],
        additional_targets={"after": "image"},
    )
    train_data = BuildingCropDataset(train_pairs, transform)
    val_data = BuildingCropDataset(val_pairs)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    # Model, loss, optimizer. Rare damage classes get a larger weight
    model = SiameseCNN().to(device)
    counts = np.bincount([s["damage"] for s in train_data.samples], minlength=4)
    weights = counts.sum() / (4 * np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    save_path = Path(__file__).resolve().parent / "checkpoints" / "siamese_scratch" / "best.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(args.epochs):
        # Train
        model.train()
        total_loss = 0.0
        for before, after, labels in train_loader:
            before, after, labels = before.to(device), after.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(before, after), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validate
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for before, after, labels in val_loader:
                logits = model(before.to(device), after.to(device))
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                targets.extend(labels.tolist())
        metrics = compute_damage_metrics(preds, targets)

        # Keep the best epoch
        is_best = metrics["macro_f1"] > best_f1
        if is_best:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), save_path)

        print(f"Epoch {epoch + 1}/{args.epochs} | loss {total_loss / len(train_loader):.4f} | "
              f"macro F1 {metrics['macro_f1']:.3f} | acc {metrics['accuracy']:.3f}"
              f"{'  <- saved' if is_best else ''}", flush=True)


if __name__ == "__main__":
    main()
