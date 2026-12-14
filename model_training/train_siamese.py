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

    # 1. Split by image, so buildings from one image never land in both sets
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=0.15, random_state=42, stratify=[p["disaster"] for p in pairs]
    )
    if args.limit:
        train_pairs = train_pairs[:args.limit]
        val_pairs = val_pairs[:max(4, args.limit // 4)]

    # 2. Datasets and loaders. Before and after get the same random flips
    transform = A.Compose(
        [A.Resize(128, 128), A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
         A.Normalize(), ToTensorV2()],
        additional_targets={"after": "image"},
    )
    train_data = BuildingCropDataset(train_pairs, transform)
    val_data = BuildingCropDataset(val_pairs)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
