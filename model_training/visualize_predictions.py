import random
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_training.models import UNet, MaskRCNN, OurCNN
from model_training.metrics import compute_metrics
from model_training.train_maskrcnn import MASK_THRESHOLD
from dataset_classes import load_image, load_mask
from preprocessing import build_pairs

# === Best runs and val-chosen thresholds ===
RUNS = {
    "unet": ("unet_resnet50_lr1e-3_enc1e-4_cosine_fliprot_40ep", 0.5),
    "maskrcnn": ("maskrcnn_anchors8-128_lr1e-4_cosine_20ep", 0.3),
    "ourcnn": ("ourcnn_lr1e-3_cosine", 0.5),
}
NAMES = {"unet": "UNet", "maskrcnn": "Mask R-CNN", "ourcnn": "OurCNN"}
NORMALIZE = A.Compose([A.Normalize(), ToTensorV2()])


def load_model(name, device):
    run, thresh = RUNS[name]
    checkpoint = torch.load(Path(__file__).resolve().parent / "checkpoints" / run / "best.pt",
                            map_location=device, weights_only=False)
    config = checkpoint["config"]
    if name == "unet":
        model = UNet(encoder_name=config.get("encoder", "resnet34"), pretrained=False)
    elif name == "ourcnn":
        model = OurCNN()
    else:
        anchors = tuple(int(s) for s in config.get("anchor_sizes", "32,64,128,256,512").split(","))
        model = MaskRCNN(pretrained=False, anchor_sizes=anchors, score_thresh=thresh)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), thresh


def predict(name, model, thresh, img, device):
    """Returns (binary mask, display image, title note)."""
    with torch.no_grad():
        if name == "maskrcnn":
            x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(device)
            out = model([x])[0]
            masks = (out["masks"][:, 0] > MASK_THRESHOLD).cpu().numpy()
            masks = masks[out["scores"].cpu().numpy() >= thresh]
            display = img.astype(np.float32) / 255 * 0.5
            rng = np.random.default_rng(0)
            for m in masks:
                display[m] = display[m] * 0.3 + rng.uniform(0.3, 1.0, 3) * 0.7
            return masks.any(axis=0) if len(masks) else np.zeros(img.shape[:2], bool), display, f"{len(masks)} detections"
        probs = torch.sigmoid(model(NORMALIZE(image=img)["image"][None].to(device)))[0, 0].cpu().numpy()
        return probs > thresh, probs, "probability"


def error_map(img, pred, truth):
    out = img.astype(np.float32) / 255 * 0.35
    out[pred & truth] = (0.1, 0.8, 0.1)
    out[pred & ~truth] = (0.9, 0.1, 0.1)
    out[~pred & truth] = (0.2, 0.4, 1.0)
    return out


if __name__ == "__main__":
    # === Arguments ===
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="unet,maskrcnn,ourcnn")
    parser.add_argument("--per-disaster", type=int, default=2, help="random test images per disaster")
    parser.add_argument("--stems", default=None, help="comma list like hurricane-matthew_00000012, overrides --per-disaster")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-dir", default="test")
    parser.add_argument("--out-dir", default="plots/predictions")
    args = parser.parse_args()
    models = args.models.split(",")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # === Pick images ===
    test_pairs = build_pairs(Path(args.test_dir))
    stem = lambda p: p["before_image"].name.replace("_pre_disaster.png", "")
    if args.stems:
        wanted = set(args.stems.split(","))
        chosen = [p for p in test_pairs if stem(p) in wanted]
    else:
        by_disaster = defaultdict(list)
        for p in test_pairs:
            if load_mask(p["before_mask"]).any():
                by_disaster[p["disaster"]].append(p)
        rng = random.Random(args.seed)
        chosen = [p for d in sorted(by_disaster) for p in rng.sample(by_disaster[d], min(args.per_disaster, len(by_disaster[d])))]
    print(f"Visualizing {len(chosen)} test images with {models} on {device}", flush=True)

    loaded = {m: load_model(m, device) for m in models}

    # === One figure per image: top row predictions, bottom row error maps ===
    for p in chosen:
        img = load_image(p["before_image"])
        truth = load_mask(p["before_mask"]).astype(bool)
        cols = 2 + len(models)
        fig, axes = plt.subplots(2, cols, figsize=(4 * cols, 9), layout="constrained")
        for ax in axes.flat:
            ax.axis("off")
        axes[0, 0].imshow(img)
        axes[0, 0].set_title("Before image")
        axes[0, 1].imshow(truth, cmap="gray")
        axes[0, 1].set_title(f"Ground truth ({truth.mean():.1%} building)")
        axes[1, 0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in [(0.1, 0.8, 0.1), (0.9, 0.1, 0.1), (0.2, 0.4, 1.0)]],
                          labels=["correct (TP)", "false building (FP)", "missed (FN)"], loc="center", fontsize=12)

        for i, m in enumerate(models):
            model, thresh = loaded[m]
            pred, display, note = predict(m, model, thresh, img, device)
            tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
            f1 = compute_metrics(tp, fp, fn)["f1"]
            axes[0, 2 + i].imshow(display, cmap="magma", vmin=0, vmax=1)
            axes[0, 2 + i].set_title(f"{NAMES[m]} {note}")
            axes[1, 2 + i].imshow(error_map(img, pred, truth))
            axes[1, 2 + i].set_title(f"{NAMES[m]} @ {thresh}: F1 {f1:.3f}")

        fig.suptitle(stem(p), fontsize=14)
        fig.savefig(out_dir / f"{stem(p)}.png", dpi=110)
        plt.close(fig)
        print(f"Saved {out_dir / (stem(p) + '.png')}", flush=True)
