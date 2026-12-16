import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
run = sys.argv[1] if len(sys.argv) > 1 else "siamese_scratch"
folder = Path(__file__).resolve().parent / "checkpoints" / run
out = Path(__file__).resolve().parent.parent / "plots" / "siamesecnn" / run
out.mkdir(parents=True, exist_ok=True)

history = json.loads((folder / "history.json").read_text())
epochs = [h["epoch"] for h in history]
best = max(history, key=lambda h: h["macro_f1"])

# Loss curves
plt.figure()
plt.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
plt.plot(epochs, [h["val_loss"] for h in history], marker="o", label="validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Loss ({run})")
plt.legend()
plt.savefig(out / "loss.png", dpi=200, bbox_inches="tight")

# F1 curves
plt.figure()
for name in CLASSES:
    plt.plot(epochs, [h[f"f1_{name}"] for h in history], marker="o", label=name)
plt.plot(epochs, [h["macro_f1"] for h in history], "k--", label="macro")
plt.xlabel("Epoch")
plt.ylabel("Validation F1")
plt.title(f"F1 by class ({run})")
plt.ylim(0, 1)
plt.legend()
plt.savefig(out / "f1.png", dpi=200, bbox_inches="tight")

# Confusion matrix at the best epoch
counts = np.array(best["confusion_matrix"])
share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
plt.figure(figsize=(7, 5.5))
plt.imshow(share, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="Share of true class")
for i in range(4):
    for j in range(4):
        plt.text(j, i, f"{share[i, j]:.0%}\n({counts[i, j]})", ha="center", va="center",
                 color="white" if share[i, j] > 0.5 else "black")
plt.xticks(range(4), CLASSES, rotation=30, ha="right")
plt.yticks(range(4), CLASSES)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"Confusion matrix, epoch {best['epoch']} ({run})")
plt.savefig(out / "confusionMatrix.png", dpi=200, bbox_inches="tight")

# F1 by disaster and class at the best epoch
per_disaster = json.loads((folder / "val_summary.json").read_text())["per_disaster"]
names = list(per_disaster)
f1 = np.array([[per_disaster[d][f"f1_{c}"] for c in CLASSES] for d in names])
# Number of true buildings of each class. With none, there is nothing to score
true_counts = np.array([np.sum(per_disaster[d]["confusion_matrix"], axis=1) for d in names])
plt.figure(figsize=(8, 1.5 + 0.55 * len(names)))
plt.imshow(np.ma.masked_where(true_counts == 0, f1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
plt.colorbar(label="Validation F1")
for i in range(len(names)):
    for j in range(4):
        n = true_counts[i, j]
        plt.text(j, i, f"{f1[i, j]:.2f} (n={n})" if n else "none", ha="center", va="center",
                 fontsize=8, color="white" if n and f1[i, j] > 0.5 else "black")
plt.xticks(range(4), CLASSES, rotation=30, ha="right")
plt.yticks(range(len(names)), names)
plt.title(f"F1 by disaster, epoch {best['epoch']} ({run})")
plt.savefig(out / "confusionDisaster.png", dpi=200, bbox_inches="tight")