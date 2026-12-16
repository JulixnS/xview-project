import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
run = sys.argv[1] if len(sys.argv) > 1 else "lr3e-4"
root = Path(__file__).resolve().parent
summary = json.loads((root / "checkpoints" / run / "test_summary.json").read_text())
out = root.parent / "plots" / "siamesecnn" / run / "test"
out.mkdir(parents=True, exist_ok=True)

# Confusion matrix
counts = np.array(summary["overall"]["confusion_matrix"])
share = counts / counts.sum(axis=1, keepdims=True)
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
plt.title(f"Test confusion matrix ({run})")
plt.savefig(out / "confusionMatrix.png", dpi=200, bbox_inches="tight")
plt.close()

# F1 by disaster
per = summary["per_disaster"]
names = sorted(per)
f1 = np.array([[per[n][f"f1_{c}"] for c in CLASSES] for n in names])
true_counts = np.array([np.array(per[n]["confusion_matrix"]).sum(axis=1) for n in names])
plt.figure(figsize=(8, 1.5 + 0.55 * len(names)))
plt.imshow(np.ma.masked_where(true_counts == 0, f1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
plt.colorbar(label="Test F1")
for i in range(len(names)):
    for j in range(4):
        n = true_counts[i, j]
        plt.text(j, i, f"{f1[i, j]:.2f} (n={n})" if n else "none", ha="center", va="center",
                 color="white" if n and f1[i, j] > 0.5 else "black", fontsize=8)
plt.xticks(range(4), CLASSES, rotation=30, ha="right")
plt.yticks(range(len(names)), names)
plt.title(f"Test F1 by disaster ({run})")
plt.savefig(out / "confusionDisaster.png", dpi=200, bbox_inches="tight")
plt.close()
print("saved to", out)