import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting.plot_history import BLUE, GRID, TEXT_PRIMARY, TEXT_SECONDARY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS = ["No damage", "Minor", "Major", "Destroyed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="path to test_results.json or val_summary.json")
    parser.add_argument("--run-name", default="cnn_baseline")
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    cm = np.array(data["overall"]["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    per_dis = sorted(data["per_disaster"].items(), key=lambda item: item[1]["macro_f1"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax_cm, ax_dis) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    ax_cm.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax_cm.set_xticks(range(4), LABELS, rotation=20, ha="right", color=TEXT_SECONDARY)
    ax_cm.set_yticks(range(4), LABELS, color=TEXT_SECONDARY)
    ax_cm.set_xlabel("Predicted", color=TEXT_SECONDARY)
    ax_cm.set_ylabel("True", color=TEXT_SECONDARY)
    ax_cm.set_title("Normalized confusion matrix", loc="left", fontsize=12, color=TEXT_PRIMARY)
    for i in range(4):
        for j in range(4):
            color = "white" if cm_norm[i, j] > 0.5 else TEXT_PRIMARY
            ax_cm.text(j, i, f"{cm_norm[i, j]:.1%}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8, color=color)

    names = [d for d, _ in per_dis]
    scores = [m["macro_f1"] for _, m in per_dis]
    ax_dis.barh(names, scores, color=BLUE)
    ax_dis.set_xlim(0, 1)
    ax_dis.grid(axis="x", color=GRID, linewidth=0.8)
    ax_dis.set_axisbelow(True)
    for side in ("top", "right"):
        ax_dis.spines[side].set_visible(False)
    ax_dis.set_xlabel("Macro F1", color=TEXT_SECONDARY)
    ax_dis.set_title("Per-disaster Macro F1", loc="left", fontsize=12, color=TEXT_PRIMARY)
    for idx, (score, (_, m)) in enumerate(zip(scores, per_dis)):
        ax_dis.text(score + 0.015, idx, f"{score:.3f} (n={m['count']})", va="center", fontsize=8, color=TEXT_PRIMARY)

    fig.suptitle(f"Evaluation: {args.run_name} (Macro F1 {data['overall']['macro_f1']:.3f})", x=0.01, ha="left", fontsize=14, color=TEXT_PRIMARY)
    fig.tight_layout()
    out_path = PROJECT_ROOT / "plots" / args.run_name.split("_")[0] / f"{args.run_name}_eval.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")