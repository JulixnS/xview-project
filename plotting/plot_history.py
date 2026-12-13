"""
Plot the learning curves saved in a training run's history.json.

Run from the project root:
    python -m plotting.plot_history                        # unet_baseline
    python -m plotting.plot_history --run-name some_run

Reads  model_training/checkpoints/<run-name>/history.json
Saves  plots/<model>/<run-name>_learning_curves.png  (model = run name prefix, e.g. unet, ourcnn, maskrcnn)

Two panels, side by side:
  left   train vs validation loss
  right  validation precision, recall, F1, and IoU
Loss and the metrics have different scales, so they get separate panels instead of
sharing one chart with two y axes. A dashed line marks the best F1 epoch, the one
saved as best.pt.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # draw straight to a file, no window needed (works on the cluster too)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Colorblind checked categorical palette, always assigned in this order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN = "#ee7fac", "#008a17"

MASKRCNN_LOSSES = [
    ("Mask", "loss_mask"),
    ("Box", "loss_box_reg"),
    ("Classifier", "loss_classifier"),
    ("RPN box", "loss_rpn_box_reg"),
    ("Objectness", "loss_objectness"),
]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=26)   # room for the legend row below it
    ax.set_xlabel("Epoch", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)


def label_line_ends(ax, epochs, series, min_gap):
    """Write each line's name at its right end, nudged apart so labels never overlap."""
    ends = sorted(((values[-1], name) for name, values, _ in series), reverse=True)
    placed = []
    for y, name in ends:
        if placed and placed[-1] - y < min_gap:
            y = placed[-1] - min_gap
        placed.append(y)
        ax.annotate(name, xy=(epochs[-1], y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=10, color=TEXT_PRIMARY, annotation_clip=False)


def mark_best(ax, best_epoch, label=None):
    ax.axvline(best_epoch, color=TEXT_SECONDARY, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
    if label:
        ax.annotate(label, xy=(best_epoch, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(-6, -4), textcoords="offset points",
                    ha="right", va="top", fontsize=9, color=TEXT_SECONDARY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="unet_baseline")
    parser.add_argument("--model", default=None, help="plots/ subfolder (default: run name up to the first _)")
    args = parser.parse_args()
    model_dir = args.model or args.run_name.split("_")[0]

    history_path = PROJECT_ROOT / "model_training" / "checkpoints" / args.run_name / "history.json"
    with open(history_path) as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    is_damage = "macro_f1" in history[0]
    best_key = "macro_f1" if is_damage else "f1"
    best = max(history, key=lambda h: h[best_key])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax_loss, ax_metrics) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Left: loss
    if "val_loss" in history[0]:
        loss_series = [
            ("Train loss", [h["train_loss"] for h in history], BLUE),
            ("Val loss", [h["val_loss"] for h in history], ORANGE),
        ]
        loss_title = "Loss"
        loss_ylabel = "Cross-entropy loss" if is_damage else "BCE loss"
    else:
        colors = [ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
        loss_series = [("Total", [h["train_loss"] for h in history], BLUE)]
        loss_series += [(name, [h[key] for h in history], color)
                        for (name, key), color in zip(MASKRCNN_LOSSES, colors) if key in history[0]]
        loss_title, loss_ylabel = "Training loss", "Loss"

    for name, values, color in loss_series:
        ax_loss.plot(epochs, values, color=color, linewidth=2, label=name, solid_capstyle="round")
    style_axes(ax_loss, loss_title, loss_ylabel)
    ax_loss.set_ylim(bottom=0)
    mark_best(ax_loss, best["epoch"])
    loss_range = max(max(v) for _, v, _ in loss_series)
    label_line_ends(ax_loss, epochs, loss_series, min_gap=loss_range * 0.045)

    # Right: validation metrics
    if is_damage:
        metric_series = [
            ("Macro F1", [h["macro_f1"] for h in history], BLUE),
            ("No damage", [h["f1_no-damage"] for h in history], AQUA),
            ("Minor", [h["f1_minor-damage"] for h in history], YELLOW),
            ("Major", [h["f1_major-damage"] for h in history], ORANGE),
            ("Destroyed", [h["f1_destroyed"] for h in history], MAGENTA),
        ]
        metrics_title = "Validation F1 (damage classes)"
        best_label = f"Best Macro F1 {best['macro_f1']:.3f}\n(epoch {best['epoch']})"
    else:
        metric_series = [
            ("Precision", [h["precision"] for h in history], BLUE),
            ("Recall", [h["recall"] for h in history], ORANGE),
            ("F1", [h["f1"] for h in history], AQUA),
            ("IoU", [h["iou"] for h in history], YELLOW),
        ]
        metrics_title = "Validation metrics (building pixels)"
        best_label = f"Best F1 {best['f1']:.3f}\n(epoch {best['epoch']})"

    for name, values, color in metric_series:
        ax_metrics.plot(epochs, values, color=color, linewidth=2, label=name, solid_capstyle="round")
    style_axes(ax_metrics, metrics_title, "Score")
    ax_metrics.set_ylim(0, 1)
    mark_best(ax_metrics, best["epoch"], best_label)
    best_color = BLUE if is_damage else AQUA
    ax_metrics.plot(best["epoch"], best[best_key], "o", markersize=8, color=best_color,
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
    label_line_ends(ax_metrics, epochs, metric_series, min_gap=0.045)

    for ax in (ax_loss, ax_metrics):
        ax.set_xlim(epochs[0], epochs[-1])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # whole epochs only
        # Legend sits in its own row between the panel title and the plot, so no data line crosses it
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(ax.get_lines()), frameon=False,
                  fontsize=9, labelcolor=TEXT_PRIMARY, handlelength=1.5, columnspacing=1.2,
                  borderaxespad=0.2, borderpad=0)

    fig.suptitle(f"Learning curves: {args.run_name}", x=0.01, ha="left",
                 fontsize=14, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 0.97, 1))

    out_path = PROJECT_ROOT / "plots" / model_dir / f"{args.run_name}_learning_curves.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    print(f"Saved {out_path}")
