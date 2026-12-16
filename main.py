import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent

_PLOT_COMMANDS = [
    # U-Net
    [
        "-m", "plotting.plot_history",
        "--run-name", "unet_resnet50_lr1e-3_enc1e-4_cosine_fliprot_40ep",
        "--model", "unet",
    ],
    # Mask R-CNN
    [
        "-m", "plotting.plot_history",
        "--run-name", "maskrcnn_anchors8-128_lr1e-4_cosine_20ep",
        "--model", "maskrcnn",
    ],
    # OurCNN
    [
        "-m", "plotting.plot_history",
        "--run-name", "ourcnn_lr1e-3_cosine",
        "--model", "ourcnn",
    ],
    # Damage CNN
    [
        "-m", "plotting.plot_history",
        "--run-name", "DamageCNN"
    ],
    [
        "-m", "plotting.plot_damage_eval",
        "--results", "model_training/checkpoints/DamageCNN/test_results.json",
        "--run-name", "DamageCNN",
    ],
]


if __name__ == "__main__":
    for command in _PLOT_COMMANDS:
        subprocess.run([sys.executable, *command], cwd=_PROJECT_ROOT, check=True)