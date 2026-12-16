import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent

_PLOT_COMMANDS = [
    # U-Net
    [
        "-m", "plotting.plot_history",
        "--run-name", "UNet",
        "--model", "unet",
    ],
    # Mask R-CNN
    [
        "-m", "plotting.plot_history",
        "--run-name", "MaskRCNN",
        "--model", "maskrcnn",
    ],
    # OurCNN
    [
        "-m", "plotting.plot_history",
        "--run-name", "OurCNN",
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
    # Siamese CNN training plots
    ["-m", "model_training.siamese_plots", "boost1.5"],
    ["-m", "model_training.siamese_plots", "lr3e-4"],
    ["-m", "model_training.siamese_plots", "siamese_scratch"],
    # Siamese CNN test plots
    ["-m", "model_training.test_plots", "lr3e-4"],
]


if __name__ == "__main__":
    for command in _PLOT_COMMANDS:
        subprocess.run([sys.executable, *command], cwd=_PROJECT_ROOT, check=True)