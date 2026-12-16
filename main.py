import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent

_PLOT_COMMANDS = [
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