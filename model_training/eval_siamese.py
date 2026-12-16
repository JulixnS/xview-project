import argparse
import inspect
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import preprocessing
from dataset_classes import BuildingCropDataset
from model_training.metrics import compute_damage_metrics, compute_per_disaster_metrics
from model_training.models import SiameseCNN


def find_pair_builder():
    # The function in preprocessing.py that builds the pair list from a folder
    for _, fn in inspect.getmembers(preprocessing, inspect.isfunction):
        if fn.__module__ == preprocessing.__name__ and "_pre_disaster.png" in inspect.getsource(fn):
            return fn
    raise SystemExit("Could not find the pair-building function in preprocessing.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="lr3e-4")
    parser.add_argument("--test-dir", default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only use this many image pairs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_pairs = preprocessing.build_pairs(Path(args.test_dir))
    if args.limit:
        test_pairs = test_pairs[:args.limit]
    test_data = BuildingCropDataset(test_pairs)
    print(f"{len(test_pairs)} image pairs, {len(test_data)} building crops", flush=True)
    loader = DataLoader(test_data, batch_size=args.batch_size, num_workers=args.workers)

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints" / args.run
    model = SiameseCNN().to(device)
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device))
    model.eval()

    preds, targets = [], []
    with torch.no_grad():
        for before, after, labels in loader:
            logits = model(before.to(device), after.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    metrics = compute_damage_metrics(preds, targets)
    disasters = [s["pair"]["disaster"] for s in test_data.samples]
    per_disaster = compute_per_disaster_metrics(preds, targets, disasters)

    out = ckpt_dir / ("test_summary.json" if not args.limit else "test_summary_limit.json")
    with open(out, "w") as f:
        json.dump({"overall": metrics, "per_disaster": per_disaster}, f, indent=2)

    print("TEST RESULTS for run", args.run)
    print({k: round(v, 3) for k, v in metrics.items() if isinstance(v, (int, float))})
    print("saved to", out)


if __name__ == "__main__":
    main()
