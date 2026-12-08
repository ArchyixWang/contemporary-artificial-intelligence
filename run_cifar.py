"""Run one or all CIFAR-10 experiments and write report figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cifarlab.figures import (
    plot_confusion,
    plot_examples,
    plot_gradcam,
    plot_history,
    plot_model_comparison,
    plot_per_class,
)
from cifarlab.train import CLASSES, TrainConfig, run_experiment

PRESETS = {
    "baseline": dict(epochs=8, lr=1e-3, weight_decay=5e-4, label_smoothing=0.0, augment=False),
    "improved": dict(epochs=12, lr=1e-3, weight_decay=5e-4, label_smoothing=0.1, augment=True),
    "resnet18": dict(epochs=5, lr=3e-4, weight_decay=1e-4, label_smoothing=0.1, augment=True),
}


def run_one(name: str, args, output_root: Path) -> dict:
    preset = dict(PRESETS[name])
    if args.epochs is not None:
        preset["epochs"] = args.epochs
    config = TrainConfig(
        model=name,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        **preset,
    )
    out_dir = output_root / name
    result = run_experiment(config, args.data_dir, out_dir)
    metrics = result["metrics"]
    history = result["history"]
    predictions = result["predictions"]
    plot_history(history, name, out_dir / "history.png")
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion(cm, out_dir / "confusion_matrix.png", f"{name} confusion matrix")
    plot_per_class(metrics["per_class_acc"], out_dir / "per_class_acc.png", f"{name} per-class accuracy")
    wrong = np.where(predictions["predictions"] != predictions["targets"])[0]
    confidence = predictions["probs"][np.arange(len(predictions["targets"])), predictions["predictions"]]
    wrong = wrong[np.argsort(-confidence[wrong])][:16]
    plot_examples(
        predictions["images"],
        predictions["targets"],
        predictions["predictions"],
        predictions["probs"],
        out_dir / "misclassified.png",
        f"{name}: top confident errors",
        indices=wrong,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plot_gradcam(
        result["model"],
        predictions["images"],
        predictions["targets"],
        out_dir / "gradcam.png",
        device,
        n=8,
    )
    return {
        "model": name,
        "test_acc": metrics["test_acc"],
        "val_acc": metrics["val_acc"],
        "parameters": metrics["parameters"],
        "train_seconds": metrics["train_seconds"],
        "best_epoch": metrics["best_epoch"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["baseline", "improved", "resnet18", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=None, help="override the preset epoch count")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ["baseline", "improved", "resnet18"] if args.model == "all" else [args.model]
    summary = []
    for name in names:
        print(f"=== {name} ===", flush=True)
        summary.append(run_one(name, args, args.output_dir))
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    plot_model_comparison(summary, args.output_dir / "model_comparison.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()