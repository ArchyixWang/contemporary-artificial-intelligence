"""Run the CLIP-feature fusion experiments and write the test prediction file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multimodallab.data import LABELS, dataset_stats
from multimodallab.train import MODEL_CONFIGS, TrainConfig, run_config, write_test_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parents[1] / "project5.zip")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent / "outputs/cache/features.npz")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--configs", nargs="+", default=list(MODEL_CONFIGS))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-model", default="late")
    args = parser.parse_args()

    data = dict(np.load(args.cache, allow_pickle=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TrainConfig(epochs=args.epochs, folds=args.folds, seed=args.seed)
    results = {}
    all_probs = {}
    for name in args.configs:
        if name not in MODEL_CONFIGS:
            raise ValueError(f"unknown config: {name}")
        print(f"=== {name} ===", flush=True)
        metrics, oof_probs, test_probs = run_config(name, data, config, device, args.output_dir)
        results[name] = metrics
        all_probs[name] = test_probs
        print(
            f"{name}: acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
            f"fold_std={metrics['fold_accuracy_std']:.4f}",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    summary = {
        "dataset": dataset_stats(args.zip),
        "labels": LABELS,
        "config": {"epochs": args.epochs, "folds": args.folds, "seed": args.seed},
        "models": {},
    }
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(existing.get("models"), dict):
            summary["models"].update(existing["models"])
    summary["models"].update(results)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(args.output_dir / "test_probs.npz", **all_probs)

    final_name = args.final_model if args.final_model in all_probs else max(
        [name for name in results if name in {"concat", "late", "gated", "gated_balanced"}],
        key=lambda name: results[name]["accuracy"],
    )
    final_probs = all_probs[final_name]
    test_guid = data["test_guid"]
    predicted = write_test_predictions(args.output_dir / "test_without_label.txt", test_guid, final_probs, args.zip)
    predicted_root = Path(__file__).resolve().parent / "test_without_label.txt"
    predicted_root.write_text((args.output_dir / "test_without_label.txt").read_text(encoding="utf-8"), encoding="utf-8")
    counts = {label: predicted.count(label) for label in LABELS}
    summary["final_model"] = final_name
    summary["test_label_counts"] = counts
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("final model:", final_name, "test counts:", counts)
    print(json.dumps({k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()