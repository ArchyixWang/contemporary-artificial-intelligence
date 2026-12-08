"""Compute the required BERTScore with microsoft/deberta-large-mnli.

Run this once after ``run_seq2seq.py`` has produced predictions.json files.
All models are scored in one batch so the backbone is loaded only once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from bert_score import score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--models", nargs="+", default=["rnn", "rnn_noattn", "transformer"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    payloads = []
    candidates = []
    references = []
    for name in args.models:
        path = args.output_dir / name / "predictions.json"
        if not path.exists():
            print(f"skip {name}: no predictions")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["all"]
        start = len(candidates)
        candidates.extend(row["hyp"] for row in rows)
        references.extend(row["ref"] for row in rows)
        payloads.append((name, payload, start, len(candidates)))

    precision, recall, f1 = score(
        candidates,
        references,
        model_type="microsoft/deberta-large-mnli",
        lang="en",
        device=device,
        batch_size=args.batch_size,
        verbose=True,
    )
    for name, payload, start, end in payloads:
        metrics = {
            "bertscore_f1": round(float(f1[start:end].mean().item()) * 100, 3),
            "bertscore_precision": round(float(precision[start:end].mean().item()) * 100, 3),
            "bertscore_recall": round(float(recall[start:end].mean().item()) * 100, 3),
        }
        payload["metrics"].update(metrics)
        (args.output_dir / name / "predictions.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        metric_path = args.output_dir / name / "metrics.json"
        if metric_path.exists():
            combined = json.loads(metric_path.read_text(encoding="utf-8"))
            combined.update(metrics)
            metric_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, metrics)

    summary_path = args.output_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for row in summary:
            metric_path = args.output_dir / row["name"] / "metrics.json"
            if metric_path.exists():
                row.update(json.loads(metric_path.read_text(encoding="utf-8")))
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()