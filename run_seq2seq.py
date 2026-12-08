"""Train and evaluate the RNN and Transformer translation models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from seq2seqlab.data import tokenize
from seq2seqlab.evaluate import generate_test, plot_attention, plot_comparison, plot_history, save_predictions, text_metrics
from seq2seqlab.models import count_parameters
from seq2seqlab.train import Seq2SeqConfig, train_model

PRESETS = {
    "rnn": dict(model="rnn", attention=True, epochs=10, lr=3e-4, emb_dim=256, hidden_dim=256, dropout=0.2),
    "rnn_noattn": dict(model="rnn", attention=False, epochs=8, lr=3e-4, emb_dim=256, hidden_dim=256, dropout=0.2),
    "transformer": dict(model="transformer", attention=False, epochs=10, lr=3e-4, d_model=256, nhead=4, layers=4, ffn=1024, dropout=0.1),
}


def run_one(name: str, args, output_root: Path) -> dict:
    preset = dict(PRESETS[name])
    if args.epochs is not None:
        preset["epochs"] = args.epochs
    config = Seq2SeqConfig(
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        max_len=args.max_len,
        **preset,
    )
    out_dir = output_root / name
    model, data, metadata = train_model(config, args.data_dir, out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = generate_test(model, data["test"], data["tgt_vocab"], device, max_len=args.max_decode)
    metrics = text_metrics(result["hyps"], result["refs"])
    save_predictions(result, out_dir / "predictions.json")
    plot_history(metadata["history"], name, out_dir / "loss.png")
    if result["attention"] is not None:
        src_tokens = tokenize(result["sources"][0])
        plot_attention(
            result["attention"],
            src_tokens,
            result["hyps"][0],
            out_dir / "attention.png",
            f"{name}: cross-attention",
        )
    combined = {
        "name": name,
        "params": count_parameters(model),
        "train_seconds": metadata["train_seconds"],
        "best_epoch": metadata["best_epoch"],
        "best_val_loss": metadata["best_val_loss"],
        "src_vocab": metadata["src_vocab"],
        "tgt_vocab": metadata["tgt_vocab"],
        **metrics,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["rnn", "rnn_noattn", "transformer", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--max-decode", type=int, default=60)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ["rnn", "rnn_noattn", "transformer"] if args.model == "all" else [args.model]
    summary = []
    for name in names:
        print(f"=== {name} ===", flush=True)
        summary.append(run_one(name, args, args.output_dir))
    existing_path = args.output_dir / "summary.json"
    if existing_path.exists():
        existing = {row["name"]: row for row in json.loads(existing_path.read_text(encoding="utf-8"))}
        existing.update({row["name"]: row for row in summary})
        summary = [existing[name] for name in ("rnn", "rnn_noattn", "transformer") if name in existing]
    existing_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_comparison(summary, args.output_dir / "comparison.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()