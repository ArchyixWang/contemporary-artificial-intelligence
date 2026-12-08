"""Generation, metrics and visualisations for Seq2Seq experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import BOS, EOS, detokenize, tokenize
from .models import count_parameters

NAVY = "#17324d"
ORANGE = "#d97706"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})


@torch.no_grad()
def generate_test(model, loader, tgt_vocab, device, max_len: int = 60):
    model.eval()
    hyps: list[str] = []
    sources: list[str] = []
    attentions = None
    offset = 0
    for batch in loader:
        src, tgt, src_lens, _ = [item.to(device) for item in batch]
        generated, attn = model.generate(src, src_lens, BOS, EOS, max_len=max_len)
        for row in generated.cpu().tolist():
            hyps.append(tgt_vocab.to_text(row))
        if attn is not None and attentions is None:
            attentions = attn[:, :1].cpu()
        offset += src.size(0)
    rows = loader.dataset.rows
    sources = [row["de"] for row in rows]
    refs = [row["en"] for row in rows]
    return {"sources": sources, "refs": refs, "hyps": hyps, "attention": attentions}


def text_metrics(hyps: list[str], refs: list[str]) -> dict[str, float]:
    import sacrebleu
    from rouge_score import rouge_scorer

    references = [refs]
    bleu = {}
    for order in (1, 2, 4):
        metric = sacrebleu.BLEU(max_ngram_order=order, effective_order=True)
        bleu[f"bleu{order}"] = round(float(metric.corpus_score(hyps, references).score), 3)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = np.mean([scorer.score(ref, hyp)["rougeL"].fmeasure for ref, hyp in zip(refs, hyps)])
    return {**bleu, "rougeL": round(float(rouge) * 100, 3)}


def save_predictions(result: dict, path: Path, n_examples: int = 12) -> None:
    payload = {
        "metrics": text_metrics(result["hyps"], result["refs"]),
        "examples": [
            {"de": src, "ref": ref, "hyp": hyp}
            for src, ref, hyp in zip(result["sources"], result["refs"], result["hyps"])
        ][:n_examples],
        "all": [
            {"de": src, "ref": ref, "hyp": hyp}
            for src, ref, hyp in zip(result["sources"], result["refs"], result["hyps"])
        ],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def plot_history(history: list[dict], title: str, path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.plot(epochs, [row["train_loss"] for row in history], color=NAVY, marker="o", ms=2.5, label="train")
    ax.plot(epochs, [row["val_loss"] for row in history], color=ORANGE, marker="s", ms=2.5, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("token cross entropy")
    ax.set_title(title)
    ax.grid(color="#e1e5ea", lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(summary: list[dict], path: Path) -> None:
    names = [row["name"] for row in summary]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    axes[0].bar(names, [row["params"] / 1e6 for row in summary], color=["#8a8f98", "#3d6b99", "#d97706"][: len(names)])
    axes[0].set_ylabel("parameters (M)")
    axes[0].set_title("model size")
    axes[1].bar(names, [row["train_seconds"] / 60 for row in summary], color=["#8a8f98", "#3d6b99", "#d97706"][: len(names)])
    axes[1].set_ylabel("minutes")
    axes[1].set_title("training time")
    axes[2].bar(names, [row["bleu4"] for row in summary], color=["#8a8f98", "#3d6b99", "#d97706"][: len(names)])
    axes[2].set_ylabel("BLEU-4")
    axes[2].set_title("test quality")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", color="#e1e5ea", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_attention(attention: torch.Tensor, src_tokens: list[str], hyp: str, path: Path, title: str) -> None:
    matrix = attention[:, 0, : len(src_tokens)].numpy()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    image = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(matrix.shape[0]))
    ylabels = hyp.split()
    ylabels = (ylabels + [""] * matrix.shape[0])[: matrix.shape[0]]
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.set_xlabel("source tokens (German)")
    ax.set_ylabel("generated tokens (English)")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)