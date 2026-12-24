"""Figures for the multimodal sentiment report."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from multimodallab.data import LABELS, clean_text

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
ZIP = ROOT.parent / "project5.zip"
NAVY = "#17324d"
BLUE = "#3d6b99"
ORANGE = "#d97706"
TEAL = "#2a9d8f"


def pipeline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    boxes = [
        (0.1, 1.55, 1.5, 0.85, "Text\n(raw/clean)", "#e8edf2"),
        (0.1, 0.35, 1.5, 0.85, "Image\nRGB", "#e8edf2"),
        (2.15, 1.55, 1.5, 0.85, "CLIP text\nencoder", "#dbe7f3"),
        (2.15, 0.35, 1.5, 0.85, "CLIP image\nencoder", "#dbe7f3"),
        (4.25, 0.35, 1.55, 2.05, "512-d features\nL2 normalized", "#f4ead8"),
        (6.35, 1.55, 1.5, 0.85, "Text\nhead", "#dbe7f3"),
        (6.35, 0.35, 1.5, 0.85, "Image\nhead", "#dbe7f3"),
        (8.35, 0.95, 1.45, 0.95, "Learnable\nlogit weights", "#f4ead8"),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=color, edgecolor="#9aa7b4", linewidth=0.8))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.2)
    arrows = [((1.6, 1.97), (2.15, 1.97)), ((1.6, 0.77), (2.15, 0.77)), ((3.65, 1.97), (4.25, 1.75)),
              ((3.65, 0.77), (4.25, 0.95)), ((5.8, 1.75), (6.35, 1.97)), ((5.8, 0.95), (6.35, 0.77)),
              ((7.85, 1.97), (8.35, 1.55)), ((7.85, 0.77), (8.35, 1.15))]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=9, color="#55606d", linewidth=0.9))
    ax.text(9.07, 0.58, "3 classes", ha="center", fontsize=6.5, color="#55606d")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def ablation(summary: dict, path: Path) -> None:
    names = ["text_clean", "text_raw", "image", "concat", "late", "gated"]
    labels = ["Text\n(clean)", "Text\n(raw)", "Image", "Concat", "Late", "Gated"]
    acc = [summary["models"][n]["accuracy"] * 100 for n in names]
    f1 = [summary["models"][n]["macro_f1"] * 100 for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    width = 0.36
    bars1 = ax.bar(x - width / 2, acc, width, color=NAVY, label="Accuracy")
    bars2 = ax.bar(x + width / 2, f1, width, color=ORANGE, label="Macro-F1")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 90)
    ax.set_ylabel("score (%)")
    ax.set_title("5-fold out-of-fold comparison")
    ax.grid(axis="y", color="#e1e5ea", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def confusion(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.7, 3.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Late fusion: OOF confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] > matrix.max() * 0.55 else NAVY)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def per_class(metrics: dict, path: Path) -> None:
    per = metrics["per_class"]
    x = np.arange(3)
    width = 0.25
    fig, ax = plt.subplots(figsize=(5.0, 2.5))
    for offset, (key, label, color) in enumerate((("precision", "Precision", NAVY), ("recall", "Recall", BLUE), ("f1", "F1", ORANGE))):
        values = [per[name][key] * 100 for name in LABELS]
        ax.bar(x + (offset - 1) * width, values, width, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0, 105)
    ax.set_ylabel("score (%)")
    ax.set_title("Late fusion: per-class metrics")
    ax.grid(axis="y", color="#e1e5ea", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def bad_cases(path: Path) -> None:
    probs = np.load(OUT / "late/probs.npz", allow_pickle=True)
    oof, y, guids = probs["oof"], probs["y"], probs["test_guid"]
    # training guids are not stored in probs; recover from cache
    cache = np.load(OUT / "cache/features.npz", allow_pickle=True)
    train_guids = cache["train_guid"]
    pred = oof.argmax(axis=1)
    confidence = oof[np.arange(len(y)), pred]
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-confidence[wrong])][:6]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
    with zipfile.ZipFile(ZIP) as z:
        for ax, index in zip(axes.ravel(), wrong):
            guid = str(train_guids[index])
            image = Image.open(io.BytesIO(z.read(f"project5/data/{guid}.jpg"))).convert("RGB")
            text = clean_text(z.read(f"project5/data/{guid}.txt").decode("utf-8", errors="replace"))
            wrapped = "\n".join(text[i:i+42] for i in range(0, min(len(text), 126), 42))
            ax.imshow(image)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"true={LABELS[y[index]]}, pred={LABELS[pred[index]]} ({confidence[index]:.2f})", fontsize=6.2)
            ax.set_xlabel(wrapped, fontsize=4.7, labelpad=1)
    fig.suptitle("High-confidence misclassified validation examples", fontsize=9)
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    pipeline(OUT / "fig_pipeline.png")
    ablation(summary, OUT / "fig_ablation.png")
    confusion(np.asarray(summary["models"]["late"]["confusion_matrix"]), OUT / "fig_confusion.png")
    per_class(summary["models"]["late"], OUT / "fig_per_class.png")
    bad_cases(OUT / "fig_bad_cases.png")
    print("figures written")


if __name__ == "__main__":
    main()