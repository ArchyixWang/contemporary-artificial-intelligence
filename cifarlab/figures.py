"""Report figures for the CIFAR-10 experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .train import CLASSES, denormalize

NAVY = "#17324d"
BLUE = "#3d6b99"
ORANGE = "#d97706"
GRAY = "#7d8590"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def plot_history(history: list[dict], title: str, path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axes[0].plot(epochs, [row["train_loss"] for row in history], color=NAVY, marker="o", ms=2.5, label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], color=ORANGE, marker="s", ms=2.5, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross entropy")
    axes[0].set_title(f"{title}: loss")
    axes[0].grid(color="#e1e5ea", lw=0.5)
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, [row["train_acc"] * 100 for row in history], color=NAVY, marker="o", ms=2.5, label="train")
    axes[1].plot(epochs, [row["val_acc"] * 100 for row in history], color=ORANGE, marker="s", ms=2.5, label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy (%)")
    axes[1].set_title(f"{title}: accuracy")
    axes[1].grid(color="#e1e5ea", lw=0.5)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                        fontsize=5.5, color="white" if cm[i, j] > cm.max() * 0.55 else "#17324d")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(per_class: dict[str, float], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    values = [per_class[name] * 100 for name in CLASSES]
    bars = ax.bar(CLASSES, values, color=BLUE)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.1f}", ha="center", fontsize=6)
    ax.set_ylim(0, 105)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", color="#e1e5ea", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_examples(
    images: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    probs: np.ndarray,
    path: Path,
    title: str,
    indices: Iterable[int] | None = None,
    n: int = 16,
) -> None:
    if indices is None:
        indices = list(range(min(n, len(images))))
    indices = list(indices)[:n]
    images = denormalize(images)
    cols = 4
    rows = int(np.ceil(len(indices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2, rows * 1.65))
    axes = np.atleast_1d(axes).ravel()
    for ax, index in zip(axes, indices):
        ax.imshow(np.transpose(images[index], (1, 2, 0)))
        conf = probs[index, predictions[index]]
        ax.set_title(f"t:{CLASSES[targets[index]]}\np:{CLASSES[predictions[index]]} ({conf:.2f})", fontsize=6)
        ax.axis("off")
    for ax in axes[len(indices):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        layer.register_forward_hook(self._forward)
        layer.register_full_backward_hook(self._backward)

    def _forward(self, _module, _inputs, output):
        self.activations = output.detach()

    def _backward(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, image: torch.Tensor, class_index: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        logits[0, class_index].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def plot_gradcam(
    model: nn.Module,
    images: np.ndarray,
    targets: np.ndarray,
    path: Path,
    device: torch.device,
    n: int = 8,
) -> None:
    layer = getattr(model, "gradcam_layer", None)
    if layer is None:
        return
    cammer = GradCAM(model, layer)
    images_denorm = denormalize(images)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.4, rows * 1.7))
    axes = np.atleast_1d(axes).ravel()
    for i in range(n):
        tensor = torch.from_numpy(images[i : i + 1]).to(device)
        cam = cammer(tensor, int(targets[i]))
        ax = axes[i]
        ax.imshow(np.transpose(images_denorm[i], (1, 2, 0)))
        ax.imshow(cam, cmap="jet", alpha=0.45)
        ax.set_title(CLASSES[int(targets[i])], fontsize=7)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Grad-CAM on test images", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary: list[dict], path: Path) -> None:
    names = [row["model"] for row in summary]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    axes[0].bar(names, [row["test_acc"] * 100 for row in summary], color=[GRAY, BLUE, ORANGE][: len(names)])
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_title("accuracy")
    axes[1].bar(names, [row["parameters"] / 1e6 for row in summary], color=[GRAY, BLUE, ORANGE][: len(names)])
    axes[1].set_ylabel("parameters (M)")
    axes[1].set_title("model size")
    axes[2].bar(names, [row["train_seconds"] / 60 for row in summary], color=[GRAY, BLUE, ORANGE][: len(names)])
    axes[2].set_ylabel("training time (min)")
    axes[2].set_title("training cost")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", color="#e1e5ea", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)