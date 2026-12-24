"""Fusion architectures over CLIP image and text embeddings."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TextOnly(nn.Module):
    def __init__(self, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.mlp = MLP(512, hidden_dim, dropout)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        return self.mlp(text)


class ImageOnly(nn.Module):
    def __init__(self, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.mlp = MLP(512, hidden_dim, dropout)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        return self.mlp(image)


class ConcatFusion(nn.Module):
    """Early fusion: concatenate the two 512-d embeddings."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.35):
        super().__init__()
        self.mlp = MLP(1024, hidden_dim, dropout)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([text, image], dim=1))


class LateFusion(nn.Module):
    """Late fusion: separate unimodal classifiers with learnable logit weights."""

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.text_head = MLP(512, hidden_dim, dropout)
        self.image_head = MLP(512, hidden_dim, dropout)
        self.log_weights = nn.Parameter(torch.zeros(2))

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.log_weights, dim=0)
        return weights[0] * self.text_head(text) + weights[1] * self.image_head(image)


class GatedFusion(nn.Module):
    """Gated late-interaction fusion with auxiliary unimodal logits."""

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.text_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, hidden_dim), nn.GELU())
        self.image_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, hidden_dim), nn.GELU())
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),
        )
        self.text_aux = nn.Linear(hidden_dim, 3)
        self.image_aux = nn.Linear(hidden_dim, 3)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        t = self.text_proj(text)
        i = self.image_proj(image)
        g = self.gate(torch.cat([t, i], dim=1))
        fused = g * t + (1.0 - g) * i
        return self.head(fused)

    def auxiliary(self, image: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.text_proj(text)
        i = self.image_proj(image)
        return self.text_aux(t), self.image_aux(i)



class InteractionFusion(nn.Module):
    """Early fusion with explicit product and absolute-difference interactions."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.4):
        super().__init__()
        self.mlp = MLP(512 * 4, hidden_dim, dropout)

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        features = torch.cat([text, image, text * image, torch.abs(text - image)], dim=1)
        return self.mlp(features)

def build_model(name: str, hidden_dim: int | None = None, dropout: float = 0.3) -> nn.Module:
    name = name.lower()
    if name == "text":
        return TextOnly(hidden_dim or 256, dropout)
    if name == "image":
        return ImageOnly(hidden_dim or 256, dropout)
    if name == "concat":
        return ConcatFusion(hidden_dim or 512, dropout)
    if name == "late":
        return LateFusion(hidden_dim or 256, dropout)
    if name == "gated":
        return GatedFusion(hidden_dim or 256, dropout)
    if name == "interaction":
        return InteractionFusion(hidden_dim or 512, dropout)
    raise ValueError(f"unknown model: {name}")