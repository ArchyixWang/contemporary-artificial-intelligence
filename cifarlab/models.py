"""Models used in the CIFAR-10 experiment."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, optional batch norm and pooling."""

    def __init__(self, in_channels: int, out_channels: int, use_bn: bool, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchCNN(nn.Module):
    """Plain three-block CNN baseline (no BN, dropout or augmentation)."""

    def __init__(self, num_classes: int = 10, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, width, use_bn=False),
            ConvBlock(width, width * 2, use_bn=False),
            ConvBlock(width * 2, width * 4, use_bn=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 4, num_classes)
        self.gradcam_layer = self.features[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        return self.classifier(x)


class ImprovedCNN(nn.Module):
    """Same topology as ScratchCNN with BN, dropout and a wider classifier."""

    def __init__(self, num_classes: int = 10, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, width, use_bn=True, dropout=0.0),
            ConvBlock(width, width * 2, use_bn=True, dropout=0.05),
            ConvBlock(width * 2, width * 4, use_bn=True, dropout=0.1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )
        self.gradcam_layer = self.features[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_resnet18(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """CIFAR-adapted ResNet-18; ImageNet weights are optional."""

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.gradcam_layer = model.layer4[-1]
    return model


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    name = name.lower()
    if name == "baseline":
        return ScratchCNN(num_classes=num_classes)
    if name == "improved":
        return ImprovedCNN(num_classes=num_classes)
    if name in {"resnet18", "resnet"}:
        return build_resnet18(num_classes=num_classes, pretrained=True)
    raise ValueError(f"unknown model: {name}")