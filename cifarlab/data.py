"""Fast CIFAR-10 loading from a local uint8 cache with a stratified split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def build_transforms(augment: bool):
    normalize = v2.Normalize(CIFAR_MEAN, CIFAR_STD)
    if augment:
        train_tf = v2.Compose(
            [
                v2.RandomCrop(32, padding=4, padding_mode="reflect"),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                v2.ToDtype(torch.float32, scale=True),
                normalize,
                v2.RandomErasing(p=0.2, scale=(0.02, 0.15), value="random"),
            ]
        )
    else:
        train_tf = v2.Compose([v2.ToDtype(torch.float32, scale=True), normalize])
    test_tf = v2.Compose([v2.ToDtype(torch.float32, scale=True), normalize])
    return train_tf, test_tf


def _materialize_cache(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train_images": data_dir / "train_images.npy",
        "train_labels": data_dir / "train_labels.npy",
        "test_images": data_dir / "test_images.npy",
        "test_labels": data_dir / "test_labels.npy",
    }
    if all(path.exists() for path in paths.values()):
        return paths
    raw = load_dataset("uoft-cs/cifar10")
    for split, prefix in (("train", "train"), ("test", "test")):
        images = np.stack(
            [np.asarray(row["img"].convert("RGB"), dtype=np.uint8).transpose(2, 0, 1) for row in raw[split]]
        )
        labels = np.asarray(raw[split]["label"], dtype=np.int64)
        np.save(paths[f"{prefix}_images"], images)
        np.save(paths[f"{prefix}_labels"], labels)
    return paths


def stratified_split(targets: np.ndarray, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets.tolist()):
        by_class.setdefault(int(label), []).append(index)
    generator = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for label in sorted(by_class):
        indices = by_class[label]
        order = torch.randperm(len(indices), generator=generator).tolist()
        n_val = round(val_size * len(indices) / len(targets))
        val_indices.extend(indices[i] for i in order[:n_val])
        train_indices.extend(indices[i] for i in order[n_val:])
    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


class CIFARArrays(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: list[int], transform):
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = self.indices[position]
        image = torch.from_numpy(self.images[index])
        return self.transform(image), int(self.labels[index])


def make_loaders(
    data_dir: Path,
    seed: int,
    batch_size: int,
    augment: bool,
    num_workers: int = 2,
    val_size: int = 5000,
):
    paths = _materialize_cache(data_dir)
    train_images = np.load(paths["train_images"], mmap_mode="r")
    train_labels = np.load(paths["train_labels"])
    test_images = np.load(paths["test_images"], mmap_mode="r")
    test_labels = np.load(paths["test_labels"])
    train_idx, val_idx = stratified_split(train_labels, val_size, seed)
    train_tf, test_tf = build_transforms(augment)
    train_set = CIFARArrays(train_images, train_labels, train_idx, train_tf)
    val_set = CIFARArrays(train_images, train_labels, val_idx, test_tf)
    test_set = CIFARArrays(test_images, test_labels, list(range(len(test_labels))), test_tf)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, test_loader, len(train_idx), len(val_idx), len(test_set)