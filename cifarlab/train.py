"""Training, evaluation and explainability for the CIFAR-10 experiment."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .data import CIFAR_STD, CIFAR_MEAN, make_loaders
from .models import build_model

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class TrainConfig:
    model: str = "baseline"
    epochs: int = 12
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 5e-4
    seed: int = 42
    num_workers: int = 2
    label_smoothing: float = 0.0
    patience: int = 6
    augment: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> int:
    return int((logits.argmax(dim=1) == targets).sum().item())


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_sum += float(loss.item()) * targets.size(0)
        correct += accuracy_from_logits(logits, targets)
        total += targets.size(0)
    return loss_sum / max(1, total), correct / max(1, total)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        loss_sum += float(loss.item()) * targets.size(0)
        correct += accuracy_from_logits(logits, targets)
        total += targets.size(0)
    return loss_sum / max(1, total), correct / max(1, total)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_images: list[torch.Tensor] = []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        all_logits.append(logits.cpu())
        all_targets.append(targets)
        all_images.append(images)
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets).numpy()
    images = torch.cat(all_images)
    probs = torch.softmax(logits, dim=1).numpy()
    return {
        "targets": targets,
        "predictions": logits.argmax(dim=1).numpy(),
        "probs": probs,
        "images": images.numpy(),
    }


def run_experiment(config: TrainConfig, data_dir: Path, output_dir: Path) -> dict:
    set_seed(config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, n_train, n_val, n_test = make_loaders(
        data_dir,
        seed=config.seed,
        batch_size=config.batch_size,
        augment=config.augment,
        num_workers=config.num_workers,
    )
    model = build_model(config.model).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history: list[dict[str, float]] = []
    best_val = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_s": round(elapsed, 2),
            }
        )
        print(
            f"epoch {epoch:02d} train {train_loss:.4f}/{train_acc:.4f} "
            f"val {val_loss:.4f}/{val_acc:.4f} {elapsed:.1f}s",
            flush=True,
        )
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    total_train_s = time.perf_counter() - started
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    predictions = collect_predictions(model, test_loader, device)

    cm = confusion_matrix(predictions["targets"], predictions["predictions"], labels=list(range(10)))
    per_class = cm.diagonal() / np.maximum(1, cm.sum(axis=1))
    confidence = predictions["probs"][np.arange(len(predictions["targets"])), predictions["predictions"]]
    wrong = np.where(predictions["predictions"] != predictions["targets"])[0]
    wrong = wrong[np.argsort(-confidence[wrong])][:20]

    np.save(output_dir / "confusion_matrix.npy", cm)
    np.save(output_dir / "test_images.npy", predictions["images"])
    np.save(output_dir / "test_probs.npy", predictions["probs"])
    np.save(output_dir / "test_targets.npy", predictions["targets"])
    np.save(output_dir / "test_predictions.npy", predictions["predictions"])
    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    metrics = {
        "model": config.model,
        "config": asdict(config),
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_size": n_train,
        "val_size": n_val,
        "test_size": n_test,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val, 6),
        "val_loss": round(val_loss, 6),
        "val_acc": round(val_acc, 6),
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 6),
        "train_seconds": round(total_train_s, 2),
        "per_class_acc": {CLASSES[i]: round(float(per_class[i]), 6) for i in range(10)},
        "confusion_matrix": cm.tolist(),
        "misclassified": [
            {
                "index": int(i),
                "true": CLASSES[int(predictions["targets"][i])],
                "pred": CLASSES[int(predictions["predictions"][i])],
                "confidence": round(float(confidence[i]), 6),
            }
            for i in wrong
        ],
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return {"model": model, "metrics": metrics, "history": history, "predictions": predictions}


def denormalize(images: np.ndarray) -> np.ndarray:
    mean = np.array(CIFAR_MEAN).reshape(1, 3, 1, 1)
    std = np.array(CIFAR_STD).reshape(1, 3, 1, 1)
    result = images * std + mean
    return np.clip(result, 0, 1)