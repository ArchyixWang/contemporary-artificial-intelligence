"""5-fold cross-validation, ablations and test prediction for project 5."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .data import LABELS
from .models import GatedFusion, build_model


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    hidden_dim: int = 256
    label_smoothing: float = 0.05
    patience: int = 15
    seed: int = 42
    folds: int = 5
    balanced: bool = False
    standardize: bool = False


MODEL_CONFIGS = {
    "text_clean": dict(model="text", text_key="train_text_clean", test_text_key="test_text_clean"),
    "text_raw": dict(model="text", text_key="train_text_raw", test_text_key="test_text_raw"),
    "image": dict(model="image"),
    "concat": dict(model="concat", hidden_dim=512, dropout=0.35),
    "late": dict(model="late"),
    "gated": dict(model="gated"),
    "gated_balanced": dict(model="gated", balanced=True),
    "concat_balanced": dict(model="concat", hidden_dim=512, dropout=0.35, balanced=True),
    "late_std": dict(model="late", standardize=True),
    "gated_std": dict(model="gated", standardize=True),
    "interaction": dict(model="interaction"),
    "interaction_std": dict(model="interaction", standardize=True),
    "late_512": dict(model="late", hidden_dim=512, dropout=0.4),
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tensors(data, indices: np.ndarray, image_key: str, text_key: str):
    image = torch.from_numpy(data[image_key][indices]).float()
    text = torch.from_numpy(data[text_key][indices]).float()
    return image, text


@torch.no_grad()
def predict(model: nn.Module, image: torch.Tensor, text: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(image), 512):
        logits = model(image[start : start + 512].to(device), text[start : start + 512].to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs)


def train_fold(
    model: nn.Module,
    train_xy,
    val_xy,
    config: TrainConfig,
    device: torch.device,
    class_weights: torch.Tensor | None,
):
    train_image, train_text, train_y = train_xy
    val_image, val_text, val_y = val_xy
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.label_smoothing)
    best_loss = float("inf")
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_y))
        total = 0.0
        for start in range(0, len(train_y), config.batch_size):
            index = permutation[start : start + config.batch_size]
            image = train_image[index].to(device)
            text = train_text[index].to(device)
            target = train_y[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image, text)
            loss = criterion(logits, target)
            if isinstance(model, GatedFusion):
                text_aux, image_aux = model.auxiliary(image, text)
                loss = loss + 0.2 * (
                    criterion(text_aux, target) + criterion(image_aux, target)
                )
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(index)
        scheduler.step()
        val_probs = predict(model, val_image, val_text, device)
        val_logits = torch.from_numpy(np.log(val_probs + 1e-9))
        val_loss = float(criterion(val_logits.to(device), val_y.to(device)).item())
        history.append({"epoch": epoch, "train_loss": round(total / len(train_y), 5), "val_loss": round(val_loss, 5)})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    return model, history


def evaluate_probabilities(y_true: np.ndarray, probs: np.ndarray) -> dict:
    prediction = probs.argmax(axis=1)
    report = classification_report(
        y_true, prediction, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, prediction)), 6),
        "macro_f1": round(float(f1_score(y_true, prediction, average="macro")), 6),
        "weighted_f1": round(float(f1_score(y_true, prediction, average="weighted")), 6),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 6),
                "recall": round(float(report[label]["recall"]), 6),
                "f1": round(float(report[label]["f1-score"]), 6),
            }
            for label in LABELS
        },
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=list(range(len(LABELS)))).tolist(),
    }


def run_config(name: str, data, config: TrainConfig, device: torch.device, output_dir: Path):
    spec = MODEL_CONFIGS[name]
    train_image = data["train_image"]
    train_text = data[spec.get("text_key", "train_text_clean")]
    test_image = data["test_image"]
    test_text = data[spec.get("test_text_key", "test_text_clean")]
    train_y = data["train_y"]
    test_guid = data["test_guid"]
    model_name = spec["model"]
    hidden_dim = spec.get("hidden_dim", config.hidden_dim)
    dropout = spec.get("dropout", config.dropout)
    balanced = spec.get("balanced", config.balanced)
    standardize = spec.get("standardize", config.standardize)

    splitter = StratifiedKFold(n_splits=config.folds, shuffle=True, random_state=config.seed)
    oof_probs = np.zeros((len(train_y), len(LABELS)), dtype=np.float32)
    test_probs = np.zeros((len(test_image), len(LABELS)), dtype=np.float32)
    fold_acc = []
    histories = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(train_image, train_y)):
        set_seed(config.seed + fold)
        model = build_model(model_name, hidden_dim=hidden_dim, dropout=dropout).to(device)
        weights = None
        if balanced:
            counts = np.bincount(train_y[train_idx], minlength=len(LABELS))
            weights = torch.tensor(len(train_idx) / (len(LABELS) * counts), dtype=torch.float32, device=device)
        fold_train_image, fold_val_image, fold_test_image = train_image[train_idx], train_image[val_idx], test_image
        fold_train_text, fold_val_text, fold_test_text = train_text[train_idx], train_text[val_idx], test_text
        if standardize:
            image_scaler = StandardScaler().fit(fold_train_image)
            text_scaler = StandardScaler().fit(fold_train_text)
            fold_train_image = image_scaler.transform(fold_train_image)
            fold_val_image = image_scaler.transform(fold_val_image)
            fold_test_image = image_scaler.transform(fold_test_image)
            fold_train_text = text_scaler.transform(fold_train_text)
            fold_val_text = text_scaler.transform(fold_val_text)
            fold_test_text = text_scaler.transform(fold_test_text)
        train_xy = (
            torch.from_numpy(fold_train_image),
            torch.from_numpy(fold_train_text),
            torch.from_numpy(train_y[train_idx]),
        )
        val_xy = (
            torch.from_numpy(fold_val_image),
            torch.from_numpy(fold_val_text),
            torch.from_numpy(train_y[val_idx]),
        )
        model, history = train_fold(model, train_xy, val_xy, config, device, weights)
        histories.append(history)
        val_probs = predict(model, val_xy[0], val_xy[1], device)
        oof_probs[val_idx] = val_probs
        test_probs += predict(model, torch.from_numpy(fold_test_image), torch.from_numpy(fold_test_text), device) / config.folds
        fold_acc.append(float(accuracy_score(train_y[val_idx], val_probs.argmax(axis=1))))
        print(f"{name} fold {fold + 1}/{config.folds} acc={fold_acc[-1]:.4f}", flush=True)

    metrics = evaluate_probabilities(train_y, oof_probs)
    metrics["fold_accuracy_mean"] = round(float(np.mean(fold_acc)), 6)
    metrics["fold_accuracy_std"] = round(float(np.std(fold_acc)), 6)
    metrics["fold_accuracy"] = [round(value, 6) for value in fold_acc]
    metrics["model"] = name
    metrics["config"] = {**asdict(config), **{k: v for k, v in spec.items() if k != "model"}}
    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(model_dir / "probs.npz", oof=oof_probs, test=test_probs, y=train_y, test_guid=test_guid)
    (model_dir / "history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, oof_probs, test_probs


def write_test_predictions(path: Path, test_guid: np.ndarray, probs: np.ndarray, test_zip: Path):
    import zipfile

    with zipfile.ZipFile(test_zip) as z:
        header = z.read("project5/test_without_label.txt").decode("utf-8").splitlines()[0]
    predicted = [LABELS[index] for index in probs.argmax(axis=1)]
    lines = [header] + [f"{guid},{label}" for guid, label in zip(test_guid, predicted)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return predicted