"""Training loop for the RNN and Transformer Seq2Seq models."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import BOS, EOS, PAD, load_multi30k
from .models import Seq2SeqRNN, TransformerSeq2Seq, count_parameters


@dataclass
class Seq2SeqConfig:
    model: str = "rnn"
    attention: bool = True
    epochs: int = 10
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    emb_dim: int = 256
    hidden_dim: int = 256
    d_model: int = 256
    nhead: int = 4
    layers: int = 3
    ffn: int = 512
    dropout: float = 0.2
    label_smoothing: float = 0.1
    clip: float = 1.0
    warmup_steps: int = 400
    patience: int = 4
    seed: int = 42
    max_len: int = 100
    num_workers: int = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_model(config: Seq2SeqConfig, src_vocab: int, tgt_vocab: int) -> nn.Module:
    if config.model == "rnn":
        return Seq2SeqRNN(
            src_vocab,
            tgt_vocab,
            emb_dim=config.emb_dim,
            hidden_dim=config.hidden_dim,
            attention=config.attention,
            dropout=config.dropout,
        )
    if config.model == "transformer":
        return TransformerSeq2Seq(
            src_vocab,
            tgt_vocab,
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.layers,
            dim_feedforward=config.ffn,
            dropout=config.dropout,
        )
    raise ValueError(f"unknown model: {config.model}")


def build_scheduler(optimizer, total_steps: int, warmup_steps: int) -> LambdaLR:
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, schedule)


def loss_for_batch(model: nn.Module, batch, criterion: nn.Module, device: torch.device):
    src, tgt, src_lens, tgt_lens = [item.to(device) for item in batch]
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    logits = model(src, src_lens, tgt_in)
    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
    return loss, logits, tgt_out


def run_epoch(model, loader, criterion, optimizer, scheduler, device, config, scaler, train: bool):
    model.train(train)
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                loss_sum, logits, tgt_out = loss_for_batch(model, batch, criterion, device)
            n_tokens = int((tgt_out != PAD).sum().item())
            loss_mean = loss_sum / max(1, n_tokens)
            if train:
                if scaler is not None:
                    scaler.scale(loss_mean).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss_mean.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
                    optimizer.step()
                scheduler.step()
        total_loss += float(loss_sum.item())
        total_tokens += n_tokens
    return total_loss / max(1, total_tokens)


def train_model(config: Seq2SeqConfig, data_dir: Path, output_dir: Path):
    set_seed(config.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_multi30k(seed=config.seed, batch_size=config.batch_size, num_workers=config.num_workers, max_len=config.max_len)
    train_loader, val_loader = data["train"], data["validation"]
    model = build_model(config, len(data["src_vocab"]), len(data["tgt_vocab"])).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=config.label_smoothing, reduction="sum")
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps, config.warmup_steps)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scheduler, device, config, scaler, True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, scheduler, device, config, scaler, False)
        elapsed = time.perf_counter() - epoch_started
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_ppl": round(math.exp(min(20, train_loss)), 3),
                "val_ppl": round(math.exp(min(20, val_loss)), 3),
                "epoch_s": round(elapsed, 2),
            }
        )
        print(
            f"epoch {epoch:02d} train {train_loss:.4f} val {val_loss:.4f} "
            f"ppl {math.exp(min(20, val_loss)):.2f} {elapsed:.1f}s",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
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
    training_seconds = time.perf_counter() - started
    torch.save(model.state_dict(), output_dir / "model.pt")
    metadata = {
        "config": asdict(config),
        "device": str(device),
        "parameters": count_parameters(model),
        "src_vocab": len(data["src_vocab"]),
        "tgt_vocab": len(data["tgt_vocab"]),
        "sizes": data["sizes"],
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 6),
        "train_seconds": round(training_seconds, 2),
        "history": history,
    }
    with (output_dir / "training.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return model, data, metadata