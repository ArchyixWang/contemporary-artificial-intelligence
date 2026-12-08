"""Multi30k data pipeline with a shared, reproducible vocabulary."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, counter: Counter, min_freq: int = 2, max_size: int = 12000):
        self.itos = list(SPECIALS)
        seen = set(SPECIALS)
        for token, count in counter.most_common():
            if count < min_freq or len(self.itos) >= max_size:
                break
            if token in seen:
                continue
            self.itos.append(token)
            seen.add(token)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(token, UNK) for token in tokens]
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids: list[int], strip_special: bool = True) -> list[str]:
        tokens = []
        for index in ids:
            if index >= len(self.itos):
                continue
            token = self.itos[index]
            if strip_special and token in {"<pad>", "<bos>", "<eos>"}:
                if token == "<eos>":
                    break
                continue
            tokens.append(token)
        return tokens

    def to_text(self, ids: list[int]) -> str:
        return detokenize(self.decode(ids))


def detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s+'\s*", "'", text)
    return text.strip()


@dataclass
class Example:
    src: list[int]
    tgt: list[int]


class TranslationDataset(Dataset):
    def __init__(self, rows, src_vocab: Vocab, tgt_vocab: Vocab, max_len: int = 100):
        self.rows = rows
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Example:
        row = self.rows[index]
        src = self.src_vocab.encode(tokenize(row["de"]))[: self.max_len]
        tgt = self.tgt_vocab.encode(tokenize(row["en"]))[: self.max_len]
        if src[-1] != EOS:
            src.append(EOS)
        if tgt[-1] != EOS:
            tgt.append(EOS)
        return Example(src, tgt)


def collate(batch: list[Example]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(item.src) for item in batch], batch_first=True, padding_value=PAD
    )
    tgt = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(item.tgt) for item in batch], batch_first=True, padding_value=PAD
    )
    src_lens = (src != PAD).sum(dim=1)
    tgt_lens = (tgt != PAD).sum(dim=1)
    return src, tgt, src_lens, tgt_lens


def load_multi30k(seed: int = 42, batch_size: int = 128, num_workers: int = 2, max_len: int = 100):
    raw = load_dataset("bentrevett/multi30k")
    counter_de: Counter = Counter()
    counter_en: Counter = Counter()
    for row in raw["train"]:
        counter_de.update(tokenize(row["de"]))
        counter_en.update(tokenize(row["en"]))
    src_vocab = Vocab(counter_de, min_freq=2, max_size=12000)
    tgt_vocab = Vocab(counter_en, min_freq=2, max_size=12000)
    train_set = TranslationDataset(raw["train"], src_vocab, tgt_vocab, max_len)
    val_set = TranslationDataset(raw["validation"], src_vocab, tgt_vocab, max_len)
    test_set = TranslationDataset(raw["test"], src_vocab, tgt_vocab, max_len)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return {
        "train": train_loader,
        "validation": val_loader,
        "test": test_loader,
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "raw_test": raw["test"],
        "raw_validation": raw["validation"],
        "sizes": {split: len(raw[split]) for split in ("train", "validation", "test")},
    }


def corpus_stats(raw) -> dict:
    de_lengths = [len(tokenize(row["de"])) for row in raw["train"]]
    en_lengths = [len(tokenize(row["en"])) for row in raw["train"]]
    return {
        "de_mean_tokens": round(sum(de_lengths) / len(de_lengths), 2),
        "en_mean_tokens": round(sum(en_lengths) / len(en_lengths), 2),
        "de_max_tokens": max(de_lengths),
        "en_max_tokens": max(en_lengths),
    }