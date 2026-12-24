"""Project 5 manifest and text/image access from the course zip archive."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

LABELS = ["positive", "negative", "neutral"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
TRAIN_NAME = "project5/train.txt"
TEST_NAME = "project5/test_without_label.txt"
DATA_PREFIX = "project5/data/"


@dataclass
class Sample:
    guid: str
    label: int | None
    text: str
    image: Image.Image


def clean_text(text: str) -> str:
    text = text.replace("\ufffd", " ").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^RT\s+@\w+:?", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "no text"


def _manifest(z: zipfile.ZipFile, name: str, has_label: bool) -> list[tuple[str, int | None]]:
    lines = z.read(name).decode("utf-8").splitlines()[1:]
    rows: list[tuple[str, int | None]] = []
    for line in lines:
        if not line.strip():
            continue
        guid, tag = line.split(",", 1)
        rows.append((guid.strip(), LABEL_TO_ID[tag.strip()] if has_label else None))
    return rows


def load_manifest(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        return _manifest(z, TRAIN_NAME, True), _manifest(z, TEST_NAME, False)


def iter_samples(
    zip_path: Path,
    manifest: list[tuple[str, int | None]],
    *,
    clean: bool = True,
    with_images: bool = True,
):
    with zipfile.ZipFile(zip_path) as z:
        for guid, label in manifest:
            raw = z.read(f"{DATA_PREFIX}{guid}.txt").decode("utf-8", errors="replace")
            text = clean_text(raw) if clean else raw.strip()
            image = None
            if with_images:
                image = Image.open(io.BytesIO(z.read(f"{DATA_PREFIX}{guid}.jpg"))).convert("RGB")
            yield Sample(guid=guid, label=label, text=text, image=image)


def dataset_stats(zip_path: Path) -> dict:
    train, test = load_manifest(zip_path)
    counts = {label: 0 for label in LABELS}
    for _, label in train:
        counts[LABELS[label]] += 1
    with zipfile.ZipFile(zip_path) as z:
        text_lengths = [
            len(z.read(f"{DATA_PREFIX}{guid}.txt").decode("utf-8", errors="replace").strip())
            for guid, _ in train
        ]
    return {
        "train": len(train),
        "test": len(test),
        "label_counts": counts,
        "text_length_mean": round(sum(text_lengths) / len(text_lengths), 2),
    }