from __future__ import annotations

from pathlib import Path

import torch

from multimodallab.data import LABELS, clean_text
from multimodallab.models import build_model


def test_clean_text_removes_url_and_mentions_but_keeps_hashtags():
    text = clean_text("RT @user: Great day! #happy https://t.co/abc")
    assert "http" not in text and "@user" not in text
    assert "#happy" in text and "Great day!" in text


def test_all_models_forward_shape():
    image = torch.randn(4, 512)
    text = torch.randn(4, 512)
    for name in ("text", "image", "concat", "late", "gated", "interaction"):
        model = build_model(name)
        logits = model(image, text)
        assert logits.shape == (4, 3)


def test_test_file_format():
    path = Path(__file__).resolve().parent.parent / "test_without_label.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "guid,tag"
    assert len(lines) == 512
    for line in lines[1:]:
        guid, tag = line.split(",")
        assert guid.isdigit()
        assert tag in LABELS