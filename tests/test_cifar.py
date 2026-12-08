from __future__ import annotations

import numpy as np
import torch

from cifarlab.data import stratified_split
from cifarlab.models import build_model


def test_stratified_split_sizes_and_disjoint():
    labels = [i % 10 for i in range(1000)]
    train, val = stratified_split(np.asarray(labels), 200, 42)
    assert len(train) == 800 and len(val) == 200
    assert not set(train) & set(val)
    counts = {label: 0 for label in range(10)}
    for index in val:
        counts[labels[index]] += 1
    assert set(counts.values()) == {20}


def test_models_forward():
    x = torch.randn(2, 3, 32, 32)
    for name in ("baseline", "improved"):
        model = build_model(name)
        assert model(x).shape == (2, 10)
        assert hasattr(model, "gradcam_layer")