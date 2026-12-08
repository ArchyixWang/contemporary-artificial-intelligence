from __future__ import annotations

import torch

from seq2seqlab.data import BOS, EOS, PAD, Vocab, tokenize
from seq2seqlab.models import Seq2SeqRNN, TransformerSeq2Seq, count_parameters


def test_vocab_roundtrip():
    vocab = Vocab(__import__("collections").Counter({"hello": 5, "world": 4}), min_freq=2)
    ids = vocab.encode(["hello", "unknown"], add_bos=True, add_eos=True)
    assert ids[0] == BOS and ids[-1] == EOS
    assert vocab.decode(ids) == ["hello", "<unk>"]


def test_tokenize_keeps_punctuation():
    assert tokenize("Ein Hund, zwei Katzen.") == ["ein", "hund", ",", "zwei", "katzen", "."]


def test_seq2seq_shapes_and_parameter_match():
    src = torch.randint(4, 100, (2, 7))
    lens = torch.tensor([7, 5])
    tgt = torch.randint(4, 80, (2, 6))
    rnn = Seq2SeqRNN(100, 80, emb_dim=32, hidden_dim=32, attention=True)
    transformer = TransformerSeq2Seq(100, 80, d_model=32, nhead=4, num_layers=2, dim_feedforward=64)
    assert rnn(src, lens, tgt).shape == (2, 6, 80)
    assert transformer(src, lens, tgt).shape == (2, 6, 80)
    generated, attention = rnn.generate(src, lens, BOS, EOS, max_len=5)
    assert generated.shape == (2, 5)
    assert attention is not None
    ratio = count_parameters(transformer) / count_parameters(rnn)
    assert 0.5 < ratio < 2.0