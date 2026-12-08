"""Seq2Seq models: GRU encoder-decoder (with optional attention) and Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn

from .data import PAD


class EncoderRNN(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            emb_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.bridge = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.hidden_dim = hidden_dim

    def forward(self, src: torch.Tensor, lengths: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True, padding_value=PAD)
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return outputs, torch.tanh(self.bridge(hidden))


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_dim: int = 256):
        super().__init__()
        self.query = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.key = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: torch.Tensor):
        query = self.query(hidden).unsqueeze(1)
        keys = self.key(encoder_outputs)
        scores = self.v(torch.tanh(query + keys)).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class DecoderRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 256,
        attention: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_dim * 2) if attention else None
        input_dim = emb_dim + (hidden_dim * 2 if attention else 0)
        self.gru = nn.GRU(input_dim, hidden_dim * 2, batch_first=True)
        output_dim = hidden_dim * 4 if attention else hidden_dim * 2
        self.fc = nn.Linear(output_dim, vocab_size)
        self.attention_enabled = attention

    def step(self, token, hidden, encoder_outputs, mask):
        embedded = self.dropout(self.embedding(token))
        if self.attention_enabled:
            context, weights = self.attention(hidden, encoder_outputs, mask)
            output, hidden = self.gru(torch.cat([embedded, context], dim=1).unsqueeze(1), hidden.unsqueeze(0))
            output = output.squeeze(1)
            logits = self.fc(torch.cat([output, context], dim=1))
            return logits, hidden.squeeze(0), weights
        output, hidden = self.gru(embedded.unsqueeze(1), hidden.unsqueeze(0))
        return self.fc(output.squeeze(1)), hidden.squeeze(0), None


class Seq2SeqRNN(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        emb_dim: int = 256,
        hidden_dim: int = 256,
        attention: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = EncoderRNN(src_vocab, emb_dim, hidden_dim, dropout)
        self.decoder = DecoderRNN(tgt_vocab, emb_dim, hidden_dim, attention, dropout)
        self.attention = attention

    def forward(self, src, src_lens, tgt_in):
        encoder_outputs, hidden = self.encoder(src, src_lens)
        mask = src != PAD
        logits = []
        for t in range(tgt_in.size(1)):
            output, hidden, _ = self.decoder.step(tgt_in[:, t], hidden, encoder_outputs, mask)
            logits.append(output)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, src_lens, bos_id: int, eos_id: int, max_len: int = 60):
        encoder_outputs, hidden = self.encoder(src, src_lens)
        mask = src != PAD
        batch = src.size(0)
        tokens = torch.full((batch, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=src.device)
        outputs = []
        attentions = []
        for _ in range(max_len):
            logits, hidden, weights = self.decoder.step(tokens[:, -1], hidden, encoder_outputs, mask)
            next_token = logits.argmax(dim=1)
            outputs.append(next_token)
            if weights is not None:
                attentions.append(weights.cpu())
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            finished |= next_token == eos_id
            if bool(finished.all()):
                break
        result = torch.stack(outputs, dim=1)
        return result, (torch.stack(attentions, dim=1) if attentions else None)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div)
        pe[0, :, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_embedding = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.position = PositionalEncoding(d_model, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.fc = nn.Linear(d_model, tgt_vocab)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src: torch.Tensor, src_pad: torch.Tensor):
        embedded = self.position(self.src_embedding(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(embedded, src_key_padding_mask=src_pad)

    def forward(self, src, src_lens, tgt_in):
        src_pad = src == PAD
        tgt_pad = tgt_in == PAD
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1)).to(src.device).bool()
        memory = self.encode(src, src_pad)
        embedded = self.position(self.tgt_embedding(tgt_in) * math.sqrt(self.d_model))
        output = self.transformer.decoder(
            embedded,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.fc(self.dropout(output))

    @torch.no_grad()
    def generate(self, src, src_lens, bos_id: int, eos_id: int, max_len: int = 60):
        src_pad = src == PAD
        memory = self.encode(src, src_pad)
        batch = src.size(0)
        tokens = torch.full((batch, 1), bos_id, dtype=torch.long, device=src.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=src.device)
        outputs = []
        for _ in range(max_len):
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tokens.size(1)).to(src.device).bool()
            embedded = self.position(self.tgt_embedding(tokens) * math.sqrt(self.d_model))
            decoded = self.transformer.decoder(
                embedded,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_pad,
            )
            next_token = self.fc(decoded[:, -1]).argmax(dim=1)
            outputs.append(next_token)
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            finished |= next_token == eos_id
            if bool(finished.all()):
                break
        return torch.stack(outputs, dim=1), None


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)