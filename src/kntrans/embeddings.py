"""KN-6: token embeddings + sinusoidal positional encoding.  -> src/kntrans/embeddings.py"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kntrans.config import PAD_ID


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sin/cos positions (Vaswani et al.). Not a parameter, not saved in checkpoints.

    `offset` lets incremental decoding (KN-18) encode a single new token at position t.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal encoding")
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)           # (L,1)
        freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe, persistent=False)
        self.max_len = max_len

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x: (B, T, D) -> x + PE[offset : offset+T]"""
        t = x.size(1)
        if not torch.jit.is_tracing() and offset + t > self.max_len:
            raise ValueError(f"sequence end {offset + t} exceeds max_len {self.max_len}")
        return x + self.pe[offset : offset + t].to(x.dtype)


class TokenEmbedding(nn.Module):
    """Embedding scaled by sqrt(d_model). Weight init std = d_model**-0.5 so the scaled
    embeddings have ~unit variance, and the same matrix works as the tied output projection."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = PAD_ID):
        super().__init__()
        self.d_model = d_model
        self.weight_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.weight_emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.weight_emb.weight[pad_id].zero_()

    @property
    def weight(self) -> torch.Tensor:  # for weight tying with the output layer
        return self.weight_emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.weight_emb(ids) * math.sqrt(self.d_model)


class TransformerEmbedding(nn.Module):
    """token embedding (scaled) + positional encoding + dropout.

    Pass the same `token_emb` to encoder and decoder to share one embedding (tie_embeddings=True).
    """

    def __init__(self, token_emb: TokenEmbedding, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.token_emb = token_emb
        self.pos = SinusoidalPositionalEncoding(token_emb.d_model, max_len)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return self.drop(self.pos(self.token_emb(ids), offset=offset))
