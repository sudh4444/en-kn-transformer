"""KN-7: multi-head attention written from scratch.  -> src/kntrans/attention.py

Mask convention (everywhere in this repo): boolean, True = may attend, broadcastable to
(B, heads, T_q, T_k).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kntrans.config import PAD_ID


def causal_mask(t: int, device=None) -> torch.Tensor:
    """(1,1,T,T) lower-triangular: position i may attend to positions <= i."""
    return torch.tril(torch.ones(t, t, dtype=torch.bool, device=device)).view(1, 1, t, t)


def padding_mask(ids: torch.Tensor, pad_id: int = PAD_ID) -> torch.Tensor:
    """(B,T) token ids -> (B,1,1,T), True where the key is a real token."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


class MultiHeadAttention(nn.Module):
    """Self-attention if `memory` is None, otherwise cross-attention (queries from x, keys/values from memory)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model, self.h, self.dk = d_model, n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.dk).transpose(1, 2)  # (B,h,T,dk)

    def project_kv(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project and split keys/values into (B, h, T, dk) for reuse across incremental steps."""
        return self._split(self.k_proj(kv)), self._split(self.v_proj(kv))

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               mask: torch.Tensor | None = None, return_weights: bool = False):
        """Scaled dot-product attention over pre-split (B, h, T, dk) tensors."""
        b, _, tq, _ = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)   # (B,h,Tq,Tk)
        if mask is not None:
            if mask.dtype == torch.bool:
                # finfo.min (not -inf): a fully-masked row becomes uniform instead of NaN
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        attn = self.attn_drop(torch.softmax(scores, dim=-1))

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, tq, self.d_model)
        out = self.o_proj(out)
        return (out, attn) if return_weights else out

    def forward(self, x, memory=None, mask=None, return_weights: bool = False):
        kv = x if memory is None else memory
        q = self._split(self.q_proj(x))
        k, v = self.project_kv(kv)
        return self.attend(q, k, v, mask=mask, return_weights=return_weights)
