"""KN-8/9/10: encoder, decoder, full transformer (pre-LN).   -> src/kntrans/model.py

  src ids ──embed──> [EncoderLayer x N] ──LN──> memory
  tgt_in  ──embed──> [DecoderLayer x M (self-attn, cross-attn on memory, FFN)] ──LN──> h
  logits = h @ E^T      (E = shared embedding matrix when tie_embeddings=True)

Pre-LN:  x = x + Dropout(Sublayer(LayerNorm(x)))   -> trains stably without long warmup.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kntrans.attention import MultiHeadAttention, causal_mask, padding_mask
from kntrans.config import ModelConfig
from kntrans.embeddings import TokenEmbedding, TransformerEmbedding


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)
        for lin in (self.w1, self.w2):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        return self.w2(self.drop(F.relu(self.w1(x))))     # ReLU: cheap and int8-friendly on mobile


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.attn = MultiHeadAttention(d, cfg.n_heads, cfg.dropout)
        self.ffn = FeedForward(d, cfg.d_ff, cfg.dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, src_mask):
        x = x + self.drop(self.attn(self.ln1(x), mask=src_mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.self_attn = MultiHeadAttention(d, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(d, cfg.n_heads, cfg.dropout)
        self.ffn = FeedForward(d, cfg.d_ff, cfg.dropout)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, self_mask, src_mask):
        x = x + self.drop(self.self_attn(self.ln1(x), mask=self_mask))
        x = x + self.drop(self.cross_attn(self.ln2(x), memory=memory, mask=src_mask))
        return x + self.drop(self.ffn(self.ln3(x)))

    def forward_step(self, x, past_k, past_v, cross_k, cross_v, src_mask):
        """Single-token incremental decoder layer step updating self-attention KV cache."""
        h1 = self.ln1(x)
        q = self.self_attn._split(self.self_attn.q_proj(h1))
        k_new, v_new = self.self_attn.project_kv(h1)
        k_all = torch.cat([past_k, k_new], dim=2)
        v_all = torch.cat([past_v, v_new], dim=2)
        x = x + self.drop(self.self_attn.attend(q, k_all, v_all))

        qc = self.cross_attn._split(self.cross_attn.q_proj(self.ln2(x)))
        x = x + self.drop(self.cross_attn.attend(qc, cross_k, cross_v, mask=src_mask))
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x, k_all, v_all


class Encoder(nn.Module):
    def __init__(self, embed: TransformerEmbedding, cfg: ModelConfig):
        super().__init__()
        self.embed = embed
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_enc_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, src, src_mask):
        x = self.embed(src)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, embed: TransformerEmbedding, cfg: ModelConfig):
        super().__init__()
        self.embed = embed
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_dec_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, tgt_in, memory, src_mask):
        t = tgt_in.size(1)
        # causal AND not-padding. (B,1,T,T)
        self_mask = causal_mask(t, tgt_in.device) & padding_mask(tgt_in)
        x = self.embed(tgt_in)
        for layer in self.layers:
            x = layer(x, memory, self_mask, src_mask)
        return self.norm(x)

    def forward_step(self, token_id, step, self_k, self_v, cross_k, cross_v, src_mask):
        """Run one decoding step for token_id (B, 1) at position `step` (int or 1-element Tensor)."""
        if isinstance(step, int):
            x = self.embed(token_id, offset=step)
        else:
            pos = F.embedding(step, self.embed.pos.pe).unsqueeze(1).to(self.embed.token_emb.weight.dtype)
            x = self.embed.drop(self.embed.token_emb(token_id) + pos)
        new_ks, new_vs = [], []
        for i, layer in enumerate(self.layers):
            x, k_all, v_all = layer.forward_step(x, self_k[i], self_v[i], cross_k[i], cross_v[i], src_mask)
            new_ks.append(k_all)
            new_vs.append(v_all)
        return self.norm(x)[:, 0], torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        src_tok = TokenEmbedding(cfg.vocab_size, d)
        tgt_tok = src_tok if cfg.tie_embeddings else TokenEmbedding(cfg.vocab_size, d)
        self.encoder = Encoder(TransformerEmbedding(src_tok, cfg.max_len, cfg.dropout), cfg)
        self.decoder = Decoder(TransformerEmbedding(tgt_tok, cfg.max_len, cfg.dropout), cfg)
        if not cfg.tie_embeddings:
            self.out_proj = nn.Linear(d, cfg.vocab_size, bias=False)

    @property
    def out_weight(self) -> torch.Tensor:
        if self.cfg.tie_embeddings:
            return self.decoder.embed.token_emb.weight      # weight tying: output = embedding^T
        return self.out_proj.weight

    def encode(self, src):
        src_mask = padding_mask(src)
        return self.encoder(src, src_mask), src_mask

    def encode_kv(self, src):
        """Encode source once and precompute decoder cross-attention K/V for all layers."""
        memory, src_mask = self.encode(src)
        cross_ks, cross_vs = [], []
        for layer in self.decoder.layers:
            ck, cv = layer.cross_attn.project_kv(memory)
            cross_ks.append(ck)
            cross_vs.append(cv)
        return torch.stack(cross_ks, dim=0), torch.stack(cross_vs, dim=0), src_mask

    def empty_self_kv(self, batch_size: int, device=None, dtype: torch.dtype = torch.float32):
        """Create zero-length self-attention KV cache tensors (L_dec, B, H, 0, dk)."""
        shape = (self.cfg.n_dec_layers, batch_size, self.cfg.n_heads, 0, self.cfg.d_model // self.cfg.n_heads)
        return torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype)

    def decode(self, tgt_in, memory, src_mask):
        return F.linear(self.decoder(tgt_in, memory, src_mask), self.out_weight)   # (B, T, V)

    def decode_step(self, token_id, step, self_k, self_v, cross_k, cross_v, src_mask):
        """Single-step KV-cached decoding returning (logits (B, V), new_self_k, new_self_v)."""
        h, new_k, new_v = self.decoder.forward_step(token_id, step, self_k, self_v, cross_k, cross_v, src_mask)
        return F.linear(h, self.out_weight), new_k, new_v

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())     # shared (tied) params are counted once
