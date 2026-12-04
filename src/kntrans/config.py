"""Config dataclasses + YAML loading + closed-form parameter/memory estimates.

No torch import here, so config tests run anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

# Special token ids; the SentencePiece tokenizer (KN-4) must be trained with these.
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    n_enc_layers: int = 6
    n_dec_layers: int = 4
    dropout: float = 0.1
    max_len: int = 128
    tie_embeddings: bool = True  # one shared embedding for src, tgt and output projection

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


@dataclass
class TrainConfig:
    max_tokens_per_batch: int = 3000   # token-based batching, not sentence-based
    grad_accum_steps: int = 8
    lr: float = 7e-4
    warmup_steps: int = 4000
    label_smoothing: float = 0.1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    max_steps: int = 100_000
    precision: str = "fp32"            # K2200 (Maxwell): no bf16, no fast fp16 -> stay fp32
    seed: int = 1234
    ckpt_dir: str = "checkpoints"
    log_dir: str = "runs"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_params(m: ModelConfig) -> int:
    """Closed-form parameter count for a pre-LN encoder-decoder transformer."""
    d, ff = m.d_model, m.d_ff
    attn = 4 * (d * d + d)                 # Q,K,V,O projections with bias
    ffn = d * ff + ff + ff * d + d
    ln = 2 * d
    enc_layer = attn + ffn + 2 * ln
    dec_layer = 2 * attn + ffn + 3 * ln    # self-attn + cross-attn
    emb = m.vocab_size * d
    if not m.tie_embeddings:
        emb *= 3                           # src emb + tgt emb + output projection
    final_norms = 2 * ln
    return emb + m.n_enc_layers * enc_layer + m.n_dec_layers * dec_layer + final_norms


def estimate_state_memory_mb(n_params: int) -> float:
    """fp32 weights (4B) + grads (4B) + Adam m,v (8B) = 16 bytes/param. Excludes activations."""
    return n_params * 16 / 1024**2
