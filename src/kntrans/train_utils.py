"""KN-12: loss + LR schedule (+ small helpers used by the training loop).   -> src/kntrans/train_utils.py"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
import yaml

from kntrans.config import PAD_ID


def lr_scale(step: int, warmup: int) -> float:
    """Inverse-sqrt schedule with linear warmup (Vaswani et al.), normalized so the peak is 1.0.

    `step` counts optimizer updates starting at 0. Multiply by the peak lr from the config.
      s = step + 1 ;  scale = min(s / warmup, sqrt(warmup / s))
    """
    s = step + 1
    return min(s / warmup, math.sqrt(warmup / s))


def smoothed_loss_sum(logits: torch.Tensor, target: torch.Tensor, eps: float,
                      ignore_index: int = PAD_ID) -> torch.Tensor:
    """SUM over non-pad tokens of  (1-eps) * NLL + eps * mean_over_vocab(-log p).

    Returned as a sum (not mean) so gradient accumulation can divide by the TOTAL token count of
    the whole optimizer step, which weights every real token equally.
    logits (N, V), target (N,)
    """
    return F.cross_entropy(logits.float(), target, ignore_index=ignore_index,
                           label_smoothing=eps, reduction="sum")


def _parse(raw: str):
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return yaml.safe_load(raw)


def apply_overrides(cfg, items: list[str]) -> None:
    """--set train.max_steps=20000 model.dropout=0.2  (section.key=value)"""
    for item in items:
        path, _, raw = item.partition("=")
        section, _, key = path.partition(".")
        obj = getattr(cfg, section, None)
        if obj is None or not key or not hasattr(obj, key):
            raise ValueError(f"unknown config key: {path}")
        setattr(obj, key, _parse(raw))
        if hasattr(obj, "__post_init__"):
            obj.__post_init__()


def save_checkpoint(path, model, opt, sched, scaler, step, epoch, best_val, cfg) -> None:
    tmp = str(path) + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "best_val": best_val,
                "cfg": cfg.to_dict()}, tmp)
    os.replace(tmp, path)          # atomic: a crash mid-save never corrupts the previous checkpoint


def load_checkpoint(path, model, opt, sched, scaler, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    return ck["step"], ck["epoch"], ck["best_val"]
