from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cuda_memory_report(tag: str = "") -> str:
    import torch

    if not torch.cuda.is_available():
        return f"[{tag}] cuda not available"
    alloc = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    return f"[{tag}] allocated={alloc:.0f}MB peak={peak:.0f}MB"
