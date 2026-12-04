"""Print parameter count and rough training-state memory for a config."""
import sys

from kntrans.config import Config, estimate_params, estimate_state_memory_mb

path = sys.argv[1] if len(sys.argv) > 1 else "configs/small.yaml"
cfg = Config.from_yaml(path)
n = estimate_params(cfg.model)
print(f"{path}")
print(f"  params:            {n / 1e6:.1f}M")
print(f"  int8 size (approx): {n / 1024**2:.0f} MB")
print(f"  fp32 train state:  {estimate_state_memory_mb(n):.0f} MB (weights+grads+Adam, no activations)")
print("  activations scale with max_tokens_per_batch; measure with torch.cuda.max_memory_allocated()")
