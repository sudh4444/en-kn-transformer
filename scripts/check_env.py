"""Sanity-check that this PyTorch build can actually run on your GPU.

The Quadro K2200 is Maxwell (compute capability 5.0 -> sm_50). Newer PyTorch wheels
may drop old architectures, so verify before installing a lot of things.
"""
import sys

import torch

print("torch:", torch.__version__, "| built for CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    print("CUDA not available. Check the NVIDIA driver and that you installed a CUDA build of torch.")
    sys.exit(1)

p = torch.cuda.get_device_properties(0)
sm = f"sm_{p.major}{p.minor}"
free, total = torch.cuda.mem_get_info()
print(f"GPU: {p.name} | compute capability {p.major}.{p.minor} ({sm})")
print(f"VRAM: {free / 1024**3:.2f} GB free of {total / 1024**3:.2f} GB")

arch = torch.cuda.get_arch_list()
print("torch arch list:", arch)
if sm not in arch and not any(a.startswith("compute_") for a in arch):
    print(f"WARNING: {sm} is not in this build's arch list. Install an older torch/CUDA wheel.")

# Kernels must actually launch (catches 'no kernel image is available').
x = torch.randn(512, 512, device="cuda")
y = (x @ x).sum().item()
print("fp32 matmul OK:", y == y)
print("bf16 supported:", torch.cuda.is_bf16_supported(), "(expect False on Maxwell; we train in fp32)")
