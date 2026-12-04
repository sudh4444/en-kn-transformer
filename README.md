# kntrans: English -> Kannada transformer from scratch

Goal: write a transformer in PyTorch, train it on a 4GB Quadro K2200, deploy int8 on an ARM Android phone.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
# install torch first (a build whose arch list includes sm_50), then:
pip install -e ".[dev]"
python scripts/check_env.py
python scripts/estimate_params.py configs/small.yaml
pytest
```

## Layout
- `configs/`: tiny (debug), small (main, ~26M), base (stretch, ~52M)
- `src/kntrans/`: library code (config, model, data, train, decode, eval)
- `scripts/`: runnable entry points
- `tests/`: unit tests (every model component gets a numerical test)
- `data/raw`, `data/processed`, `tokenizer/`, `checkpoints/`, `runs/`: git-ignored artifacts

## Hardware notes (Quadro K2200, Maxwell sm_50, 4GB)
- Train in **fp32**: no bf16, and fp16 is not fast on this GPU.
- No FlashAttention; `torch.compile` (Triton) is unavailable. Plain attention is fine at max_len 128.
- Use token-based batches + gradient accumulation to fit VRAM.
