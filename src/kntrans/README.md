# `kntrans` library

This package implements the reusable pieces of the English-to-Kannada translation system. It is
imported by the command-line programs in `scripts/`; modules here are library code, not standalone
commands.

| Module | Responsibility |
| --- | --- |
| `config.py` | Typed model/training settings, YAML loading, special-token IDs, parameter estimates. |
| `cleaning.py` | Unicode normalization, Kannada-script checks, pair filters, deterministic pair hashes. |
| `tokenizer.py` | Small SentencePiece wrapper for encoding and decoding sentences. |
| `data.py` | Build token caches, memory-map examples, token-budget batching, and padded collation. |
| `embeddings.py` | Shared token embeddings and sinusoidal position encodings. |
| `attention.py` | Multi-head attention, causal masks, and padding masks. |
| `model.py` | Encoder-decoder Transformer and incremental decoder support. |
| `train_utils.py` | Learning-rate schedule, smoothed loss, config overrides, checkpoint save/load. |
| `utils.py` | Reproducible random seeds and CUDA memory reporting. |
| `decode.py` | Greedy/beam decoding, batching translations, and loading models from checkpoints. |
| `evaluation.py` | Load aligned FLORES files and calculate chrF++/BLEU metrics. |
| `export_onnx.py` | Export encoder/decoder-step graphs and run FP32/INT8 ONNX inference. |
| `__init__.py` | Package marker. |

Typical flow: `cleaning` prepares text; `tokenizer` and `data` turn it into cached batches; `model`
is optimized with `train_utils`; `decode` and `evaluation` assess predictions; `export_onnx`
packages a checkpoint for ONNX Runtime. Run tests from the repository root with `pytest`.
