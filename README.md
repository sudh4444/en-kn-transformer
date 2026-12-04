# kntrans: English → Kannada translation

This repository implements a PyTorch encoder-decoder Transformer, its training and evaluation
pipeline, and an ONNX export path for mobile inference.

## Setup

Python 3.10 or later is required. Install a PyTorch build suitable for your machine first (for a
Quadro K2200, make sure it supports CUDA architecture `sm_50`), then install the project:

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate PyTorch build for your platform.
pip install -e ".[dev,export]"
pytest
```

`.[dev,export]` installs the project, pytest, and the optional ONNX dependencies. PyTorch is
installed separately because the appropriate wheel depends on the hardware. On a CUDA machine,
run `python scripts/check_env.py` to verify that PyTorch can use the GPU.

## End-to-end workflow

1. Put aligned English and Kannada text files in `data/raw/` (one sentence per line, same order).
2. Clean and split the parallel corpus. Pass FLORES dev and devtest sentences with `--exclude` so
   evaluation material does not leak into training.
3. Train one shared SentencePiece tokenizer from the training split.
4. Build token caches for train and validation, then inspect the batches and optionally run the
   overfit sanity check.
5. Train the model. Checkpoints go to `checkpoints/<run-name>/`; TensorBoard logs go to
   `runs/<run-name>/`.
6. Evaluate on FLORES, translate new input, or export the selected checkpoint to ONNX.

```bash
python scripts/clean_data.py --fmt parallel \
  --src data/raw/train.en --tgt data/raw/train.kn \
  --exclude data/flores200/dev.eng_Latn data/flores200/dev.kan_Knda \
            data/flores200/devtest.eng_Latn data/flores200/devtest.kan_Knda

python scripts/train_tokenizer.py --config configs/small.yaml
python scripts/build_cache.py --split train
python scripts/build_cache.py --split valid
python scripts/inspect_batches.py
python scripts/overfit_test.py --config configs/small.yaml

python scripts/train.py --config configs/small.yaml --run-name en-kn-small
python scripts/evaluate.py --ckpt checkpoints/en-kn-small/best.pt --split dev
python scripts/translate.py --ckpt checkpoints/en-kn-small/best.pt \
  --text "I am going to the market."
python scripts/export_onnx.py --ckpt checkpoints/en-kn-small/best.pt \
  --out-dir exports/en-kn-small --verify
```

The FLORES text files are not included in Git. Place the paired files at
`data/flores200/{dev,devtest}.{eng_Latn,kan_Knda}` before using the exclusion or evaluation
commands. The cleaning script writes `train.en`, `train.kn`, `valid.en`, `valid.kn`, and
`clean_stats.json` to `data/processed/`. See [data/README.md](data/README.md) for corpus layout and
[scripts/README.md](scripts/README.md) for each command.

### Workflow chart

```mermaid
flowchart TD
    A[Aligned English-Kannada corpus] --> B[clean_data.py]
    F[FLORES dev and devtest] -. exclusion list .-> B
    B --> C[Processed train and valid text]
    C --> D[train_tokenizer.py<br/>shared SentencePiece model from train]
    C --> E[build_cache.py<br/>token arrays and offsets]
    D --> E
    E --> G[train.py<br/>Transformer training]
    G --> H[Best and latest checkpoints]
    G --> I[TensorBoard logs]
    H --> J[evaluate.py on FLORES]
    F --> J
    H --> K[translate.py]
    H --> L[export_onnx.py<br/>FP32 and optional INT8]
```

## Project layout

- [`configs/`](configs/): tiny, small, and base model/training settings.
- [`scripts/`](scripts/): command-line programs for cleaning, tokenization, training, evaluation,
  translation, and export.
- [`src/kntrans/`](src/kntrans/): model, data, decoding, evaluation, and training library.
- [`tests/`](tests/): unit tests; run all with `pytest`.
- [`data/`](data/): local corpora, cleaned text, token caches, and FLORES evaluation files.
- [`tokenizer/`](tokenizer/): generated SentencePiece model and vocabulary.
- `checkpoints/`, `runs/`, `outputs/`, and `exports/`: generated training and inference artifacts.

Data, tokenizer model/vocabulary, checkpoints, caches, logs, and exports are ignored by Git. Keep
corpus files aligned line-for-line and do not use FLORES evaluation sentences as training examples.

## Model and hardware notes

The `small` configuration is the main target (about 26M parameters) for a 4GB Quadro K2200.
Training defaults to FP32: this Maxwell GPU does not provide fast FP16 or BF16. The project uses
plain attention and token-budgeted batches with gradient accumulation to manage VRAM. `tiny` is
for quick pipeline/debug runs; `base` is a larger stretch configuration.
