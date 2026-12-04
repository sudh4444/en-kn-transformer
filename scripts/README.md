# Command-line scripts

Run scripts from the repository root after activating the project environment:

```bash
pip install -e ".[dev,export]"
```

Most defaults assume that cleaned text is in `data/processed/`, the shared SentencePiece model is
`tokenizer/spm.model`, token caches are in `data/cache/`, and generated artifacts are in their
matching output directories.

## Recommended pipeline

1. `clean_data.py`: read parallel data, normalize/filter/deduplicate it, exclude benchmark
   sentences, and write train/validation text.
2. `train_tokenizer.py`: train one shared SentencePiece vocabulary using the training split.
3. `tokenizer_report.py`: inspect segmentation, unknown-token rate, and sequence lengths.
4. `build_cache.py`: tokenize train and validation files to memory-mappable arrays.
5. `inspect_batches.py` and `overfit_test.py`: check batching efficiency and basic model behavior.
6. `train.py`: train and save best/latest checkpoints and TensorBoard events.
7. `evaluate.py`, `translate.py`, and `export_onnx.py`: evaluate, infer, and deploy a checkpoint.

## Script reference

| Script | Purpose |
| --- | --- |
| `check_env.py` | Check PyTorch CUDA availability, GPU architecture, and a real matrix-multiply launch. |
| `estimate_params.py` | Estimate parameters and model-state memory for a YAML config. |
| `clean_data.py` | Read parallel, TSV, JSONL, Parquet, or saved Hugging Face data; filter and split pairs. |
| `train_tokenizer.py` | Train a joint English/Kannada SentencePiece model with matching special-token IDs. |
| `tokenizer_report.py` | Report fertility, round-trip behavior, unknown tokens, and lengths. |
| `build_cache.py` | Create token-ID and offset arrays for either the `train` or `valid` split. |
| `inspect_batches.py` | Show token-budget batch statistics and a decoded sample. |
| `overfit_test.py` | Check that a model can memorize a small sample and, on CUDA, probe VRAM use. |
| `train.py` | Train, periodically validate, log metrics, and save resumable checkpoints. |
| `evaluate.py` | Translate a FLORES split and report chrF++, BLEU, and optional spBLEU. |
| `translate.py` | Translate one sentence or a line-oriented input file using a checkpoint. |
| `export_onnx.py` | Export FP32 ONNX graphs and optional INT8 quantized graphs; optionally verify parity/evaluate. |

Get exact flags and defaults with `python scripts/<script>.py --help`. Examples:

```bash
python scripts/clean_data.py --fmt parallel --src data/raw/train.en --tgt data/raw/train.kn
python scripts/train_tokenizer.py --config configs/small.yaml
python scripts/build_cache.py --split train
python scripts/train.py --config configs/small.yaml --run-name en-kn-small
python scripts/evaluate.py --ckpt checkpoints/en-kn-small/best.pt --split dev
```

For Parquet input install `pyarrow`; for saved Hugging Face datasets install `datasets`. ONNX
export dependencies are available with `pip install -e ".[export]"`. Consult the root README for
the complete workflow and FLORES exclusion example.
