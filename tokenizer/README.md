# Tokenizer artifacts

This directory is the default output location for the shared English/Kannada SentencePiece model.
The model and vocabulary are generated locally and ignored by Git:

```bash
python scripts/train_tokenizer.py --config configs/small.yaml
```

By default this reads `data/processed/train.en` and `data/processed/train.kn`, and writes
`spm.model` and `spm.vocab` here. Both languages share one vocabulary so the Transformer can share
its input embeddings and output projection. The vocabulary size and special-token IDs must match
the model configuration.

Inspect the result with:

```bash
python scripts/tokenizer_report.py --model tokenizer/spm.model
```

Keep the `.model` file paired with checkpoints trained using it; a different tokenizer changes
token IDs and cannot be substituted for an existing checkpoint. The `.gitkeep` file only preserves
this otherwise-empty output directory in a fresh checkout.
