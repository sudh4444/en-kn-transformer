# Model and training configurations

The YAML files in this folder are read by `kntrans.config.Config.from_yaml` and passed to training,
tokenizer, evaluation, and diagnostic scripts.

| File | Intended use | Approximate size |
| --- | --- | --- |
| `tiny.yaml` | Debugging and short end-to-end checks | Small |
| `small.yaml` | Main Quadro K2200 training target | 26M parameters |
| `base.yaml` | Larger experiments on a roomier/faster GPU | 52M parameters |

Each file has two sections:

- `model`: vocabulary size, embedding width, attention heads, feed-forward width, encoder/decoder
  depth, dropout, and maximum sequence length.
- `train`: token budget per batch, gradient accumulation, optimizer learning rate and warmup,
  precision, and other training controls.

Use a config from the repository root:

```bash
python scripts/estimate_params.py configs/small.yaml
python scripts/train.py --config configs/small.yaml --run-name en-kn-small
```

Training settings can be overridden without editing the YAML:

```bash
python scripts/train.py --config configs/small.yaml --run-name quick \
  --set train.max_steps=1000 train.grad_accum_steps=2
```

Keep the tokenizer vocabulary size consistent with the model config. Tokenizer IDs for padding,
unknown, beginning-of-sequence, and end-of-sequence are shared constants in `kntrans.config`.
