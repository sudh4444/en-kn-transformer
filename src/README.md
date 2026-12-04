# Python package source

This folder contains the installable `kntrans` package. Install it in editable mode from the
repository root so command-line scripts and tests import the local source:

```bash
pip install -e .
```

The source is separated into two levels:

- `kntrans/` contains the model and reusable data/training/inference components.
- The top-level `scripts/` folder contains executable workflows that compose those components.

The package code does not assume that corpora, tokenizers, checkpoints, or caches are committed.
Those are loaded from paths provided by scripts or their command-line options.
