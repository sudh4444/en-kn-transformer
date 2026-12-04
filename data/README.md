# Local data

Corpus and generated data files are kept out of Git. This directory is organized by pipeline
stage:

- `raw/`: user-provided aligned source/target text before cleaning.
- `processed/`: normalized, filtered train/validation text from `scripts/clean_data.py`.
- `cache/`: token IDs, offsets, and metadata generated from processed text.
- `flores200/`: local FLORES-200 English/Kannada evaluation files. Keep its dev and devtest sets
  out of the training corpus.
- `en-*/`: optional source corpus layouts, if using those directly as cleaning input.

Each parallel text pair must be line-aligned: line *n* in English corresponds to line *n* in
Kannada. The usual pipeline is `raw -> processed -> cache`; see the root README and
[`scripts/README.md`](../scripts/README.md) for commands. These directories can contain large
datasets, so the repository ignores their contents.

FLORES-200 is distributed under CC BY-SA 4.0. Follow its license and citation requirements when
using or redistributing it.
