"""KN-3: clean a raw parallel corpus into data/processed/{train,valid}.{en,kn}.   -> scripts/clean_data.py

Direction: SOURCE = English, TARGET = Kannada. Use --swap if your file has Kannada first.

Examples
  # two aligned text files (Samanantar's original zip layout)
  python scripts/clean_data.py --fmt parallel --src data/raw/train.en --tgt data/raw/train.kn
  # Hugging Face parquet (columns src / tgt)
  python scripts/clean_data.py --fmt parquet --file data/raw/train-00000.parquet --src-key src --tgt-key tgt
  # keep FLORES out of training
  python scripts/clean_data.py ... --exclude flores/dev.eng_Latn flores/dev.kan_Knda flores/devtest.eng_Latn flores/devtest.kan_Knda
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from kntrans.cleaning import CleanConfig, normalize, pair_key, reject_reason


def iter_pairs(a):
    if a.fmt == "parallel":
        with open(a.src, encoding="utf-8") as fs, open(a.tgt, encoding="utf-8") as ft:
            yield from zip(fs, ft)
    elif a.fmt == "tsv":
        with open(a.file, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) > max(a.src_col, a.tgt_col):
                    yield p[a.src_col], p[a.tgt_col]
    elif a.fmt == "jsonl":
        with open(a.file, encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                yield ex[a.src_key], ex[a.tgt_key]
    elif a.fmt == "parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(a.file).iter_batches(columns=[a.src_key, a.tgt_key]):
            d = batch.to_pydict()
            yield from zip(d[a.src_key], d[a.tgt_key])
    elif a.fmt == "hf":
        from datasets import load_from_disk

        ds = load_from_disk(a.file)
        if hasattr(ds, "keys") and "train" in ds:
            ds = ds["train"]
        for ex in ds:
            yield ex[a.src_key], ex[a.tgt_key]
    else:
        raise SystemExit(f"unknown --fmt {a.fmt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=["parallel", "tsv", "jsonl", "parquet", "hf"])
    ap.add_argument("--src"); ap.add_argument("--tgt")            # parallel
    ap.add_argument("--file")                                      # tsv / jsonl / parquet / hf
    ap.add_argument("--src-col", type=int, default=0); ap.add_argument("--tgt-col", type=int, default=1)
    ap.add_argument("--src-key", default="src"); ap.add_argument("--tgt-key", default="tgt")
    ap.add_argument("--swap", action="store_true", help="input is (kn, en) instead of (en, kn)")
    ap.add_argument("--exclude", nargs="*", default=[], help="text files (one sentence/line) to keep OUT of train, e.g. FLORES")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--valid-permille", type=int, default=2)
    ap.add_argument("--valid-max", type=int, default=3000)
    ap.add_argument("--max-pairs", type=int, default=0, help="debug: stop after N raw pairs")
    a = ap.parse_args()

    cfg = CleanConfig()
    excluded = set()
    for p in a.exclude:
        with open(p, encoding="utf-8") as f:
            excluded.update(normalize(line).casefold() for line in f if line.strip())
    print(f"excluding {len(excluded)} sentences (eval sets)")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    seen, stats, n_valid = set(), Counter(), 0
    files = {k: open(out / k, "w", encoding="utf-8") for k in ("train.en", "train.kn", "valid.en", "valid.kn")}
    try:
        for i, (s, t) in enumerate(tqdm(iter_pairs(a), unit="pair")):
            if a.max_pairs and i >= a.max_pairs:
                break
            stats["raw"] += 1
            if a.swap:
                s, t = t, s
            s, t = normalize(s), normalize(t)
            reason = reject_reason(s, t, cfg)
            if reason is None and (s.casefold() in excluded or t.casefold() in excluded):
                reason = "in_eval_set"
            if reason is None:
                k = pair_key(s, t)
                if k in seen:
                    reason = "duplicate"
                else:
                    seen.add(k)
            if reason:
                stats["drop_" + reason] += 1
                continue
            is_valid = (k % 1000) < a.valid_permille and n_valid < a.valid_max
            split = "valid" if is_valid else "train"
            n_valid += is_valid
            files[f"{split}.en"].write(s + "\n"); files[f"{split}.kn"].write(t + "\n")
            stats["kept_" + split] += 1
    finally:
        for f in files.values():
            f.close()

    kept = stats["kept_train"] + stats["kept_valid"]
    stats["kept_total"] = kept
    (out / "clean_stats.json").write_text(json.dumps(dict(stats), indent=2))
    print(json.dumps(dict(stats), indent=2))
    print(f"kept {kept}/{stats['raw']} ({100 * kept / max(stats['raw'], 1):.1f}%)")


if __name__ == "__main__":
    main()
