"""KN-5: tokenize train/valid once and store as arrays.   -> scripts/build_cache.py

  python scripts/build_cache.py --split train
  python scripts/build_cache.py --split valid
"""
import argparse
import json

from kntrans.data import build_cache
from kntrans.tokenizer import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train", choices=["train", "valid"])
ap.add_argument("--tokenizer", default="tokenizer/spm.model")
ap.add_argument("--data-dir", default="data/processed")
ap.add_argument("--out-root", default="data/cache")
ap.add_argument("--max-len", type=int, default=128, help="max tokens per side INCLUDING eos/bos")
ap.add_argument("--max-token-ratio", type=float, default=0.0,
                help="0 = off. Look at src_over_tgt_ratio_pcts in the output before turning this on.")
a = ap.parse_args()

tok = Tokenizer(a.tokenizer)
stats = build_cache(tok, f"{a.data_dir}/{a.split}.en", f"{a.data_dir}/{a.split}.kn",
                    f"{a.out_root}/{a.split}", max_len=a.max_len, max_token_ratio=a.max_token_ratio)
print(json.dumps(stats, indent=2))
