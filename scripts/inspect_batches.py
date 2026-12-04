"""KN-5: sanity-check batching. Prints batch stats + one decoded example.   -> scripts/inspect_batches.py"""
import argparse

import numpy as np

from kntrans.data import TokenBatchSampler, TokenizedPairs, collate
from kntrans.tokenizer import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="data/cache/train")
ap.add_argument("--tokenizer", default="tokenizer/spm.model")
ap.add_argument("--max-tokens", type=int, default=3000)
a = ap.parse_args()

ds = TokenizedPairs(a.cache)
sampler = TokenBatchSampler(ds.src_lens, ds.tgt_lens, a.max_tokens, seed=0)
batches = list(sampler)
lens = np.maximum(ds.src_lens, ds.tgt_lens)
real = sum(int(lens[b].sum()) for b in batches)
padded = sum(len(b) * int(lens[b].max()) for b in batches)
sizes = [len(b) for b in batches]
print(f"sentences: {len(ds)}   batches/epoch: {len(batches)}")
print(f"sentences per batch: mean {np.mean(sizes):.1f}  min {min(sizes)}  max {max(sizes)}")
print(f"padding efficiency (real/padded tokens): {real / padded:.1%}   (want > 85%)")

b = collate([ds[i] for i in batches[0]])
print("batch shapes:", {k: tuple(v.shape) for k, v in b.items()})
tok = Tokenizer(a.tokenizer)
print("EN :", tok.decode(b["src"][0].tolist()))
print("KN :", tok.decode(b["tgt_out"][0].tolist()))
print("tgt_in head:", b["tgt_in"][0, :8].tolist(), "(starts with 2=<s>)")
print("tgt_out tail:", b["tgt_out"][0].tolist()[-6:], "(contains 3=</s> then 0=<pad>)")
