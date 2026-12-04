"""KN-5: tokenized cache + token-budget bucketed batching.   -> src/kntrans/data.py

Pipeline:  clean text --(build_cache, once)--> flat uint16 token arrays on disk
           --(TokenizedPairs, mmap)--> TokenBatchSampler --> collate --> tensors

Batch tensors (all int64, padded with PAD_ID):
  src      (B, Ts)  source ids + EOS
  tgt_in   (B, Tt)  BOS + target ids          (decoder input)
  tgt_out  (B, Tt)  target ids + EOS          (loss target; ignore PAD_ID)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from kntrans.config import BOS_ID, EOS_ID, PAD_ID


# ----------------------------------------------------------------------------- cache building
def _read_chunks(path, chunk):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(line.rstrip("\n"))
            if len(buf) == chunk:
                yield buf
                buf = []
    if buf:
        yield buf


def build_cache(tok, src_path, tgt_path, out_dir, max_len: int = 128, chunk: int = 100_000,
                max_token_ratio: float = 0.0) -> dict:
    """Tokenize two aligned text files once and store them as flat arrays + offsets.

    A pair is dropped if either side is empty, or has more than max_len tokens once EOS is added,
    or (optional, max_token_ratio > 0) if the token-count ratio between sides exceeds that value.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tok.vocab_size <= 65535 else np.int32
    src_parts, tgt_parts, src_len, tgt_len = [], [], [], []
    stats = {"raw": 0, "drop_empty": 0, "drop_too_long": 0, "drop_token_ratio": 0}

    for s_lines, t_lines in zip(_read_chunks(src_path, chunk), _read_chunks(tgt_path, chunk)):
        s_ids, t_ids = tok.encode_batch(s_lines), tok.encode_batch(t_lines)
        for s, t in zip(s_ids, t_ids):
            stats["raw"] += 1
            if not s or not t:
                stats["drop_empty"] += 1
            elif len(s) + 1 > max_len or len(t) + 1 > max_len:
                stats["drop_too_long"] += 1
            elif max_token_ratio > 0 and (len(s) / len(t) > max_token_ratio or len(t) / len(s) > max_token_ratio):
                stats["drop_token_ratio"] += 1
            else:
                src_parts.append(np.asarray(s, dtype=dtype)); tgt_parts.append(np.asarray(t, dtype=dtype))
                src_len.append(len(s)); tgt_len.append(len(t))

    n = len(src_len)
    offsets = lambda lens: np.concatenate([[0], np.cumsum(lens, dtype=np.int64)])
    np.save(out / "src_tokens.npy", np.concatenate(src_parts)); np.save(out / "src_offsets.npy", offsets(src_len))
    np.save(out / "tgt_tokens.npy", np.concatenate(tgt_parts)); np.save(out / "tgt_offsets.npy", offsets(tgt_len))

    ratio = np.asarray(src_len) / np.asarray(tgt_len)
    stats.update(kept=n, vocab_size=tok.vocab_size, max_len=max_len, dtype=np.dtype(dtype).name,
                 src_tokens_per_sent=float(np.mean(src_len)), tgt_tokens_per_sent=float(np.mean(tgt_len)),
                 src_over_tgt_ratio_pcts={p: float(np.percentile(ratio, p)) for p in (1, 5, 50, 95, 99)})
    (out / "meta.json").write_text(json.dumps(stats, indent=2))
    return stats


# ----------------------------------------------------------------------------- dataset
class TokenizedPairs(Dataset):
    """Memory-mapped view over the cache. Items are raw ids WITHOUT BOS/EOS (collate adds them)."""

    def __init__(self, cache_dir):
        d = Path(cache_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.src_tok = np.load(d / "src_tokens.npy", mmap_mode="r")
        self.tgt_tok = np.load(d / "tgt_tokens.npy", mmap_mode="r")
        self.src_off = np.load(d / "src_offsets.npy")
        self.tgt_off = np.load(d / "tgt_offsets.npy")
        # lengths INCLUDING the EOS (source) / EOS (target-out == BOS-in length): used for batching
        self.src_lens = np.diff(self.src_off) + 1
        self.tgt_lens = np.diff(self.tgt_off) + 1

    def __len__(self):
        return len(self.src_lens)

    def __getitem__(self, i):
        return (self.src_tok[self.src_off[i]: self.src_off[i + 1]],
                self.tgt_tok[self.tgt_off[i]: self.tgt_off[i + 1]])


# ----------------------------------------------------------------------------- batching
class TokenBatchSampler:
    """Yields lists of indices. Each batch satisfies  n_sentences * longest_sentence <= max_tokens,
    where 'longest' is max(src_len, tgt_len) over the batch (i.e. padded size).

    Each epoch: shuffle -> split into pools -> sort each pool by length (so batches hold similar
    lengths, little padding) -> cut batches under the budget -> shuffle batch order.
    """

    def __init__(self, src_lens, tgt_lens, max_tokens: int, shuffle: bool = True, seed: int = 0,
                 pool: int = 200_000):
        self.lens = np.maximum(np.asarray(src_lens), np.asarray(tgt_lens))
        self.max_tokens, self.shuffle, self.seed, self.pool = max_tokens, shuffle, seed, pool
        self.epoch = 0
        self._n_batches = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _make_batches(self):
        n = len(self.lens)
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = rng.permutation(n) if self.shuffle else np.arange(n)
        batches = []
        for start in range(0, n, self.pool):
            chunk = idx[start: start + self.pool]
            chunk = chunk[np.argsort(self.lens[chunk], kind="stable")]
            chunk_lens = self.lens[chunk].tolist()
            cur, cur_max = [], 0
            for i, l in zip(chunk.tolist(), chunk_lens):
                new_max = max(cur_max, l)
                if cur and new_max * (len(cur) + 1) > self.max_tokens:
                    batches.append(cur)
                    cur, new_max = [], l
                cur.append(i)
                cur_max = new_max
            if cur:
                batches.append(cur)
        if self.shuffle:
            batches = [batches[j] for j in rng.permutation(len(batches))]
        return batches

    def __iter__(self):
        return iter(self._make_batches())

    def __len__(self):
        if self._n_batches is None:                   # batches/epoch varies slightly with shuffling
            self._n_batches = len(self._make_batches())
        return self._n_batches


# ----------------------------------------------------------------------------- collate / loader
def collate(batch):
    b = len(batch)
    ts = max(len(s) for s, _ in batch) + 1
    tt = max(len(t) for _, t in batch) + 1
    src = np.full((b, ts), PAD_ID, dtype=np.int64)
    tgt_in = np.full((b, tt), PAD_ID, dtype=np.int64)
    tgt_out = np.full((b, tt), PAD_ID, dtype=np.int64)
    for i, (s, t) in enumerate(batch):
        ls, lt = len(s), len(t)
        src[i, :ls] = s; src[i, ls] = EOS_ID
        tgt_in[i, 0] = BOS_ID; tgt_in[i, 1: lt + 1] = t
        tgt_out[i, :lt] = t; tgt_out[i, lt] = EOS_ID
    return {"src": torch.from_numpy(src), "tgt_in": torch.from_numpy(tgt_in), "tgt_out": torch.from_numpy(tgt_out)}


def make_loader(dataset: TokenizedPairs, sampler: TokenBatchSampler, num_workers: int = 2) -> DataLoader:
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
