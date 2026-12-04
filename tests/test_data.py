import tempfile

import numpy as np

from kntrans.config import BOS_ID, EOS_ID, PAD_ID
from kntrans.data import TokenBatchSampler, TokenizedPairs, build_cache, collate


class FakeTok:
    vocab_size = 1000

    def encode_batch(self, texts):
        return [[4 + (len(w) + i) % 900 for i, w in enumerate(t.split())] for t in texts]


def test_collate_layout():
    batch = [(np.array([10, 11, 12]), np.array([20, 21])), (np.array([13]), np.array([22, 23, 24, 25]))]
    b = {k: np.asarray(v) for k, v in collate(batch).items()}
    assert b["src"].shape == (2, 4) and b["tgt_in"].shape == (2, 5) and b["tgt_out"].shape == (2, 5)
    assert b["src"][0].tolist() == [10, 11, 12, EOS_ID]
    assert b["src"][1].tolist() == [13, EOS_ID, PAD_ID, PAD_ID]
    assert b["tgt_in"][0].tolist() == [BOS_ID, 20, 21, PAD_ID, PAD_ID]
    assert b["tgt_out"][0].tolist() == [20, 21, EOS_ID, PAD_ID, PAD_ID]
    assert b["tgt_in"][1].tolist() == [BOS_ID, 22, 23, 24, 25]
    assert b["tgt_out"][1].tolist() == [22, 23, 24, 25, EOS_ID]


def test_teacher_forcing_shift():
    batch = [(np.array([5, 6]), np.array([7, 8, 9]))]
    b = {k: np.asarray(v) for k, v in collate(batch).items()}
    # decoder input at position i+1 is the target at position i
    assert (b["tgt_in"][0, 1:] == b["tgt_out"][0, :-1]).all()


def _lens(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.integers(3, 100, n); t = np.clip(s + rng.integers(-10, 20, n), 2, 126)
    return s, t


def test_sampler_covers_every_index_once_and_respects_budget():
    s, t = _lens()
    sampler = TokenBatchSampler(s, t, max_tokens=2000, seed=1, pool=1000)
    batches = list(sampler)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(s)))
    lens = np.maximum(s, t)
    for b in batches:
        assert len(b) * lens[b].max() <= 2000


def test_sampler_epochs_differ_but_are_reproducible():
    s, t = _lens(2000)
    a = TokenBatchSampler(s, t, 1500, seed=3)
    first = list(a)
    a.set_epoch(1); second = list(a)
    assert first != second
    b = TokenBatchSampler(s, t, 1500, seed=3)
    assert list(b) == first


def test_sampler_padding_efficiency():
    s, t = _lens(20000)
    sampler = TokenBatchSampler(s, t, 3000, seed=0)
    lens = np.maximum(s, t)
    batches = list(sampler)
    real = sum(lens[b].sum() for b in batches)
    padded = sum(len(b) * lens[b].max() for b in batches)
    assert real / padded > 0.85


def test_build_cache_roundtrip_and_filters():
    en = ["a bb ccc", "one two", "x " * 200, "keep me"]
    kn = ["p q", "r s t u", "y z", ""]
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/en.txt", "w").write("\n".join(en) + "\n")
        open(f"{d}/kn.txt", "w").write("\n".join(kn) + "\n")
        stats = build_cache(FakeTok(), f"{d}/en.txt", f"{d}/kn.txt", f"{d}/cache", max_len=16)
        assert stats["raw"] == 4 and stats["kept"] == 2
        assert stats["drop_too_long"] == 1 and stats["drop_empty"] == 1
        ds = TokenizedPairs(f"{d}/cache")
        assert len(ds) == 2
        s0, t0 = ds[0]
        assert s0.tolist() == FakeTok().encode_batch([en[0]])[0]
        assert t0.tolist() == FakeTok().encode_batch([kn[0]])[0]
        assert ds.src_lens.tolist() == [4, 3] and ds.tgt_lens.tolist() == [3, 5]   # lengths include EOS
