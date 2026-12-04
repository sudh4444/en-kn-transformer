"""KN-4: quality report for a trained tokenizer.   -> scripts/tokenizer_report.py

  python scripts/tokenizer_report.py --model tokenizer/spm.model

Look at: fertility (tokens per word, lower = shorter sequences), <unk> rate (should be ~0),
round-trip exactness, and how many sentences exceed max_len tokens (informs the KN-5 length filter).
"""
from __future__ import annotations

import argparse
import statistics

from kntrans.config import UNK_ID
from kntrans.tokenizer import Tokenizer


def load(path, n):
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    return lines[:n]


def report(name, tok, lines, max_len):
    ids = tok.encode_batch(lines)
    n_tok = [len(x) for x in ids]
    n_words = sum(len(l.split()) for l in lines)
    unk = sum(i == UNK_ID for x in ids for i in x)
    bad = [(l, tok.decode(x)) for l, x in zip(lines, ids) if tok.decode(x) != l]
    over = sum(n + 1 > max_len for n in n_tok)         # +1 for EOS
    srt = sorted(n_tok)
    print(f"\n== {name} ({len(lines)} sentences)")
    print(f"fertility (tokens/word): {sum(n_tok) / n_words:.2f}")
    print(f"tokens/sentence: mean {statistics.mean(n_tok):.1f}  median {srt[len(srt) // 2]}  "
          f"p95 {srt[int(0.95 * len(srt))]}  max {srt[-1]}")
    print(f"<unk> tokens: {unk}")
    print(f"round-trip exact: {100 * (1 - len(bad) / len(lines)):.2f}%")
    print(f"sentences over {max_len} tokens: {over} ({100 * over / len(lines):.2f}%)")
    for src, dec in bad[:3]:
        print("  MISMATCH:", repr(src), "->", repr(dec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tokenizer/spm.model")
    ap.add_argument("--en", default="data/processed/valid.en")
    ap.add_argument("--kn", default="data/processed/valid.kn")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--max-len", type=int, default=128)
    a = ap.parse_args()

    tok = Tokenizer(a.model)
    print(f"vocab size: {tok.vocab_size}")
    report("English", tok, load(a.en, a.n), a.max_len)
    report("Kannada", tok, load(a.kn, a.n), a.max_len)
    print("\nsample Kannada segmentation:")
    for line in load(a.kn, 3):
        print(" ", " ".join(tok.id_to_piece(i) for i in tok.encode(line)))


if __name__ == "__main__":
    main()
