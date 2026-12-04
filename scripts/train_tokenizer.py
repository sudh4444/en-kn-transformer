"""KN-4: train one SentencePiece model shared by English and Kannada.   -> scripts/train_tokenizer.py

  python scripts/train_tokenizer.py --config configs/small.yaml
  python scripts/train_tokenizer.py --vocab-size 8000 --out-dir tokenizer/v8k      # for comparisons

Design choices
  * Joint vocab (needed for tied embeddings), special ids pad=0 unk=1 bos=2 eos=3 (match kntrans.config).
  * Equal sentence counts per language (reservoir-sampled) so English doesn't dominate the vocab.
  * normalization_rule_name=identity: KN-3 already NFC-normalized; the default nmt_nfkc could rewrite text.
  * character_coverage=1.0: Kannada has many distinct conjuncts/marks; don't let rare ones become <unk>.
  * byte_fallback=True: anything unseen (emoji, other scripts) becomes bytes instead of <unk>.
  * split_digits=True: numbers are tokenized digit by digit (more robust translation of numbers).
"""
from __future__ import annotations

import argparse
import os
import random
import tempfile
from pathlib import Path

import sentencepiece as spm

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Config


def reservoir_sample(path: str, k: int, rng: random.Random) -> list[str]:
    sample, n = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            if len(sample) < k:
                sample.append(line)
            else:
                j = rng.randint(0, n - 1)
                if j < k:
                    sample[j] = line
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-en", default="data/processed/train.en")
    ap.add_argument("--train-kn", default="data/processed/train.kn")
    ap.add_argument("--config", default="configs/small.yaml", help="vocab_size is read from here")
    ap.add_argument("--vocab-size", type=int, default=0, help="override the config value")
    ap.add_argument("--out-dir", default="tokenizer")
    ap.add_argument("--model-prefix", default="spm")
    ap.add_argument("--model-type", default="unigram", choices=["unigram", "bpe"])
    ap.add_argument("--max-sentences", type=int, default=1_000_000, help="per language")
    ap.add_argument("--char-coverage", type=float, default=1.0)
    ap.add_argument("--no-byte-fallback", action="store_true")
    ap.add_argument("--soft-vocab", action="store_true", help="allow a smaller vocab on tiny corpora (tests)")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    vocab = a.vocab_size or Config.from_yaml(a.config).model.vocab_size
    rng = random.Random(a.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    en = reservoir_sample(a.train_en, a.max_sentences, rng)
    kn = reservoir_sample(a.train_kn, a.max_sentences, rng)
    print(f"sampled {len(en)} English + {len(kn)} Kannada sentences; vocab_size={vocab}, type={a.model_type}")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        for s in en + kn:
            tmp.write(s + "\n")
        tmp_path = tmp.name

    try:
        spm.SentencePieceTrainer.train(
            input=tmp_path,
            model_prefix=str(out / a.model_prefix),
            vocab_size=vocab,
            model_type=a.model_type,
            character_coverage=a.char_coverage,
            pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
            pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
            normalization_rule_name="identity",
            split_digits=True,
            byte_fallback=not a.no_byte_fallback,
            hard_vocab_limit=not a.soft_vocab,
            num_threads=os.cpu_count() or 4,
            input_sentence_size=0,          # use everything we sampled
            shuffle_input_sentence=True,
            seed_sentencepiece_size=1_000_000,
        )
    finally:
        os.unlink(tmp_path)
    print("wrote", out / f"{a.model_prefix}.model", "and", out / f"{a.model_prefix}.vocab")


if __name__ == "__main__":
    main()
