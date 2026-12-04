"""KN-14: translate with a trained checkpoint.   -> scripts/translate.py

  python scripts/translate.py --ckpt checkpoints/smoke/best.pt --text "I am going to the market."
  python scripts/translate.py --ckpt checkpoints/small/best.pt --input in.en --output out.kn
"""
import argparse

import torch

from kntrans.decode import load_model_from_checkpoint, translate_sentences
from kntrans.tokenizer import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tokenizer", default="tokenizer/spm.model")
ap.add_argument("--text", help="a single English sentence")
ap.add_argument("--input", help="file with one English sentence per line")
ap.add_argument("--output", help="where to write Kannada lines (default: print)")
ap.add_argument("--max-batch-tokens", type=int, default=3000)
ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy; >1 = beam search")
ap.add_argument("--length-penalty", type=float, default=0.6)
ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
a = ap.parse_args()
if not a.text and not a.input:
    ap.error("give --text or --input")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg = load_model_from_checkpoint(a.ckpt, dev)
tok = Tokenizer(a.tokenizer)

if a.text:
    src = [a.text]
else:
    with open(a.input, encoding="utf-8") as f:
        src = [l.rstrip("\n") for l in f]

out = translate_sentences(
    model,
    tok,
    src,
    dev,
    max_batch_tokens=a.max_batch_tokens,
    beam_size=a.beam_size,
    length_penalty=a.length_penalty,
    no_repeat_ngram_size=a.no_repeat_ngram_size,
)
if a.output:
    with open(a.output, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {len(out)} translations to {a.output}")
else:
    for s, t in zip(src, out):
        print("EN:", s); print("KN:", t); print()
