"""KN-15: score a checkpoint on FLORES-200.   -> scripts/evaluate.py

  python scripts/evaluate.py --ckpt checkpoints/smoke/best.pt --split dev
  python scripts/evaluate.py --ckpt checkpoints/small/best.pt --split devtest --spbleu

Use `dev` while developing / choosing checkpoints and settings. Touch `devtest` only for the numbers
you will report, so you never tune against it.
"""
import argparse
import time
from pathlib import Path

import torch

from kntrans.decode import load_model_from_checkpoint, translate_sentences
from kntrans.evaluation import compute_metrics, load_flores
from kntrans.tokenizer import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tokenizer", default="tokenizer/spm.model")
ap.add_argument("--flores-dir", default="data/flores200")
ap.add_argument("--split", default="dev", choices=["dev", "devtest"])
ap.add_argument("--max-sentences", type=int, default=0, help="0 = all")
ap.add_argument("--max-batch-tokens", type=int, default=3000)
ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy; >1 = beam search")
ap.add_argument("--length-penalty", type=float, default=0.6)
ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
ap.add_argument("--spbleu", action="store_true")
ap.add_argument("--out-dir", default="outputs")
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg = load_model_from_checkpoint(a.ckpt, dev)
tok = Tokenizer(a.tokenizer)
src, refs = load_flores(a.flores_dir, a.split)
if a.max_sentences:
    src, refs = src[: a.max_sentences], refs[: a.max_sentences]

t0 = time.time()
hyps = translate_sentences(
    model,
    tok,
    src,
    dev,
    max_batch_tokens=a.max_batch_tokens,
    beam_size=a.beam_size,
    length_penalty=a.length_penalty,
    no_repeat_ngram_size=a.no_repeat_ngram_size,
)
dt = time.time() - t0

mode = "greedy" if a.beam_size == 1 and a.no_repeat_ngram_size == 0 else f"beam={a.beam_size}"
m = compute_metrics(hyps, refs, spbleu=a.spbleu)
print(f"\nFLORES-200 {a.split}: {len(src)} sentences, {dt:.1f}s ({len(src) / dt:.1f} sent/s, {mode})")
for k, v in m.items():
    print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

out = Path(a.out_dir); out.mkdir(exist_ok=True)
name = Path(a.ckpt).parent.name
(out / f"{name}.{a.split}.hyp.kn").write_text("\n".join(hyps) + "\n", encoding="utf-8")
print(f"\nhypotheses written to {out / (name + '.' + a.split + '.hyp.kn')}")
for i in range(0, min(5, len(src))):
    print(f"\nEN : {src[i]}\nREF: {refs[i]}\nHYP: {hyps[i]}")
