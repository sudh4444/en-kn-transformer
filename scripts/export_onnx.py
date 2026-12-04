"""Export a trained checkpoint to ONNX (fp32 + int8) for Android / ONNX Runtime Mobile.

  python scripts/export_onnx.py --ckpt checkpoints/first_train/best.pt --out-dir exports/first_train --verify --eval-flores
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from kntrans.decode import load_model_from_checkpoint, translate_sentences
from kntrans.evaluation import compute_metrics, load_flores
from kntrans.export_onnx import OnnxTranslator, export_onnx_bundle
from kntrans.tokenizer import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/first_train/best.pt")
    ap.add_argument("--tokenizer", default="tokenizer/spm.model")
    ap.add_argument("--out-dir", default="exports/first_train")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--drop-fp32", action="store_true", help="delete fp32 ONNX files after quantizing")
    ap.add_argument("--verify", action="store_true", help="verify PyTorch vs ONNX fp32 greedy parity")
    ap.add_argument("--eval-flores", action="store_true", help="benchmark ONNX fp32 and int8 on FLORES-200")
    ap.add_argument("--flores-dir", default="data/flores200")
    ap.add_argument("--split", default="dev", choices=["dev", "devtest"])
    ap.add_argument("--max-sentences", type=int, default=0, help="0 = all")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
    a = ap.parse_args()

    manifest = export_onnx_bundle(
        ckpt_path=a.ckpt,
        out_dir=a.out_dir,
        tokenizer_path=a.tokenizer,
        quantize=not a.no_quantize,
        keep_fp32=not a.drop_fp32,
        opset=a.opset,
    )
    print("Exported ONNX bundle:")
    for k, info in manifest["files"].items():
        print(f"  {k:14s}: {info['file']:24s} ({info['size_bytes'] / 1024**2:.2f} MB)")

    if a.verify and not a.drop_fp32:
        tok = Tokenizer(a.tokenizer)
        pt_model, _ = load_model_from_checkpoint(a.ckpt, torch.device("cpu"))
        sample = [
            "I am going to the market.",
            "On Monday, scientists announced a new diagnostic tool.",
            "The weather is nice today.",
        ]
        pt_out = translate_sentences(pt_model, tok, sample, torch.device("cpu"))
        onnx_fp32 = OnnxTranslator(a.out_dir, precision="fp32", tokenizer=tok)
        ox_out = onnx_fp32.translate(sample)
        assert pt_out == ox_out, f"Parity mismatch:\nPT:   {pt_out}\nONNX: {ox_out}"
        print("\nParity check (PyTorch vs ONNX fp32): PASS (exact match on sample sentences)")
        if not a.no_quantize:
            onnx_int8 = OnnxTranslator(a.out_dir, precision="int8", tokenizer=tok)
            q_out = onnx_int8.translate(sample)
            for s, p, q in zip(sample, pt_out, q_out):
                print(f"  EN  : {s}\n  FP32: {p}\n  INT8: {q}\n")

    if a.eval_flores:
        tok = Tokenizer(a.tokenizer)
        src, refs = load_flores(a.flores_dir, a.split)
        if a.max_sentences:
            src, refs = src[: a.max_sentences], refs[: a.max_sentences]

        modes = []
        if not a.drop_fp32:
            modes.append("fp32")
        if not a.no_quantize:
            modes.append("int8")

        report = {}
        for mode in modes:
            tr = OnnxTranslator(a.out_dir, precision=mode, tokenizer=tok)
            t0 = time.time()
            hyps = tr.translate(
                src,
                max_batch_tokens=1024,
                max_batch_sentences=1,
                beam_size=a.beam_size,
                length_penalty=a.length_penalty,
                no_repeat_ngram_size=a.no_repeat_ngram_size,
            )
            dt = time.time() - t0
            m = compute_metrics(hyps, refs)
            report[mode] = {
                "chrF++": round(m["chrF++"], 2),
                "BLEU": round(m["BLEU"], 2),
                "seconds": round(dt, 1),
                "sent_per_sec": round(len(src) / dt, 2),
            }
            print(f"\nFLORES-200 {a.split} [{mode}] (batch=1 CPU): {json.dumps(report[mode])}")


if __name__ == "__main__":
    main()
