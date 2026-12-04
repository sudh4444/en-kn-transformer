from pathlib import Path

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Config, ModelConfig
from kntrans.decode import beam_decode, greedy_decode, load_model_from_checkpoint
from kntrans.export_onnx import OnnxTranslator, export_onnx_bundle
from kntrans.model import Transformer
from kntrans.train_utils import save_checkpoint


def _write_tiny_ckpt(tmp_path: Path, max_len: int = 24) -> Path:
    torch.manual_seed(0)
    cfg = Config(
        model=ModelConfig(
            vocab_size=60,
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_enc_layers=2,
            n_dec_layers=2,
            dropout=0.0,
            max_len=max_len,
        )
    )
    model = Transformer(cfg.model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(ckpt, model, opt, sched, scaler, step=1, epoch=0, best_val=1.0, cfg=cfg)
    return ckpt


def test_onnx_fp32_matches_pytorch_greedy_exactly(tmp_path):
    ckpt = _write_tiny_ckpt(tmp_path)
    bundle = tmp_path / "bundle"
    manifest = export_onnx_bundle(ckpt, bundle, quantize=True, keep_fp32=True)

    assert (bundle / "config.json").exists()
    assert "encoder_fp32" in manifest["files"]
    assert "decoder_int8" in manifest["files"]

    pt_model, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    tr_fp32 = OnnxTranslator(bundle, precision="fp32")

    seqs = [
        [5, 6, 7, EOS_ID],
        [9, 10, 11, 12, 13, 14, 15, EOS_ID],
        [20, EOS_ID],
    ]
    w = max(len(s) for s in seqs)
    src = torch.full((len(seqs), w), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        src[i, : len(s)] = torch.tensor(s)

    pt_out = greedy_decode(pt_model, src, max_new_tokens=12)
    ox_out = tr_fp32.greedy_decode_ids(src.numpy(), max_new_tokens=12)
    assert ox_out == pt_out

    # Single-sentence (batch=1) parity with a different sequence length
    for s in seqs:
        s_arr = np.array([s], dtype=np.int64)
        assert tr_fp32.greedy_decode_ids(s_arr, max_new_tokens=12) == greedy_decode(
            pt_model, torch.from_numpy(s_arr), max_new_tokens=12
        )

    # Beam search parity (PyTorch vs ONNX fp32)
    pt_beam = beam_decode(pt_model, src, beam_size=4, length_penalty=0.6, no_repeat_ngram_size=2, max_new_tokens=12)
    ox_beam = tr_fp32.beam_decode_ids(
        src.numpy(), beam_size=4, length_penalty=0.6, no_repeat_ngram_size=2, max_new_tokens=12
    )
    assert ox_beam == pt_beam


def test_onnx_int8_respects_forbidden_tokens_and_length_limit(tmp_path):
    ckpt = _write_tiny_ckpt(tmp_path, max_len=12)
    bundle = tmp_path / "bundle_int8"
    export_onnx_bundle(ckpt, bundle, quantize=True, keep_fp32=False)

    assert not (bundle / "encoder.onnx").exists()
    assert (bundle / "encoder.int8.onnx").exists()
    assert (bundle / "decoder_step.int8.onnx").exists()

    tr_int8 = OnnxTranslator(bundle, precision="int8")
    src = np.array([[5, 6, 7, EOS_ID], [11, 12, EOS_ID, PAD_ID]], dtype=np.int64)
    out = tr_int8.greedy_decode_ids(src, max_new_tokens=100)
    assert len(out) == 2
    for ids in out:
        assert len(ids) <= 11
        assert not ({PAD_ID, UNK_ID, BOS_ID, EOS_ID} & set(ids))
