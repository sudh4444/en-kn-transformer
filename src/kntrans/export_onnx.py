"""ONNX export, dynamic int8 quantization, and ONNX Runtime inference for Android deployment.

Splits the Transformer into two graphs so autoregressive decoding on mobile uses a KV cache:
  1. encoder:      src_ids (B, Ts) -> cross_k, cross_v (L, B, H, Ts, dk), src_bias (B, 1, 1, Ts)
  2. decoder_step: token_id (B, 1), step (1,), self_k/v (L, B, H, T_past, dk), cross_k/v, src_bias
                   -> logits (B, V), new_self_k/v (L, B, H, T_past + 1, dk)
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Config
from kntrans.decode import (
    _FORBIDDEN,
    _BeamSearchState,
    _resolve_max_new_tokens,
    load_model_from_checkpoint,
)
from kntrans.model import Transformer


def _np_log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _np_topk(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k values and indices along the last axis of a 2D array, sorted descending."""
    if k >= x.shape[1]:
        order = np.argsort(-x, axis=1)
        return np.take_along_axis(x, order, axis=1), order
    part = np.argpartition(-x, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(x, part, axis=1)
    sub_order = np.argsort(-vals, axis=1)
    return np.take_along_axis(vals, sub_order, axis=1), np.take_along_axis(part, sub_order, axis=1)


class OnnxEncoder(nn.Module):
    """Runs the Transformer encoder once per sentence and precomputes decoder cross-attention K/V."""

    def __init__(self, model: Transformer):
        super().__init__()
        self.model = model

    def forward(self, src_ids: torch.Tensor):
        cross_k, cross_v, src_mask = self.model.encode_kv(src_ids)
        src_bias = torch.where(src_mask, 0.0, -1e9).to(cross_k.dtype)
        return cross_k, cross_v, src_bias


class OnnxDecoderStep(nn.Module):
    """Single-token autoregressive decoder step with explicit self-attention KV cache."""

    def __init__(self, model: Transformer):
        super().__init__()
        self.model = model

    def forward(
        self,
        token_id: torch.Tensor,
        step: torch.Tensor,
        self_k: torch.Tensor,
        self_v: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
        src_bias: torch.Tensor,
    ):
        return self.model.decode_step(token_id, step, self_k, self_v, cross_k, cross_v, src_bias)


def _quantize_model(src_onnx: Path, dst_onnx: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    with tempfile.TemporaryDirectory() as tmp:
        prep = Path(tmp) / "prep.onnx"
        quant_pre_process(str(src_onnx), str(prep), skip_symbolic_shape=True)
        quantize_dynamic(str(prep), str(dst_onnx), weight_type=QuantType.QInt8)


def _export_graphs(
    model: Transformer,
    cfg: Config,
    enc_path: Path,
    dec_path: Path,
    opset: int = 17,
) -> None:
    import onnx

    model = model.eval().cpu()
    enc = OnnxEncoder(model).eval()
    dec = OnnxDecoderStep(model).eval()

    n_layers = cfg.model.n_dec_layers
    n_heads = cfg.model.n_heads
    head_dim = cfg.model.d_model // n_heads

    dummy_src = torch.tensor([[4, 5, 6, EOS_ID]], dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            enc,
            (dummy_src,),
            str(enc_path),
            input_names=["src_ids"],
            output_names=["cross_k", "cross_v", "src_bias"],
            dynamic_axes={
                "src_ids": {0: "batch", 1: "src_len"},
                "cross_k": {1: "batch", 3: "src_len"},
                "cross_v": {1: "batch", 3: "src_len"},
                "src_bias": {0: "batch", 3: "src_len"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )

        dummy_tok = torch.tensor([[BOS_ID]], dtype=torch.long)
        dummy_step = torch.tensor([0], dtype=torch.long)
        dummy_past_k = torch.zeros(n_layers, 1, n_heads, 1, head_dim)
        dummy_past_v = torch.zeros(n_layers, 1, n_heads, 1, head_dim)
        ck, cv, sb = enc(dummy_src)
        torch.onnx.export(
            dec,
            (dummy_tok, dummy_step, dummy_past_k, dummy_past_v, ck, cv, sb),
            str(dec_path),
            input_names=["token_id", "step", "self_k", "self_v", "cross_k", "cross_v", "src_bias"],
            output_names=["logits", "new_self_k", "new_self_v"],
            dynamic_axes={
                "token_id": {0: "batch"},
                "self_k": {1: "batch", 3: "past_len"},
                "self_v": {1: "batch", 3: "past_len"},
                "cross_k": {1: "batch", 3: "src_len"},
                "cross_v": {1: "batch", 3: "src_len"},
                "src_bias": {0: "batch", 3: "src_len"},
                "logits": {0: "batch"},
                "new_self_k": {1: "batch", 3: "new_len"},
                "new_self_v": {1: "batch", 3: "new_len"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )

    onnx.checker.check_model(str(enc_path))
    onnx.checker.check_model(str(dec_path))


def export_onnx_bundle(
    ckpt_path: str | Path,
    out_dir: str | Path,
    tokenizer_path: str | Path | None = None,
    quantize: bool = True,
    keep_fp32: bool = True,
    opset: int = 17,
) -> dict:
    """Export a trained checkpoint to fp32 and/or int8 ONNX graphs + Android metadata bundle."""
    import onnx

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))

    enc_fp32 = out / "encoder.onnx"
    dec_fp32 = out / "decoder_step.onnx"
    _export_graphs(model, cfg, enc_fp32, dec_fp32, opset=opset)

    files: dict[str, dict] = {}
    if quantize:
        enc_int8 = out / "encoder.int8.onnx"
        dec_int8 = out / "decoder_step.int8.onnx"
        _quantize_model(enc_fp32, enc_int8)
        _quantize_model(dec_fp32, dec_int8)
        onnx.checker.check_model(str(enc_int8))
        onnx.checker.check_model(str(dec_int8))
        files["encoder_int8"] = {"file": enc_int8.name, "size_bytes": enc_int8.stat().st_size}
        files["decoder_int8"] = {"file": dec_int8.name, "size_bytes": dec_int8.stat().st_size}

    if keep_fp32:
        files["encoder_fp32"] = {"file": enc_fp32.name, "size_bytes": enc_fp32.stat().st_size}
        files["decoder_fp32"] = {"file": dec_fp32.name, "size_bytes": dec_fp32.stat().st_size}
    else:
        enc_fp32.unlink()
        dec_fp32.unlink()

    if tokenizer_path is not None:
        tok_src = Path(tokenizer_path)
        tok_dst = out / tok_src.name
        if tok_src.resolve() != tok_dst.resolve():
            shutil.copy2(tok_src, tok_dst)
        files["tokenizer"] = {"file": tok_dst.name, "size_bytes": tok_dst.stat().st_size}

    m = cfg.model
    manifest = {
        "opset_version": opset,
        "special_ids": {"pad_id": PAD_ID, "unk_id": UNK_ID, "bos_id": BOS_ID, "eos_id": EOS_ID},
        "model": {
            "vocab_size": m.vocab_size,
            "d_model": m.d_model,
            "n_heads": m.n_heads,
            "d_ff": m.d_ff,
            "n_enc_layers": m.n_enc_layers,
            "n_dec_layers": m.n_dec_layers,
            "head_dim": m.d_model // m.n_heads,
            "max_len": m.max_len,
            "tie_embeddings": m.tie_embeddings,
        },
        "io": {
            "encoder": {
                "inputs": {"src_ids": "int64[batch, src_len]"},
                "outputs": {
                    "cross_k": "float32[n_dec_layers, batch, n_heads, src_len, head_dim]",
                    "cross_v": "float32[n_dec_layers, batch, n_heads, src_len, head_dim]",
                    "src_bias": "float32[batch, 1, 1, src_len]",
                },
            },
            "decoder_step": {
                "inputs": {
                    "token_id": "int64[batch, 1]",
                    "step": "int64[1]",
                    "self_k": "float32[n_dec_layers, batch, n_heads, past_len, head_dim]",
                    "self_v": "float32[n_dec_layers, batch, n_heads, past_len, head_dim]",
                    "cross_k": "float32[n_dec_layers, batch, n_heads, src_len, head_dim]",
                    "cross_v": "float32[n_dec_layers, batch, n_heads, src_len, head_dim]",
                    "src_bias": "float32[batch, 1, 1, src_len]",
                },
                "outputs": {
                    "logits": "float32[batch, vocab_size]",
                    "new_self_k": "float32[n_dec_layers, batch, n_heads, past_len + 1, head_dim]",
                    "new_self_v": "float32[n_dec_layers, batch, n_heads, past_len + 1, head_dim]",
                },
            },
        },
        "files": files,
    }
    (out / "config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class OnnxTranslator:
    """CPU ONNX Runtime translator over an exported bundle (mirrors kntrans.decode)."""

    def __init__(self, bundle_dir: str | Path, precision: str = "int8", tokenizer=None):
        import onnxruntime as ort

        d = Path(bundle_dir)
        self.manifest = json.loads((d / "config.json").read_text(encoding="utf-8"))
        suffix = ".int8.onnx" if precision == "int8" else ".onnx"
        enc_path = d / f"encoder{suffix}"
        dec_path = d / f"decoder_step{suffix}"

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])

        m = self.manifest["model"]
        self.n_dec_layers = m["n_dec_layers"]
        self.n_heads = m["n_heads"]
        self.head_dim = m["head_dim"]
        self.max_len = m["max_len"]

        if tokenizer is not None:
            self.tok = tokenizer
        elif (d / "spm.model").exists():
            from kntrans.tokenizer import Tokenizer

            self.tok = Tokenizer(d / "spm.model")
        else:
            self.tok = None

    def _run_step(self, cur_tok, step_idx, self_k, self_v, cross_k, cross_v, src_bias):
        return self.dec_sess.run(
            None,
            {
                "token_id": cur_tok,
                "step": np.array([step_idx], dtype=np.int64),
                "self_k": self_k,
                "self_v": self_v,
                "cross_k": cross_k,
                "cross_v": cross_v,
                "src_bias": src_bias,
            },
        )

    def greedy_decode_ids(self, src_ids: np.ndarray, max_new_tokens: int | None = None) -> list[list[int]]:
        """src_ids (B, Ts) int64 padded with PAD_ID -> list of B output token id lists."""
        src_ids = np.asarray(src_ids, dtype=np.int64)
        bsz, ts = src_ids.shape
        max_new_tokens = _resolve_max_new_tokens(ts, self.max_len, max_new_tokens)
        if max_new_tokens == 0:
            return [[] for _ in range(bsz)]

        cross_k, cross_v, src_bias = self.enc_sess.run(None, {"src_ids": src_ids})
        self_k = np.zeros((self.n_dec_layers, bsz, self.n_heads, 0, self.head_dim), dtype=np.float32)
        self_v = np.zeros((self.n_dec_layers, bsz, self.n_heads, 0, self.head_dim), dtype=np.float32)

        cur_tok = np.full((bsz, 1), BOS_ID, dtype=np.int64)
        finished = np.zeros(bsz, dtype=bool)
        outputs: list[list[int]] = [[] for _ in range(bsz)]

        for t in range(max_new_tokens):
            logits, self_k, self_v = self._run_step(cur_tok, t, self_k, self_v, cross_k, cross_v, src_bias)
            logits[:, _FORBIDDEN] = -np.inf
            nxt = logits.argmax(axis=-1)
            nxt = np.where(finished, PAD_ID, nxt)
            for r in range(bsz):
                if not finished[r] and int(nxt[r]) != EOS_ID:
                    outputs[r].append(int(nxt[r]))
            finished |= nxt == EOS_ID
            if bool(finished.all()):
                break
            cur_tok = nxt[:, None].astype(np.int64)

        return outputs

    def beam_decode_ids(
        self,
        src_ids: np.ndarray,
        beam_size: int = 4,
        length_penalty: float = 0.6,
        no_repeat_ngram_size: int = 0,
        max_new_tokens: int | None = None,
    ) -> list[list[int]]:
        """Batched KV-cached beam search using the ONNX encoder/decoder graphs."""
        if beam_size < 1:
            raise ValueError("beam_size must be >= 1")
        if beam_size == 1 and no_repeat_ngram_size == 0 and length_penalty == 0.0:
            return self.greedy_decode_ids(src_ids, max_new_tokens=max_new_tokens)

        src_ids = np.asarray(src_ids, dtype=np.int64)
        bsz, ts = src_ids.shape
        max_new_tokens = _resolve_max_new_tokens(ts, self.max_len, max_new_tokens)
        if max_new_tokens == 0:
            return [[] for _ in range(bsz)]

        cross_k, cross_v, src_bias = self.enc_sess.run(None, {"src_ids": src_ids})
        self_k = np.zeros((self.n_dec_layers, bsz, self.n_heads, 0, self.head_dim), dtype=np.float32)
        self_v = np.zeros((self.n_dec_layers, bsz, self.n_heads, 0, self.head_dim), dtype=np.float32)
        cur_tok = np.full((bsz, 1), BOS_ID, dtype=np.int64)

        logits, self_k, self_v = self._run_step(cur_tok, 0, self_k, self_v, cross_k, cross_v, src_bias)
        logits[:, _FORBIDDEN] = -np.inf
        log_probs = _np_log_softmax(logits)
        vocab_size = log_probs.shape[-1]
        top_scores, top_ids = _np_topk(log_probs, min(2 * beam_size, vocab_size))

        state = _BeamSearchState(bsz, beam_size, max_new_tokens, length_penalty, no_repeat_ngram_size)
        next_tokens, all_done = state.init_step(top_scores, top_ids)
        if all_done or max_new_tokens == 1:
            return state.finalize()

        self_k = np.repeat(self_k, beam_size, axis=1)
        self_v = np.repeat(self_v, beam_size, axis=1)
        cross_k = np.repeat(cross_k, beam_size, axis=1)
        cross_v = np.repeat(cross_v, beam_size, axis=1)
        src_bias = np.repeat(src_bias, beam_size, axis=0)
        cur_tok = np.asarray(next_tokens, dtype=np.int64).reshape(bsz * beam_size, 1)

        for t in range(1, max_new_tokens):
            logits, self_k, self_v = self._run_step(cur_tok, t, self_k, self_v, cross_k, cross_v, src_bias)
            logits[:, _FORBIDDEN] = -np.inf
            log_probs = _np_log_softmax(logits).reshape(bsz, beam_size, vocab_size)
            if no_repeat_ngram_size > 0:
                for bi, row_bans in enumerate(state.banned_tokens_per_beam()):
                    for ki, banned in enumerate(row_bans):
                        if banned:
                            log_probs[bi, ki, list(banned)] = -np.inf

            scores_arr = np.asarray(state.active_scores, dtype=log_probs.dtype)[:, :, None]
            cand_scores = (log_probs + scores_arr).reshape(bsz, beam_size * vocab_size)
            top_scores, top_flat = _np_topk(cand_scores, min(2 * beam_size, beam_size * vocab_size))

            parents, next_tokens, all_done = state.step(top_scores, top_flat, vocab_size, t)
            if all_done:
                break
            parent_idx = np.asarray(parents, dtype=np.int64)
            self_k = self_k[:, parent_idx]
            self_v = self_v[:, parent_idx]
            cur_tok = np.asarray(next_tokens, dtype=np.int64).reshape(bsz * beam_size, 1)

        return state.finalize()

    def translate(
        self,
        sentences: list[str],
        max_batch_tokens: int = 3000,
        max_batch_sentences: int = 64,
        max_new_tokens: int | None = None,
        beam_size: int = 1,
        length_penalty: float = 0.6,
        no_repeat_ngram_size: int = 0,
    ) -> list[str]:
        if self.tok is None:
            raise ValueError("OnnxTranslator has no tokenizer; pass tokenizer= or include spm.model in bundle_dir")
        if not sentences:
            return []
        max_src = self.max_len - 1
        enc = [self.tok.encode(s)[:max_src] + [EOS_ID] for s in sentences]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]), reverse=True)

        results: dict[int, str] = {}
        i = 0
        while i < len(order):
            longest = len(enc[order[i]])
            budget = max_batch_tokens // max(beam_size, 1)
            n = max(1, min(max_batch_sentences, max(1, budget // longest)))
            idx = order[i : i + n]
            i += n
            src = np.full((len(idx), longest), PAD_ID, dtype=np.int64)
            for r, j in enumerate(idx):
                src[r, : len(enc[j])] = np.asarray(enc[j], dtype=np.int64)
            if beam_size > 1 or no_repeat_ngram_size > 0:
                hyps = self.beam_decode_ids(
                    src,
                    beam_size=beam_size,
                    length_penalty=length_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    max_new_tokens=max_new_tokens,
                )
            else:
                hyps = self.greedy_decode_ids(src, max_new_tokens=max_new_tokens)
            for j, h in zip(idx, hyps):
                results[j] = self.tok.decode(h)
        return [results[k] for k in range(len(sentences))]
