"""KN-14 / KN-18: KV-cached greedy and beam-search decoding + translate helper.   -> src/kntrans/decode.py"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Config, ModelConfig, TrainConfig
from kntrans.model import Transformer

_FORBIDDEN = [PAD_ID, UNK_ID, BOS_ID]      # never generated


def _resolve_max_new_tokens(src_len: int, max_len: int, max_new_tokens: int | None) -> int:
    limit = max_len - 1                    # positional table covers BOS + (max_len-1) tokens
    if max_new_tokens is None:
        max_new_tokens = int(src_len * 1.5) + 10
    return max(0, min(max_new_tokens, limit))


def _len_norm(length: int, alpha: float) -> float:
    return 1.0 if alpha == 0.0 else ((5.0 + length) / 6.0) ** alpha


def _banned_ngram_tokens(seq: list[int], n: int) -> set[int]:
    """Tokens that would repeat an n-gram already present in `seq`."""
    if n <= 0 or len(seq) < n - 1:
        return set()
    if n == 1:
        return set(seq)
    prefix = tuple(seq[-(n - 1):])
    return {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i : i + n - 1]) == prefix}


class _BeamSearchState:
    """Shared batch beam-search tracker used by both PyTorch and ONNX decoders."""

    def __init__(self, batch_size: int, beam_size: int, max_new_tokens: int,
                 length_penalty: float = 0.6, no_repeat_ngram_size: int = 0):
        self.bsz = batch_size
        self.k = beam_size
        self.max_steps = max_new_tokens
        self.alpha = length_penalty
        self.ngram = no_repeat_ngram_size
        self.completed: list[list[tuple[float, list[int]]]] = [[] for _ in range(batch_size)]
        self.active_seqs: list[list[list[int]]] = [[] for _ in range(batch_size)]
        self.active_scores: list[list[float]] = [[] for _ in range(batch_size)]
        self.done = [False] * batch_size

    def _maybe_finish(self, b: int, step_len: int) -> None:
        if len(self.completed[b]) < self.k:
            return
        max_div = _len_norm(self.max_steps, self.alpha) if self.alpha >= 0.0 else _len_norm(step_len, self.alpha)
        best_done = max(sc for sc, _ in self.completed[b])
        if best_done >= self.active_scores[b][0] / max_div:
            self.done[b] = True

    def init_step(self, top_scores, top_ids) -> tuple[list[int], bool]:
        """Initialize K active beams per sentence from step-0 topk scores/ids (B, M0)."""
        next_tokens: list[int] = []
        for b in range(self.bsz):
            for sc, tok in zip(top_scores[b], top_ids[b]):
                sc_f, tok_i = float(sc), int(tok)
                if sc_f <= -1e8:
                    continue
                if tok_i == EOS_ID:
                    self.completed[b].append((sc_f / _len_norm(1, self.alpha), []))
                elif len(self.active_seqs[b]) < self.k:
                    self.active_seqs[b].append([tok_i])
                    self.active_scores[b].append(sc_f)
            while len(self.active_seqs[b]) < self.k:
                self.active_seqs[b].append([PAD_ID])
                self.active_scores[b].append(-1e9)
            self._maybe_finish(b, 1)
            next_tokens.extend(seq[-1] for seq in self.active_seqs[b])
        return next_tokens, all(self.done)

    def banned_tokens_per_beam(self) -> list[list[set[int]]]:
        return [
            [_banned_ngram_tokens(seq, self.ngram) if not self.done[b] else set() for seq in self.active_seqs[b]]
            for b in range(self.bsz)
        ]

    def step(self, top_scores, top_flat_ids, vocab_size: int, step_idx: int) -> tuple[list[int], list[int], bool]:
        """Advance beams from topk (B, M) over flattened (K * V) scores; returns (parents, tokens, all_done)."""
        parents: list[int] = []
        next_tokens: list[int] = []
        for b in range(self.bsz):
            if self.done[b]:
                parents.extend(b * self.k + j for j in range(self.k))
                next_tokens.extend(seq[-1] for seq in self.active_seqs[b])
                continue

            next_seqs: list[list[int]] = []
            next_scores: list[float] = []
            next_parents: list[int] = []
            for sc, flat_idx in zip(top_scores[b], top_flat_ids[b]):
                sc_f, flat_i = float(sc), int(flat_idx)
                if sc_f <= -1e8:
                    continue
                parent_k, tok_i = divmod(flat_i, vocab_size)
                base_seq = self.active_seqs[b][parent_k]
                if tok_i == EOS_ID:
                    self.completed[b].append((sc_f / _len_norm(len(base_seq) + 1, self.alpha), base_seq))
                elif len(next_seqs) < self.k:
                    next_seqs.append(base_seq + [tok_i])
                    next_scores.append(sc_f)
                    next_parents.append(b * self.k + parent_k)

            if not next_seqs:
                self.done[b] = True
                parents.extend(b * self.k + j for j in range(self.k))
                next_tokens.extend(seq[-1] for seq in self.active_seqs[b])
                continue

            while len(next_seqs) < self.k:
                next_seqs.append([PAD_ID])
                next_scores.append(-1e9)
                next_parents.append(b * self.k)

            self.active_seqs[b] = next_seqs
            self.active_scores[b] = next_scores
            self._maybe_finish(b, step_idx + 1)
            parents.extend(next_parents)
            next_tokens.extend(seq[-1] for seq in next_seqs)

        return parents, next_tokens, all(self.done)

    def finalize(self) -> list[list[int]]:
        return [
            max(self.completed[b], key=lambda item: item[0])[1] if self.completed[b] else self.active_seqs[b][0]
            for b in range(self.bsz)
        ]


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, max_new_tokens: int | None = None) -> list[list[int]]:
    """src (B, Ts) padded ids incl. EOS -> list of B id lists (no BOS, no EOS, no padding)."""
    model.eval()
    b = src.size(0)
    max_new_tokens = _resolve_max_new_tokens(src.size(1), model.cfg.max_len, max_new_tokens)
    if max_new_tokens == 0:
        return [[] for _ in range(b)]

    cross_k, cross_v, src_mask = model.encode_kv(src)
    self_k, self_v = model.empty_self_kv(b, device=src.device, dtype=cross_k.dtype)
    cur_tok = torch.full((b, 1), BOS_ID, dtype=torch.long, device=src.device)
    finished = torch.zeros(b, dtype=torch.bool, device=src.device)
    out: list[list[int]] = [[] for _ in range(b)]

    for t in range(max_new_tokens):
        logits, self_k, self_v = model.decode_step(cur_tok, t, self_k, self_v, cross_k, cross_v, src_mask)
        logits[:, _FORBIDDEN] = float("-inf")
        nxt = logits.argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
        for r, tok_id in enumerate(nxt.tolist()):
            if not bool(finished[r]) and tok_id != EOS_ID:
                out[r].append(tok_id)
        finished |= nxt == EOS_ID
        if bool(finished.all()):
            break
        cur_tok = nxt[:, None]

    return out


@torch.no_grad()
def beam_decode(
    model: Transformer,
    src: torch.Tensor,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    no_repeat_ngram_size: int = 0,
    max_new_tokens: int | None = None,
) -> list[list[int]]:
    """Batched KV-cached beam search. beam_size=1, length_penalty=0.0, no_repeat=0 matches greedy_decode."""
    if beam_size < 1:
        raise ValueError("beam_size must be >= 1")
    if beam_size == 1 and no_repeat_ngram_size == 0 and length_penalty == 0.0:
        return greedy_decode(model, src, max_new_tokens=max_new_tokens)

    model.eval()
    b = src.size(0)
    max_new_tokens = _resolve_max_new_tokens(src.size(1), model.cfg.max_len, max_new_tokens)
    if max_new_tokens == 0:
        return [[] for _ in range(b)]

    cross_k, cross_v, src_mask = model.encode_kv(src)
    self_k, self_v = model.empty_self_kv(b, device=src.device, dtype=cross_k.dtype)
    cur_tok = torch.full((b, 1), BOS_ID, dtype=torch.long, device=src.device)

    logits, self_k, self_v = model.decode_step(cur_tok, 0, self_k, self_v, cross_k, cross_v, src_mask)
    logits[:, _FORBIDDEN] = float("-inf")
    log_probs = F.log_softmax(logits, dim=-1)
    vocab_size = log_probs.size(-1)
    top_k = min(2 * beam_size, vocab_size)
    top_scores, top_ids = torch.topk(log_probs, k=top_k, dim=-1)

    state = _BeamSearchState(b, beam_size, max_new_tokens, length_penalty, no_repeat_ngram_size)
    next_tokens, all_done = state.init_step(top_scores.tolist(), top_ids.tolist())
    if all_done or max_new_tokens == 1:
        return state.finalize()

    self_k = self_k.repeat_interleave(beam_size, dim=1)
    self_v = self_v.repeat_interleave(beam_size, dim=1)
    cross_k = cross_k.repeat_interleave(beam_size, dim=1)
    cross_v = cross_v.repeat_interleave(beam_size, dim=1)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)
    cur_tok = torch.tensor(next_tokens, dtype=torch.long, device=src.device).view(b * beam_size, 1)

    for t in range(1, max_new_tokens):
        logits, self_k, self_v = model.decode_step(cur_tok, t, self_k, self_v, cross_k, cross_v, src_mask)
        logits[:, _FORBIDDEN] = float("-inf")
        log_probs = F.log_softmax(logits, dim=-1).view(b, beam_size, vocab_size)
        if no_repeat_ngram_size > 0:
            for bi, row_bans in enumerate(state.banned_tokens_per_beam()):
                for ki, banned in enumerate(row_bans):
                    if banned:
                        log_probs[bi, ki, list(banned)] = float("-inf")

        scores_t = torch.tensor(state.active_scores, dtype=log_probs.dtype, device=src.device).unsqueeze(-1)
        cand_scores = (log_probs + scores_t).view(b, beam_size * vocab_size)
        top_scores, top_flat = torch.topk(cand_scores, k=min(2 * beam_size, beam_size * vocab_size), dim=-1)

        parents, next_tokens, all_done = state.step(top_scores.tolist(), top_flat.tolist(), vocab_size, t)
        if all_done:
            break
        parent_idx = torch.tensor(parents, dtype=torch.long, device=src.device)
        self_k = self_k.index_select(1, parent_idx)
        self_v = self_v.index_select(1, parent_idx)
        cur_tok = torch.tensor(next_tokens, dtype=torch.long, device=src.device).view(b * beam_size, 1)

    return state.finalize()


@torch.no_grad()
def translate_sentences(
    model: Transformer,
    tok,
    sentences: list[str],
    device,
    max_batch_tokens: int = 3000,
    max_batch_sentences: int = 64,
    max_new_tokens: int | None = None,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    no_repeat_ngram_size: int = 0,
) -> list[str]:
    """Tokenize, length-sort, batch by token budget, decode (greedy or beam), restore input order."""
    if not sentences:
        return []
    max_src = model.cfg.max_len - 1
    enc = [tok.encode(s)[:max_src] + [EOS_ID] for s in sentences]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]), reverse=True)

    results: dict[int, str] = {}
    i = 0
    while i < len(order):
        longest = len(enc[order[i]])                         # sorted desc: first item is the longest
        budget = max_batch_tokens // max(beam_size, 1)
        n = max(1, min(max_batch_sentences, max(1, budget // longest)))
        idx = order[i: i + n]
        i += n
        src = torch.full((len(idx), longest), PAD_ID, dtype=torch.long)
        for r, j in enumerate(idx):
            src[r, : len(enc[j])] = torch.tensor(enc[j])
        if beam_size > 1 or no_repeat_ngram_size > 0:
            hyps = beam_decode(
                model,
                src.to(device),
                beam_size=beam_size,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_new_tokens=max_new_tokens,
            )
        else:
            hyps = greedy_decode(model, src.to(device), max_new_tokens)
        for j, h in zip(idx, hyps):
            results[j] = tok.decode(h)
    return [results[k] for k in range(len(sentences))]


def load_model_from_checkpoint(path, device) -> tuple[Transformer, Config]:
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(model=ModelConfig(**ck["cfg"]["model"]), train=TrainConfig(**ck["cfg"]["train"]))
    model = Transformer(cfg.model).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg
