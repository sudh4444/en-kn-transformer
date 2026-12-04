import torch
import torch.nn.functional as F

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ModelConfig
from kntrans.decode import _FORBIDDEN, beam_decode, greedy_decode, translate_sentences
from kntrans.model import Transformer


def make_model(seed=0, max_len=24):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=60, d_model=32, n_heads=4, d_ff=64, n_enc_layers=2, n_dec_layers=2,
                      dropout=0.0, max_len=max_len)
    return Transformer(cfg).eval()


def reference_greedy(model, src_ids, max_new):
    """Slow, obviously-correct version: full forward over the whole prefix, argmax of the last position."""
    src = torch.tensor([src_ids])
    ys = [BOS_ID]
    for _ in range(max_new):
        logits = model(src, torch.tensor([ys]))[0, -1].clone()
        logits[[PAD_ID, UNK_ID, BOS_ID]] = float("-inf")
        t = int(logits.argmax())
        if t == EOS_ID:
            break
        ys.append(t)
    return ys[1:]


def pad_batch(seqs):
    w = max(len(s) for s in seqs)
    out = torch.full((len(seqs), w), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


def test_batched_matches_reference_for_each_sentence():
    m = make_model()
    seqs = [[5, 6, 7, EOS_ID], [9, 10, 11, 12, 13, 14, 15, EOS_ID], [20, EOS_ID]]
    got = greedy_decode(m, pad_batch(seqs), max_new_tokens=10)
    for s, g in zip(seqs, got):
        assert g == reference_greedy(m, s, 10)


def test_never_emits_forbidden_tokens_and_respects_length_limit():
    m = make_model(max_len=12)
    out = greedy_decode(m, pad_batch([[5, 6, 7, EOS_ID]] * 3), max_new_tokens=100)
    for ids in out:
        assert len(ids) <= 11
        assert not ({PAD_ID, UNK_ID, BOS_ID, EOS_ID} & set(ids))


class FakeTok:
    def encode(self, text):
        return [4 + (int(w) % 50) for w in text.split()]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_translate_sentences_keeps_input_order():
    m = make_model()
    sents = ["1 2 3", "4", "5 6 7 8 9 10 11", "12 13", "14 15 16 17"]
    batched = translate_sentences(m, FakeTok(), sents, "cpu", max_batch_tokens=20, max_new_tokens=8)
    single = [translate_sentences(m, FakeTok(), [s], "cpu", max_new_tokens=8)[0] for s in sents]
    assert batched == single

    batched_beam = translate_sentences(m, FakeTok(), sents, "cpu", max_batch_tokens=40, max_new_tokens=8, beam_size=3)
    single_beam = [translate_sentences(m, FakeTok(), [s], "cpu", max_new_tokens=8, beam_size=3)[0] for s in sents]
    assert batched_beam == single_beam


def _seq_logprob(model, src_ids, out_ids, max_new):
    """Exact sequence log-probability (incl. EOS if shorter than max_new) via full forward pass."""
    src = torch.tensor([src_ids])
    ys = torch.tensor([[BOS_ID] + out_ids])
    logits = model(src, ys)[0]
    logits[:, _FORBIDDEN] = float("-inf")
    lp = F.log_softmax(logits, dim=-1)
    total = sum(float(lp[i, tok]) for i, tok in enumerate(out_ids))
    if len(out_ids) < max_new:
        total += float(lp[len(out_ids), EOS_ID])
    return total


def test_beam_one_matches_greedy_and_beam_beats_greedy_score():
    m = make_model(seed=7)
    seqs = [[5, 6, 7, EOS_ID], [9, 10, 11, 12, 13, EOS_ID], [20, EOS_ID]]
    src = pad_batch(seqs)
    greedy = greedy_decode(m, src, max_new_tokens=10)
    beam1 = beam_decode(m, src, beam_size=1, length_penalty=1e-9, max_new_tokens=10)
    assert beam1 == greedy

    beam4 = beam_decode(m, src, beam_size=4, length_penalty=0.0, max_new_tokens=10)
    for s, g, b4 in zip(seqs, greedy, beam4):
        assert not ({PAD_ID, UNK_ID, BOS_ID, EOS_ID} & set(b4))
        assert _seq_logprob(m, s, b4, 10) >= _seq_logprob(m, s, g, 10) - 1e-5


def test_no_repeat_ngram_blocks_repeats():
    m = make_model(seed=3, max_len=24)
    src = pad_batch([[5, 6, 7, EOS_ID]])
    out = beam_decode(m, src, beam_size=3, no_repeat_ngram_size=2, max_new_tokens=16)[0]
    bigrams = list(zip(out, out[1:]))
    assert len(bigrams) == len(set(bigrams))
