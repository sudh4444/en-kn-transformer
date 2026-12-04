from pathlib import Path

import torch
import torch.nn.functional as F

from kntrans.config import PAD_ID, Config, ModelConfig, estimate_params
from kntrans.model import Transformer

CONFIGS = Path(__file__).parent.parent / "configs"


def cfg(**kw):
    base = dict(vocab_size=100, d_model=32, n_heads=4, d_ff=64, n_enc_layers=2, n_dec_layers=2,
                dropout=0.0, max_len=32)
    base.update(kw)
    return ModelConfig(**base)


def test_param_count_matches_closed_form_for_all_configs():
    for p in sorted(CONFIGS.glob("*.yaml")):
        m = Config.from_yaml(p).model
        assert Transformer(m).num_parameters() == estimate_params(m), p.name


def test_untied_param_count_matches_closed_form():
    c = cfg(tie_embeddings=False)
    assert Transformer(c).num_parameters() == estimate_params(c)


def test_forward_shape_and_finite():
    m = Transformer(cfg()).eval()
    out = m(torch.randint(4, 100, (3, 7)), torch.randint(4, 100, (3, 5)))
    assert out.shape == (3, 5, 100) and torch.isfinite(out).all()


def test_weight_tying_shares_one_matrix():
    m = Transformer(cfg())
    assert m.encoder.embed.token_emb is m.decoder.embed.token_emb
    assert m.out_weight is m.decoder.embed.token_emb.weight


def test_decoder_is_causal():
    m = Transformer(cfg()).eval()
    src = torch.randint(4, 100, (1, 6))
    a = torch.randint(4, 100, (1, 8))
    b = a.clone(); b[:, 4:] = torch.randint(4, 100, (1, 4))
    with torch.no_grad():
        la, lb = m(src, a), m(src, b)
    assert torch.allclose(la[:, :4], lb[:, :4], atol=1e-5)


def test_source_padding_is_ignored():
    m = Transformer(cfg()).eval()
    src = torch.randint(4, 100, (1, 6)); tgt = torch.randint(4, 100, (1, 5))
    padded = torch.cat([src, torch.full((1, 4), PAD_ID)], dim=1)
    with torch.no_grad():
        assert torch.allclose(m(src, tgt), m(padded, tgt), atol=1e-5)


def test_target_padding_does_not_change_real_positions():
    m = Transformer(cfg()).eval()
    src = torch.randint(4, 100, (1, 6)); tgt = torch.randint(4, 100, (1, 5))
    padded = torch.cat([tgt, torch.full((1, 3), PAD_ID)], dim=1)
    with torch.no_grad():
        assert torch.allclose(m(src, tgt), m(src, padded)[:, :5], atol=1e-5)


def test_batched_equals_single():
    m = Transformer(cfg()).eval()
    s1, t1 = torch.randint(4, 100, (1, 4)), torch.randint(4, 100, (1, 3))
    s2, t2 = torch.randint(4, 100, (1, 7)), torch.randint(4, 100, (1, 6))
    src = torch.full((2, 7), PAD_ID); src[0, :4] = s1[0]; src[1] = s2[0]
    tgt = torch.full((2, 6), PAD_ID); tgt[0, :3] = t1[0]; tgt[1] = t2[0]
    with torch.no_grad():
        out = m(src, tgt)
        assert torch.allclose(out[0, :3], m(s1, t1)[0], atol=1e-5)
        assert torch.allclose(out[1], m(s2, t2)[0], atol=1e-5)


def test_gradients_reach_all_params():
    m = Transformer(cfg()).train()
    src, tgt = torch.randint(4, 100, (2, 6)), torch.randint(4, 100, (2, 5))
    loss = F.cross_entropy(m(src, tgt).reshape(-1, 100), tgt.reshape(-1), ignore_index=PAD_ID)
    loss.backward()
    # (k_proj bias gets ~0 gradient by design: softmax ignores a constant shift of the keys)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.out_weight.grad.abs().sum() > 0
