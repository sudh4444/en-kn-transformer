import pytest
import torch
import torch.nn as nn

from kntrans.attention import MultiHeadAttention, causal_mask, padding_mask
from kntrans.config import PAD_ID

D, H = 32, 4
ATOL, RTOL = 1e-5, 1e-4


def make_pair():
    """Our MHA and torch's nn.MultiheadAttention with identical (random, incl. biases) weights."""
    torch.manual_seed(0)
    ours = MultiHeadAttention(D, H).eval()
    with torch.no_grad():
        for p in ours.parameters():
            p.normal_(0, 0.2)
    ref = nn.MultiheadAttention(D, H, dropout=0.0, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.q_proj.weight, ours.k_proj.weight, ours.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.q_proj.bias, ours.k_proj.bias, ours.v_proj.bias]))
        ref.out_proj.weight.copy_(ours.o_proj.weight)
        ref.out_proj.bias.copy_(ours.o_proj.bias)
    return ours, ref


def test_mask_helpers():
    cm = causal_mask(4)
    assert cm.shape == (1, 1, 4, 4)
    assert cm[0, 0].tolist() == [[True, False, False, False],
                                 [True, True, False, False],
                                 [True, True, True, False],
                                 [True, True, True, True]]
    ids = torch.tensor([[5, 6, PAD_ID], [7, PAD_ID, PAD_ID]])
    pm = padding_mask(ids)
    assert pm.shape == (2, 1, 1, 3)
    assert pm[:, 0, 0].tolist() == [[True, True, False], [True, False, False]]


def test_self_attention_matches_torch():
    ours, ref = make_pair()
    x = torch.randn(3, 7, D)
    with torch.no_grad():
        a = ours(x)
        b = ref(x, x, x, need_weights=False)[0]
    assert torch.allclose(a, b, atol=ATOL, rtol=RTOL)


def test_causal_self_attention_matches_torch():
    ours, ref = make_pair()
    x = torch.randn(3, 7, D)
    with torch.no_grad():
        a = ours(x, mask=causal_mask(7))
        b = ref(x, x, x, attn_mask=torch.triu(torch.ones(7, 7, dtype=torch.bool), 1), need_weights=False)[0]
    assert torch.allclose(a, b, atol=ATOL, rtol=RTOL)


def test_cross_attention_with_source_padding_matches_torch():
    ours, ref = make_pair()
    x = torch.randn(2, 5, D)                       # decoder side, Tq=5
    mem = torch.randn(2, 9, D)                     # encoder output, Tk=9
    src_ids = torch.randint(4, 100, (2, 9))
    src_ids[0, -3:] = PAD_ID
    src_ids[1, -1:] = PAD_ID
    keep = padding_mask(src_ids)
    with torch.no_grad():
        a = ours(x, memory=mem, mask=keep)
        b = ref(x, mem, mem, key_padding_mask=~keep[:, 0, 0], need_weights=False)[0]
    assert torch.allclose(a, b, atol=ATOL, rtol=RTOL)


def test_attention_weights_are_distributions_and_respect_masks():
    ours, _ = make_pair()
    x = torch.randn(2, 6, D)
    _, w = ours(x, mask=causal_mask(6), return_weights=True)
    assert w.shape == (2, H, 6, 6)
    assert torch.allclose(w.sum(-1), torch.ones(2, H, 6), atol=1e-5)
    assert torch.all(w.triu(1) == 0)               # nothing attends to the future


def test_causality_future_change_does_not_affect_past():
    ours, _ = make_pair()
    x = torch.randn(1, 8, D)
    y = x.clone()
    y[:, 5:] += torch.randn(1, 3, D)               # perturb positions 5..7
    with torch.no_grad():
        o1, o2 = ours(x, mask=causal_mask(8)), ours(y, mask=causal_mask(8))
    assert torch.allclose(o1[:, :5], o2[:, :5], atol=1e-6)
    assert not torch.allclose(o1[:, 5:], o2[:, 5:])


def test_fully_masked_row_is_finite():
    ours, _ = make_pair()
    x = torch.randn(1, 3, D)
    out = ours(x, mask=torch.zeros(1, 1, 3, 3, dtype=torch.bool))
    assert torch.isfinite(out).all()


def test_gradients_flow_to_all_params():
    ours, _ = make_pair()
    ours.train()
    ours(torch.randn(2, 5, D)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in ours.parameters())


def test_heads_must_divide_d_model():
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)
