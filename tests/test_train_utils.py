import pytest
import torch
import torch.nn.functional as F

from kntrans.config import PAD_ID, Config
from kntrans.train_utils import apply_overrides, lr_scale, smoothed_loss_sum


def test_lr_schedule_shape():
    w = 100
    vals = [lr_scale(s, w) for s in range(1000)]
    assert all(vals[i] < vals[i + 1] for i in range(w - 1))          # linear warmup
    assert vals[w - 1] == pytest.approx(1.0)                          # peak exactly at warmup
    assert all(vals[i] > vals[i + 1] for i in range(w - 1, 999))      # inverse-sqrt decay
    assert lr_scale(4 * w - 1, w) == pytest.approx(0.5)               # 1/sqrt(4)
    assert 0 < lr_scale(0, w) <= 1 / w + 1e-9


def test_smoothed_loss_matches_manual_formula():
    torch.manual_seed(0)
    V, eps = 11, 0.1
    logits = torch.randn(6, V)
    tgt = torch.tensor([3, 4, PAD_ID, 5, PAD_ID, 7])
    logp = F.log_softmax(logits, -1)
    nll = -logp.gather(1, tgt[:, None])[:, 0]
    smooth = -logp.mean(-1)
    mask = tgt != PAD_ID
    want = ((1 - eps) * nll + eps * smooth)[mask].sum()
    assert torch.allclose(smoothed_loss_sum(logits, tgt, eps), want, atol=1e-5)


def test_eps_zero_is_plain_nll_and_pad_is_ignored():
    logits = torch.randn(4, 9)
    tgt = torch.tensor([2, PAD_ID, 5, 6])
    got = smoothed_loss_sum(logits, tgt, 0.0)
    logp = F.log_softmax(logits, -1)
    want = -(logp[0, 2] + logp[2, 5] + logp[3, 6])
    assert torch.allclose(got, want, atol=1e-5)


def test_uniform_logits_give_log_vocab():
    V = 50
    got = smoothed_loss_sum(torch.zeros(3, V), torch.tensor([4, 5, 6]), 0.1)
    assert got.item() == pytest.approx(3 * torch.log(torch.tensor(float(V))).item(), rel=1e-5)


def test_apply_overrides():
    cfg = Config()
    apply_overrides(cfg, ["train.grad_accum_steps=4", "train.lr=7e-4", "model.dropout=0.2", "train.precision=fp16"])
    assert cfg.train.grad_accum_steps == 4 and cfg.train.lr == pytest.approx(7e-4)
    assert cfg.model.dropout == 0.2 and cfg.train.precision == "fp16"
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["train.nonexistent=1"])
