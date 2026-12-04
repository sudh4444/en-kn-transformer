import pytest
import torch

from kntrans.config import PAD_ID
from kntrans.embeddings import SinusoidalPositionalEncoding, TokenEmbedding, TransformerEmbedding


def test_pe_position_zero_is_sin0_cos0():
    pe = SinusoidalPositionalEncoding(8, 16)
    out = pe(torch.zeros(1, 1, 8))[0, 0]
    assert torch.allclose(out[0::2], torch.zeros(4))
    assert torch.allclose(out[1::2], torch.ones(4))


def test_pe_matches_formula():
    d, pos = 16, 7
    pe = SinusoidalPositionalEncoding(d, 32)
    out = pe(torch.zeros(1, pos + 1, d))[0, pos]
    for i in range(d // 2):
        angle = pos / (10000 ** (2 * i / d))
        assert out[2 * i].item() == pytest.approx(torch.sin(torch.tensor(angle)).item(), abs=1e-5)
        assert out[2 * i + 1].item() == pytest.approx(torch.cos(torch.tensor(angle)).item(), abs=1e-5)


def test_pe_offset_matches_full_sequence():
    pe = SinusoidalPositionalEncoding(16, 64)
    x = torch.randn(2, 10, 16)
    full = pe(x)
    step = pe(x[:, 6:7], offset=6)          # what incremental decoding will do
    assert torch.allclose(full[:, 6:7], step, atol=1e-6)


def test_pe_not_in_state_dict_and_length_guard():
    pe = SinusoidalPositionalEncoding(8, 4)
    assert len(pe.state_dict()) == 0
    with pytest.raises(ValueError):
        pe(torch.zeros(1, 5, 8))


def test_pe_odd_d_model_rejected():
    with pytest.raises(ValueError):
        SinusoidalPositionalEncoding(7)


def test_token_embedding_scale_and_pad_row():
    emb = TokenEmbedding(100, 64)
    assert torch.all(emb.weight[PAD_ID] == 0)
    ids = torch.tensor([[5, 6, PAD_ID]])
    out = emb(ids)
    assert out.shape == (1, 3, 64)
    assert torch.all(out[0, 2] == 0)
    # std of scaled embeddings should be ~1
    big = TokenEmbedding(5000, 64)
    assert big(torch.arange(4, 5000)).std().item() == pytest.approx(1.0, abs=0.1)


def test_transformer_embedding_shapes_and_shared_weights():
    tok = TokenEmbedding(100, 32)
    enc_emb = TransformerEmbedding(tok, max_len=16, dropout=0.0)
    dec_emb = TransformerEmbedding(tok, max_len=16, dropout=0.0)
    assert enc_emb.token_emb.weight is dec_emb.token_emb.weight
    assert enc_emb(torch.randint(4, 100, (3, 9))).shape == (3, 9, 32)
