import pytest

spm = pytest.importorskip("sentencepiece")

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID
from kntrans.tokenizer import Tokenizer

EN = ["I am going to the market", "She reads a book every day", "Good morning to everyone here",
      "The weather is nice today", "He plays cricket with his friends"] * 20
KN = ["ನಾನು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ", "ಅವಳು ಪ್ರತಿದಿನ ಪುಸ್ತಕ ಓದುತ್ತಾಳೆ", "ಇಲ್ಲಿರುವ ಎಲ್ಲರಿಗೂ ಶುಭೋದಯ",
      "ಇಂದು ಹವಾಮಾನ ಚೆನ್ನಾಗಿದೆ", "ಅವನು ಸ್ನೇಹಿತರೊಂದಿಗೆ ಕ್ರಿಕೆಟ್ ಆಡುತ್ತಾನೆ"] * 20


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("spm")
    corpus = d / "c.txt"
    corpus.write_text("\n".join(EN + KN), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(d / "t"), vocab_size=400, model_type="unigram",
        character_coverage=1.0, pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>",
        normalization_rule_name="identity", split_digits=True, byte_fallback=True,
        hard_vocab_limit=False,
    )
    return Tokenizer(d / "t.model")


def test_special_ids(tok):
    assert (tok.sp.pad_id(), tok.sp.unk_id(), tok.sp.bos_id(), tok.sp.eos_id()) == (0, 1, 2, 3)


def test_round_trip_english_and_kannada(tok):
    for s in EN[:5] + KN[:5]:
        assert tok.decode(tok.encode(s)) == s


def test_bos_eos_flags(tok):
    base = tok.encode("I am going")
    assert tok.encode("I am going", add_eos=True) == base + [EOS_ID]
    assert tok.encode("I am going", add_bos=True) == [BOS_ID] + base
    assert tok.encode_batch(["I am going"], add_bos=True, add_eos=True)[0] == [BOS_ID] + base + [EOS_ID]


def test_decode_strips_special_tokens(tok):
    ids = [BOS_ID] + tok.encode(KN[0]) + [EOS_ID, PAD_ID, PAD_ID]
    assert tok.decode(ids) == KN[0]


def test_byte_fallback_avoids_unk_on_unseen_chars(tok):
    ids = tok.encode("hello 🙂 world")
    assert UNK_ID not in ids
    assert tok.decode(ids) == "hello 🙂 world"


def test_zwj_survives_round_trip(tok):
    s = "ಕ\u0ccd\u200dರ"            # includes ZWJ, which KN-3 deliberately keeps
    assert tok.decode(tok.encode(s)) == s
