from kntrans.cleaning import CleanConfig, kn_ratio, normalize, pair_key, reject_reason

CFG = CleanConfig()
EN = "I am going to the market"
KN = "ನಾನು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ"


def test_normalize_collapses_whitespace_and_strips_invisibles():
    assert normalize("  a\u200bb \t c\n") == "ab c"
    assert normalize("a\ufeffb") == "ab"


def test_normalize_keeps_zwj_and_zwnj():
    s = "ಕ\u0ccd\u200dರ"
    assert "\u200d" in normalize(s)
    assert "\u200c" in normalize("ಕ\u200cರ")


def test_kn_ratio():
    assert kn_ratio(KN) > 0.99
    assert kn_ratio(EN) == 0.0
    assert kn_ratio("1234 !!") == 0.0
    assert 0.3 < kn_ratio("ನಾನು hello") < 0.7


def test_good_pair_kept():
    assert reject_reason(EN, KN, CFG) is None


def test_rejections():
    assert reject_reason("", KN, CFG) == "empty"
    assert reject_reason(EN, EN, CFG) == "identical"
    assert reject_reason("see http://x.com now ok", KN, CFG) == "url_or_html"
    assert reject_reason("1234 5678", "9999 0000", CFG) == "no_letters"
    assert reject_reason("Hello", KN, CFG) == "too_few_words"
    assert reject_reason(" ".join(["word"] * 120), " ".join(["ಪದ"] * 120), CFG) == "too_many_words"
    # English 10 words vs Kannada 2 words -> ratio 5 > 4
    assert reject_reason("one two three four five six seven eight nine ten", "ನಾನು ಹೋಗುತ್ತೇನೆ", CFG) == "length_ratio"
    assert reject_reason(EN, "I am going to market", CFG) == "tgt_not_kannada"
    assert reject_reason("ನಾನು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ ಇಂದು", KN, CFG) == "src_has_kannada"


def test_pair_key_is_stable_and_case_insensitive():
    assert pair_key("Hello there", KN) == pair_key("hello THERE", KN)
    assert pair_key("a b", KN) != pair_key("a c", KN)
