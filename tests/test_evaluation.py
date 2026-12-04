import tempfile
from pathlib import Path

import pytest

from kntrans.evaluation import compute_metrics, load_flores


def test_load_flores_normalizes_and_checks_alignment():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "dev.eng_Latn").write_text("Hello   world\nSecond line\n", encoding="utf-8")
        (Path(d) / "dev.kan_Knda").write_text("ನಮಸ್ಕಾರ ಜಗತ್ತು\nಎರಡನೇ ಸಾಲು\n", encoding="utf-8")
        en, kn = load_flores(d, "dev")
        assert en == ["Hello world", "Second line"]
        assert len(kn) == 2
        (Path(d) / "dev.kan_Knda").write_text("only one\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_flores(d, "dev")


def test_metrics_identical_text_scores_100_and_garbage_scores_low():
    pytest.importorskip("sacrebleu")
    refs = ["ನಾನು ಮಾರುಕಟ್ಟೆಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ", "ಅವಳು ಪ್ರತಿದಿನ ಪುಸ್ತಕ ಓದುತ್ತಾಳೆ"]
    perfect = compute_metrics(refs, refs)
    assert perfect["chrF++"] == pytest.approx(100.0)
    assert perfect["BLEU"] == pytest.approx(100.0)
    bad = compute_metrics(["abc def", "xyz"], refs)
    assert bad["chrF++"] < 10
