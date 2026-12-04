"""KN-15: FLORES loading + metrics.   -> src/kntrans/evaluation.py

chrF++ (character n-grams + word bigrams) is the primary metric: for a morphologically rich
language like Kannada, BLEU on whitespace words is harsh and noisy. BLEU is reported as a secondary
number; spBLEU (SentencePiece-tokenized BLEU, FLORES-style) is optional and needs a one-off download.
"""
from __future__ import annotations

from pathlib import Path

from kntrans.cleaning import normalize


def load_flores(flores_dir: str | Path, split: str = "dev") -> tuple[list[str], list[str]]:
    """Reads <dir>/<split>.eng_Latn and <dir>/<split>.kan_Knda (one sentence per line).

    Applies the same NFC/invisible-char normalization used on the training data, so source text
    looks like what the model was trained on and references are compared in a canonical form.
    """
    d = Path(flores_dir)
    en = [normalize(l) for l in (d / f"{split}.eng_Latn").read_text(encoding="utf-8").split("\n") if l.strip()]
    kn = [normalize(l) for l in (d / f"{split}.kan_Knda").read_text(encoding="utf-8").split("\n") if l.strip()]
    if len(en) != len(kn):
        raise ValueError(f"{split}: {len(en)} English lines vs {len(kn)} Kannada lines")
    return en, kn


def compute_metrics(hyps: list[str], refs: list[str], spbleu: bool = False) -> dict:
    from sacrebleu.metrics import BLEU, CHRF

    if len(hyps) != len(refs):
        raise ValueError("hyps and refs differ in length")
    chrf = CHRF(word_order=2)                                   # chrF++
    out = {
        "chrF++": chrf.corpus_score(hyps, [refs]).score,
        "BLEU": BLEU().corpus_score(hyps, [refs]).score,
        "chrF++_signature": str(chrf.get_signature()),
    }
    if spbleu:
        try:
            out["spBLEU"] = BLEU(tokenize="flores200").corpus_score(hyps, [refs]).score
        except Exception as e:                                    # needs network the first time
            out["spBLEU"] = f"unavailable ({type(e).__name__})"
    return out
