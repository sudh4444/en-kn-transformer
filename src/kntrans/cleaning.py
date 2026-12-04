"""KN-3: text normalization + pair filters.  -> src/kntrans/cleaning.py

Pure python (no torch). Each filter returns a reason string so we can see what was dropped and why.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

# Kannada block. Digits U+0CE6..U+0CEF are excluded from the "script letters" count.
_KN_LO, _KN_HI = 0x0C80, 0x0CFF
_KN_DIGITS = range(0x0CE6, 0x0CF0)

# Control / invisible chars to drop. NOTE: U+200C (ZWNJ) and U+200D (ZWJ) are KEPT: Kannada
# conjunct rendering can depend on them.
_BAD_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b\u200e\u200f\u2028\u2029\ufeff]")
_URL_OR_HTML = re.compile(r"(https?://|www\.|<[a-zA-Z/][^>]*>)")


@dataclass
class CleanConfig:
    min_words: int = 2
    max_words: int = 100
    max_chars: int = 600
    max_src_over_tgt: float = 4.0   # en_words / kn_words (Kannada is agglutinative: fewer words)
    max_tgt_over_src: float = 2.0   # kn_words / en_words
    min_tgt_kn_ratio: float = 0.5   # share of Kannada-script letters on the target side
    max_src_kn_ratio: float = 0.1   # source (English) side should be almost free of Kannada


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _BAD_CHARS.sub("", text)
    return " ".join(text.split())


def kn_ratio(text: str) -> float:
    """Kannada letters / (Kannada + Latin + other-script letters). Digits, punctuation ignored."""
    kn = latin = other = 0
    for ch in text:
        cp = ord(ch)
        if _KN_LO <= cp <= _KN_HI:
            if cp not in _KN_DIGITS:
                kn += 1
        elif ch.isascii():
            if ch.isalpha():
                latin += 1
        elif ch.isalpha():
            other += 1
    total = kn + latin + other
    return kn / total if total else 0.0


def has_letters(text: str) -> bool:
    return any(ch.isalpha() or _KN_LO <= ord(ch) <= _KN_HI for ch in text)


def pair_key(src: str, tgt: str) -> int:
    h = hashlib.blake2b((src.casefold() + "\t" + tgt.casefold()).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big")


def reject_reason(src: str, tgt: str, cfg: CleanConfig) -> str | None:
    """Return why a (normalized) pair should be dropped, or None to keep it."""
    if not src or not tgt:
        return "empty"
    if src == tgt:
        return "identical"
    if _URL_OR_HTML.search(src) or _URL_OR_HTML.search(tgt):
        return "url_or_html"
    if not has_letters(src) or not has_letters(tgt):
        return "no_letters"
    if len(src) > cfg.max_chars or len(tgt) > cfg.max_chars:
        return "too_many_chars"
    ns, nt = len(src.split()), len(tgt.split())
    if min(ns, nt) < cfg.min_words:
        return "too_few_words"
    if max(ns, nt) > cfg.max_words:
        return "too_many_words"
    if ns / nt > cfg.max_src_over_tgt or nt / ns > cfg.max_tgt_over_src:
        return "length_ratio"
    if kn_ratio(tgt) < cfg.min_tgt_kn_ratio:
        return "tgt_not_kannada"
    if kn_ratio(src) > cfg.max_src_kn_ratio:
        return "src_has_kannada"
    return None
