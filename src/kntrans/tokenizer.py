"""KN-4: thin wrapper around a SentencePiece model.  -> src/kntrans/tokenizer.py

Conventions used from KN-5 on:
  encoder input : encode(src, add_eos=True)                 -> [t1 t2 ... </s>]
  decoder input : [<s>] + encode(tgt)                       -> [<s> t1 t2 ...]
  decoder target: encode(tgt, add_eos=True)                 -> [t1 t2 ... </s>]
"""
from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

from kntrans.config import BOS_ID, EOS_ID, PAD_ID, UNK_ID

_SPECIAL = {PAD_ID, UNK_ID, BOS_ID, EOS_ID}


class Tokenizer:
    def __init__(self, model_path: str | Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        got = (self.sp.pad_id(), self.sp.unk_id(), self.sp.bos_id(), self.sp.eos_id())
        if got != (PAD_ID, UNK_ID, BOS_ID, EOS_ID):
            raise ValueError(f"special ids {got} do not match kntrans.config (pad,unk,bos,eos)")

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self.sp.encode(text)
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def encode_batch(self, texts: list[str], add_bos: bool = False, add_eos: bool = False) -> list[list[int]]:
        out = self.sp.encode(texts)
        if add_bos or add_eos:
            out = [([BOS_ID] if add_bos else []) + ids + ([EOS_ID] if add_eos else []) for ids in out]
        return out

    def decode(self, ids: list[int]) -> str:
        """Drops pad/unk/bos/eos before decoding."""
        return self.sp.decode([i for i in ids if i not in _SPECIAL])

    def id_to_piece(self, i: int) -> str:
        return self.sp.id_to_piece(i)
