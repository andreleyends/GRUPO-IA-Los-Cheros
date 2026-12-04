"""Baseline B: BM25 + respuesta extractiva (la oración del mejor fragmento más parecida a la pregunta)."""
from __future__ import annotations

import re

from ..retrieval.text import tokenize

_SENT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-ZÁÉÍÓÚÑ0-9(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text or "") if len(s.split()) >= 4]


def extractive_answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return ""
    top = hits[0]
    q = set(tokenize(question))
    sentences = split_sentences(top.get("text", "")) or [top.get("text", "")]
    best = max(sentences, key=lambda s: (len(q & set(tokenize(s))), -sentences.index(s)))
    return f"{best} [{top['norm_short_title']}, {top['article_label']}]"
