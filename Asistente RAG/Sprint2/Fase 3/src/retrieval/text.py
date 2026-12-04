"""Normalización y tokenización en español (para BM25 y la respuesta extractiva)."""
from __future__ import annotations

import re
import unicodedata

_STOP = """a al ante bajo con contra de del desde donde durante e el ella ellas ellos en entre era es esa ese
eso esta este esto estos estas fue ha han hasta la las le les lo los mas me mi no nos o para pero por que
se ser si sin sobre su sus te tu un una unos unas y ya cual cuales como cuando cuanto quien quienes cada
otro otra otros otras dicho dicha""".split()


def normalize(text: str) -> str:
    """Minúsculas y sin tildes: 'Artículo' -> 'articulo'."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


STOPWORDS = {normalize(w) for w in _STOP}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokens alfanuméricos sin stopwords. Conserva números (p. ej. el número de artículo)."""
    return [t for t in _TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS]
