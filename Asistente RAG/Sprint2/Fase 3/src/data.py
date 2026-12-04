"""Lectura de los productos de la Fase 2 (fragmentos y particiones)."""
from __future__ import annotations

import json
from pathlib import Path

_TRUE = {True, "True", "true", 1, "1"}
_INT_FIELDS = ("order", "chunk_index", "n_chunks", "words", "char_len")


class TestSetLocked(RuntimeError):
    """Se intenta usar el conjunto de prueba antes de la Fase 4."""

    __test__ = False  # evita que pytest la confunda con una clase de pruebas


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_chunks(cfg: dict) -> list[dict]:
    """Fragmentos del corpus (índice completo: el índice no se parte por split)."""
    rows = _read_jsonl(cfg["_resolved"]["chunks"])
    for r in rows:
        for k in _INT_FIELDS:
            if r.get(k) not in (None, ""):
                r[k] = int(r[k])
    return rows


def load_split(cfg: dict, split: str, allow_test: bool = False) -> list[dict]:
    """Preguntas de una partición. El conjunto de prueba está bloqueado por defecto."""
    if split == "test" and not allow_test:
        raise TestSetLocked(
            "El conjunto de prueba está congelado hasta la Fase 4 (Sprint 3). "
            "En la Fase 3 todas las decisiones se toman con 'val'."
        )
    rows = _read_jsonl(cfg["_resolved"]["splits_dir"] / f"{split}.jsonl")
    for r in rows:
        r["answerable"] = r.get("answerable") in _TRUE
        for k in ("norm_id", "source_chunk_id", "article_label", "norm_short_title"):
            if r.get(k) in ("None", "nan"):
                r[k] = None
    return rows


def article_key(chunk: dict) -> tuple[str, int]:
    """Un artículo = (norma, orden). Un artículo largo puede tener varios fragmentos."""
    return chunk["norm_id"], int(chunk["order"])


def build_gold_map(chunks: list[dict]) -> dict[str, set[str]]:
    """chunk_id -> conjunto de chunk_id del MISMO artículo.

    Recuperar cualquier parte del artículo fuente cuenta como acierto (regla fijada en la Fase 2)."""
    by_article: dict[tuple[str, int], set[str]] = {}
    for c in chunks:
        by_article.setdefault(article_key(c), set()).add(c["chunk_id"])
    return {c["chunk_id"]: by_article[article_key(c)] for c in chunks}


def gold_for(qa: dict, gold_map: dict[str, set[str]]) -> set[str]:
    if not qa["answerable"] or not qa.get("source_chunk_id"):
        return set()
    return gold_map.get(qa["source_chunk_id"], {qa["source_chunk_id"]})
