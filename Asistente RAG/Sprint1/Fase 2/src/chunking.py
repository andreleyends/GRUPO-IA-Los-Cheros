"""Fragmentación (chunking) por artículo con solapamiento.

Cada artículo se divide en ventanas de ``max_words`` palabras con
``overlap_words`` de solapamiento, de modo que ningún fragmento supere el límite
de 512 tokens del recuperador dense multilingual-e5 (Wang et al., 2024).
"""
from __future__ import annotations

from collections import defaultdict

from .config import Norm
from .segmentation import Article, group_slug
from .utils import count_words


def _window(words: list[str], size: int, overlap: int):
    if size <= 0:
        raise ValueError("max_words debe ser > 0")
    step = max(size - overlap, 1)
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        yield start, end, words[start:end]
        if end >= len(words):
            break
        start += step


def build_chunks(article: Article, norm: Norm, cfg: dict) -> list[dict]:
    max_words = int(cfg["max_words"])
    overlap = int(cfg["overlap_words"])
    min_words = int(cfg["min_words"])

    text = article.text.strip()
    words = text.split()
    if not words:
        return []

    windows = list(_window(words, max_words, overlap))
    base_group = group_slug(article)
    chunks: list[dict] = []
    for idx, (start, end, w) in enumerate(windows):
        chunk_text = " ".join(w).strip()
        if count_words(chunk_text) < min_words and not (len(windows) == 1 and article.words >= min_words):
            continue
        header = f"{norm.short_title} — {article.article_label}"
        if article.article_title:
            header += f". {article.article_title}"
        chunks.append(
            {
                "chunk_id": f"{article.norm_id}-{article.order:04d}-{idx:02d}",
                "norm_id": article.norm_id,
                "identifier": article.identifier,
                "norm_short_title": article.norm_short_title,
                "source_tier": article.source_tier,
                "publication_date": article.publication_date,
                "article_label": article.article_label,
                "article_number": article.article_number,
                "article_title": article.article_title,
                "title": article.title,
                "chapter": article.chapter,
                "group_label": article.group_label,
                "group_id": base_group,
                "order": article.order,
                "chunk_index": idx,
                "n_chunks": len(windows),
                "words": count_words(chunk_text),
                "char_len": len(chunk_text),
                "text": chunk_text,
                "contextual_text": f"{header}\n{chunk_text}",
            }
        )
    return chunks


def refine_group_ids(chunks: list[dict], max_group_chunks: int) -> list[dict]:
    """Subdivide grupos demasiado grandes para que la partición 70/15/15 sea viable.

    Se mantiene la regla "un grupo no se reparte entre particiones": la subdivisión
    solo crea grupos más pequeños y disjuntos, nunca mezcla particiones.
    """
    by_group: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_group[c["group_id"]].append(c)

    for base, items in by_group.items():
        if len(items) <= max_group_chunks:
            continue
        items.sort(key=lambda c: (c["order"], c["chunk_index"]))
        for part, start in enumerate(range(0, len(items), max_group_chunks)):
            for c in items[start : start + max_group_chunks]:
                c["group_id"] = f"{base}::g{part}"
    return chunks
