"""Interfaz común de recuperación: devuelve fragmentos con metadatos y puntaje."""
from __future__ import annotations

import hashlib
import time

from .bm25 import BM25Index
from .hybrid import HybridRRF

HIT_FIELDS = ("chunk_id", "norm_id", "norm_short_title", "article_label", "article_title", "text")


class ChunkRetriever:
    def __init__(self, name: str, backend, chunks: list[dict], text_field: str):
        self.name = name
        self.backend = backend
        self.chunks = chunks
        self.text_field = text_field

    def search(self, query: str, k: int) -> list[dict]:
        hits = []
        for rank, (i, score) in enumerate(self.backend.search(query, k), start=1):
            c = self.chunks[i]
            hit = {f: c.get(f) for f in HIT_FIELDS}
            hit.update(score=score, rank=rank)
            hits.append(hit)
        return hits


def corpus_fingerprint(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
    return h.hexdigest()[:16]


def build_retriever(name: str, cfg: dict, chunks: list[dict], _cache: dict | None = None):
    """Construye 'bm25', 'dense' o 'hybrid'. Devuelve (retriever, segundos de indexación)."""
    _cache = {} if _cache is None else _cache
    rcfg = cfg["retrieval"]
    field = rcfg["text_field"]
    texts = [c.get(field) or c["text"] for c in chunks]
    t0 = time.perf_counter()
    if name == "bm25":
        backend = _cache.get("bm25") or BM25Index(**rcfg["bm25"]).fit(texts)
    elif name == "dense":
        backend = _cache.get("dense")
        if backend is None:
            from .dense import DenseIndex

            d = rcfg["dense"]
            backend = DenseIndex(d["model"], d["batch_size"], d["query_prefix"], d["passage_prefix"])
            fp = corpus_fingerprint(texts)
            cache_dir = cfg["_resolved"]["index_dir"] / d["model"].replace("/", "__")
            if not backend.try_load(cache_dir, fp):
                backend.fit(texts)
                backend.save(cache_dir, fp)
    elif name == "hybrid":
        bm25, _ = build_retriever("bm25", cfg, chunks, _cache)
        dense, _ = build_retriever("dense", cfg, chunks, _cache)
        backend = HybridRRF([bm25.backend, dense.backend], **rcfg["hybrid"])
    else:
        raise ValueError(f"Recuperador desconocido: {name} (use bm25, dense o hybrid)")
    _cache[name] = backend
    return ChunkRetriever(name, backend, chunks, field), time.perf_counter() - t0
