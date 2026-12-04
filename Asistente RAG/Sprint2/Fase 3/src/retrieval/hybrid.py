"""Recuperador híbrido por fusión de rangos recíprocos (RRF).

score(d) = Σ_r 1 / (rrf_k + rank_r(d)). No necesita calibrar escalas entre BM25 y coseno.
"""
from __future__ import annotations

from collections import defaultdict


class HybridRRF:
    def __init__(self, backends: list, rrf_k: int = 60, depth: int = 50):
        self.backends = backends
        self.rrf_k = rrf_k
        self.depth = depth

    def fit(self, texts: list[str]) -> "HybridRRF":
        return self  # los backends ya vienen ajustados

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        fused: dict[int, float] = defaultdict(float)
        for backend in self.backends:
            for rank, (i, _) in enumerate(backend.search(query, self.depth), start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(int(i), float(s)) for i, s in top]
