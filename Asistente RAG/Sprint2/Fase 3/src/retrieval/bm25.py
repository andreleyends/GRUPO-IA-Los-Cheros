"""BM25 (Robertson y Zaragoza, 2009), implementado sin dependencias externas.

score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
IDF(t) = ln(1 + (N − n_t + 0.5) / (n_t + 0.5))
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25Index":
        docs = [Counter(tokenize(t)) for t in texts]
        self.n_docs = len(docs)
        self.doc_len = np.array([sum(d.values()) for d in docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        self.idf = {t: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, tf in d.items():
                self.postings[t].append((i, tf))
        return self

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n_docs)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += idf * tf * (self.k1 + 1) / norm
        return s

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        k = min(k, self.n_docs)
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx], kind="stable")]
        return [(int(i), float(s[i])) for i in idx]
