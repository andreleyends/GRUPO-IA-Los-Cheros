"""Métricas de recuperación: recall@k y MRR.

recall@k = (1/Q) Σ 1[g_j ∈ C_k(q_j)]     MRR = (1/Q) Σ 1/rank_j
Acierto = recuperar cualquier fragmento del artículo fuente.
"""
from __future__ import annotations

import pandas as pd


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> int:
    return int(bool(set(ranked[:k]) & gold))


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, cid in enumerate(ranked, start=1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def summarize(per_question: list[dict], ks: list[int]) -> pd.DataFrame:
    """Tabla por subconjunto (todas, literal, parafraseada). Cada fila de entrada tiene
    'style', 'ranked' (chunk_ids) y 'gold'."""
    rows = []
    groups = {"todas": per_question}
    for style in sorted({q["style"] for q in per_question}):
        groups[style] = [q for q in per_question if q["style"] == style]
    for name, qs in groups.items():
        if not qs:
            continue
        row = {"subconjunto": name, "n": len(qs)}
        for k in ks:
            row[f"recall@{k}"] = sum(hit_at_k(q["ranked"], q["gold"], k) for q in qs) / len(qs)
        row["MRR"] = sum(reciprocal_rank(q["ranked"], q["gold"]) for q in qs) / len(qs)
        rows.append(row)
    return pd.DataFrame(rows)
