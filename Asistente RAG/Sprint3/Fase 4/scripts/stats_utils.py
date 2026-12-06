"""Pruebas estadísticas pareadas de la Fase 1 (α = 0.05): McNemar exacto, Wilcoxon e IC 95 % bootstrap."""
from __future__ import annotations

import numpy as np
from scipy import stats

ALPHA = 0.05
N_BOOT = 10_000


def bootstrap_ci(values, seed: int = 42, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """Media e IC 95 % percentil."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, v.size, (n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a, b, seed: int = 42) -> tuple[float, float, float]:
    """Diferencia media a − b (pareada por pregunta) con IC 95 % bootstrap."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), seed)


def mcnemar_exact(a, b) -> dict:
    """McNemar exacto (binomial sobre los pares discordantes). a, b: aciertos 0/1 por pregunta."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"solo_a": only_a, "solo_b": only_b, "p": p}


def wilcoxon_paired(a, b) -> float:
    """Wilcoxon de rangos con signo; p = 1 si no hay diferencias."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.any(d != 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def compare_binary(a, b, seed: int = 42) -> dict:
    diff, lo, hi = paired_diff_ci(a, b, seed)
    return {"a": float(np.mean(a)), "b": float(np.mean(b)), "dif": diff, "ic95": [lo, hi],
            "prueba": "McNemar exacto", **mcnemar_exact(a, b)}


def compare_continuous(a, b, seed: int = 42) -> dict:
    diff, lo, hi = paired_diff_ci(a, b, seed)
    return {"a": float(np.mean(a)), "b": float(np.mean(b)), "dif": diff, "ic95": [lo, hi],
            "prueba": "Wilcoxon pareado", "p": wilcoxon_paired(a, b)}


def better(result: dict) -> bool:
    """a supera a b de forma significativa."""
    return result["dif"] > 0 and result["p"] < ALPHA
