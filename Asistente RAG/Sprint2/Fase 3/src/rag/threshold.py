"""Calibración del umbral de rechazo τ (H3), SOLO con el conjunto de validación.

Regla: si max_i s(q, c_i) < τ, el sistema responde el texto de rechazo.
Se elige el τ que maximiza la exactitud balanceada:
    0.5 · (% rechazo correcto en preguntas sin respuesta + % de preguntas con respuesta no rechazadas)
En empate, se prefiere el τ con menos rechazo indebido.
"""
from __future__ import annotations

import numpy as np


def rates_at(tau: float, scores: np.ndarray, answerable: np.ndarray) -> dict:
    refuse = scores < tau
    correct = float(refuse[~answerable].mean()) if (~answerable).any() else float("nan")
    false = float(refuse[answerable].mean()) if answerable.any() else float("nan")
    return {"tau": float(tau), "rechazo_correcto": correct, "rechazo_indebido": false,
            "exactitud_balanceada": 0.5 * (correct + (1 - false))}


def calibrate_threshold(max_scores, answerable) -> dict:
    s = np.asarray(max_scores, dtype=float)
    a = np.asarray(answerable, dtype=bool)
    if a.all() or (~a).all():
        raise ValueError("Se necesitan preguntas con y sin respuesta para calibrar τ.")
    candidates = np.unique(s)
    best = None
    for t in candidates:
        r = rates_at(t, s, a)
        key = (r["exactitud_balanceada"], -r["rechazo_indebido"], -t)
        if best is None or key > best[0]:
            best = (key, r)
    result = best[1]
    result.update(n_con_respuesta=int(a.sum()), n_sin_respuesta=int((~a).sum()))
    return result
