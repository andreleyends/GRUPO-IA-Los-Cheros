"""Deriva poblacional y de desempeno entre una referencia y una foto actual."""
from __future__ import annotations

import bisect
import math
from collections import Counter

from .metrics import _as_bool, _as_float, _answered, quantile

NUMERIC_FEATURES = {
    "top_score": "top_score",
    "longitud_pregunta_palabras": "longitud_pregunta_palabras",
    "longitud_respuesta_palabras": "longitud_respuesta_palabras",
}


def feature_values(rows: list[dict], feature: str) -> list:
    values = []
    for row in rows:
        if feature == "top_score":
            value = _as_float(row.get("top_score"))
        elif feature == "longitud_pregunta_palabras":
            value = len((row.get("question") or "").split())
        elif feature == "longitud_respuesta_palabras":
            value = len((row.get("output") or "").split()) if _answered(row) else None
        elif feature == "estilo":
            value = row.get("style") or "sin_estilo"
        elif feature == "norma":
            value = row.get("norm_id") or "sin_norma"
        else:
            value = None
        if value is not None:
            values.append(value)
    return values


def psi(reference: list[float], current: list[float], bins: int = 10) -> float | None:
    reference = [v for v in reference if v is not None and math.isfinite(v)]
    current = [v for v in current if v is not None and math.isfinite(v)]
    if len(reference) < 2 or len(current) < 2:
        return None
    if max(reference) - min(reference) < 1e-12:
        return None
    edges = sorted({quantile(reference, i / bins) for i in range(bins + 1)})
    if len(edges) < 2:
        return None
    n_bins = len(edges) - 1

    def proportions(data):
        counts = [0] * n_bins
        for value in data:
            index = bisect.bisect_right(edges, value) - 1
            index = min(max(index, 0), n_bins - 1)
            counts[index] += 1
        total = len(data)
        return [count / total for count in counts]

    ref_p = proportions(reference)
    cur_p = proportions(current)
    result = 0.0
    for p, q in zip(ref_p, cur_p):
        p = max(p, 1e-6)
        q = max(q, 1e-6)
        result += (p - q) * math.log(p / q)
    return result


def tvd(reference: list[str], current: list[str]) -> float | None:
    if not reference or not current:
        return None
    ref_counts = Counter(reference)
    cur_counts = Counter(current)
    categories = set(ref_counts) | set(cur_counts)
    ref_total = sum(ref_counts.values())
    cur_total = sum(cur_counts.values())
    return 0.5 * sum(
        abs(ref_counts[c] / ref_total - cur_counts[c] / cur_total) for c in categories
    )


def level(value: float | None, medium: float, high: float) -> str:
    if value is None:
        return "no_calculable"
    if value < medium:
        return "estable"
    if value < high:
        return "revisar"
    return "accion"


def distribution_drift(reference_rows: list[dict], current_rows: list[dict], cfg: dict) -> list[dict]:
    d = cfg["deriva"]
    min_n = d.get("minimo_n", 30)
    results = []
    for feature in d.get("caracteristicas", []):
        ref_values = feature_values(reference_rows, feature)
        cur_values = feature_values(current_rows, feature)
        if feature in NUMERIC_FEATURES:
            value = psi(ref_values, cur_values, d.get("bins", 10))
            kind = "PSI"
            level_value = level(value, d.get("psi_medio", 0.10), d.get("psi_alto", 0.25))
            ref_detail = quantile(ref_values, 0.5)
            cur_detail = quantile(cur_values, 0.5)
        else:
            value = tvd([str(v) for v in ref_values], [str(v) for v in cur_values])
            kind = "TVD"
            level_value = level(value, d.get("tvd_medio", 0.05), d.get("tvd_alto", 0.15))
            ref_detail = None
            cur_detail = None
        if len(ref_values) < min_n or len(cur_values) < min_n:
            level_value = "muestra_insuficiente"
        results.append(
            {
                "caracteristica": feature,
                "tipo": "numerica" if feature in NUMERIC_FEATURES else "categorica",
                "metrica": kind,
                "valor": value,
                "n_referencia": len(ref_values),
                "n_actual": len(cur_values),
                "mediana_referencia": ref_detail,
                "mediana_actual": cur_detail,
                "nivel": level_value,
            }
        )

    ref_refusal = [1.0 if _as_bool(r.get("refused")) or _as_bool(r.get("refused_by_threshold")) else 0.0 for r in reference_rows]
    cur_refusal = [1.0 if _as_bool(r.get("refused")) or _as_bool(r.get("refused_by_threshold")) else 0.0 for r in current_rows]
    ref_rate = sum(ref_refusal) / len(ref_refusal) if ref_refusal else None
    cur_rate = sum(cur_refusal) / len(cur_refusal) if cur_refusal else None
    diff_pp = (cur_rate - ref_rate) * 100 if ref_rate is not None and cur_rate is not None else None
    cutoff = d.get("diferencia_rechazo_pp", 5.0)
    if diff_pp is None or len(ref_refusal) < min_n or len(cur_refusal) < min_n:
        refusal_level = "no_calculable"
    elif abs(diff_pp) > 2 * cutoff:
        refusal_level = "accion"
    elif abs(diff_pp) > cutoff:
        refusal_level = "revisar"
    else:
        refusal_level = "estable"
    results.append(
        {
            "caracteristica": "tasa_rechazo",
            "tipo": "numerica",
            "metrica": "diferencia_pp",
            "valor": diff_pp,
            "n_referencia": len(reference_rows),
            "n_actual": len(current_rows),
            "mediana_referencia": ref_rate,
            "mediana_actual": cur_rate,
            "nivel": refusal_level,
        }
    )
    return results


def performance_drift(reference: dict, current: dict, cfg: dict) -> list[dict]:
    max_drop = cfg["umbrales"].get("caida_max_pp", 8.0)
    max_undue = cfg["umbrales"].get("aumento_rechazo_indebido_max_pp", 5.0)
    checks = [
        ("cita_correcta_global", "calidad", "min", max_drop),
        ("recall@5", "recuperacion", "min", max_drop),
        ("MRR", "recuperacion", "min", max_drop),
        ("rechazo_correcto", "seguridad", "min", max_drop),
        ("rechazo_indebido", "seguridad", "max", max_undue),
        ("fidelidad", "calidad", "min", max_drop),
    ]
    rows = []
    for key, category, direction, allowed in checks:
        ref = reference.get(key)
        cur = current.get(key)
        if ref is None or cur is None:
            rows.append(
                {
                    "metrica": key,
                    "categoria": category,
                    "referencia": ref,
                    "actual": cur,
                    "delta_pp": None,
                    "nivel": "sin_dato",
                }
            )
            continue
        delta_pp = (cur - ref) * 100
        if direction == "min":
            drop = -delta_pp
            if drop > allowed:
                level_value = "accion"
            elif drop > allowed / 2:
                level_value = "revisar"
            else:
                level_value = "estable"
        else:
            increase = delta_pp
            if increase > allowed:
                level_value = "accion"
            elif increase > allowed / 2:
                level_value = "revisar"
            else:
                level_value = "estable"
        rows.append(
            {
                "metrica": key,
                "categoria": category,
                "referencia": ref,
                "actual": cur,
                "delta_pp": delta_pp,
                "nivel": level_value,
            }
        )

    ref_lat = reference.get("latencia_total_p95_ms")
    cur_lat = current.get("latencia_total_p95_ms")
    if ref_lat and cur_lat:
        delta_pct = (cur_lat - ref_lat) / ref_lat * 100
        if delta_pct > 50:
            level_value = "accion"
        elif delta_pct > 25:
            level_value = "revisar"
        else:
            level_value = "estable"
        rows.append(
            {
                "metrica": "latencia_total_p95_ms",
                "categoria": "costo",
                "referencia": ref_lat,
                "actual": cur_lat,
                "delta_pp": delta_pct,
                "nivel": level_value,
            }
        )
    return rows
