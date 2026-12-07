"""Metricas de calidad, rechazo, recuperacion y costo de una foto de evaluacion."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "si", "yes"}
    return bool(value)


def _as_float(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def quantile(values: Iterable[float], q: float) -> float | None:
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    if len(data) == 1:
        return float(data[0])
    pos = (len(data) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    frac = pos - lo
    return float(data[lo] * (1 - frac) + data[hi] * frac)


def _mean(values: Iterable[float | None]) -> float | None:
    data = [v for v in values if v is not None]
    return sum(data) / len(data) if data else None


def _answered(row: dict) -> bool:
    return not (_as_bool(row.get("refused")) or _as_bool(row.get("refused_by_threshold")))


def _refused(row: dict) -> bool:
    return _as_bool(row.get("refused")) or _as_bool(row.get("refused_by_threshold"))


def _subgroup_metrics(rows: list[dict]) -> dict:
    answerable = [r for r in rows if _as_bool(r.get("answerable"))]
    unanswerable = [r for r in rows if not _as_bool(r.get("answerable"))]
    answered = [r for r in answerable if _answered(r)]
    refused_answerable = [r for r in answerable if _refused(r)]
    refused_unanswerable = [r for r in unanswerable if _refused(r)]
    cited = [r for r in answered if _as_bool(r.get("cita_correcta"))]
    return {
        "n_total": len(rows),
        "n_con_respuesta": len(answerable),
        "n_sin_respuesta": len(unanswerable),
        "n_respondidas": len(answered),
        "n_rechazadas": len(rows) - len(answered),
        "n_rechazo_correcto": len(refused_unanswerable),
        "n_rechazo_indebido": len(refused_answerable),
        "n_cita_correcta": len(cited),
        "rechazo_correcto": len(refused_unanswerable) / len(unanswerable) if unanswerable else None,
        "rechazo_indebido": len(refused_answerable) / len(answerable) if answerable else None,
        "cita_correcta_respondidas": len(cited) / len(answered) if answered else None,
        "cita_correcta_global": len(cited) / len(answerable) if answerable else None,
        "alucinacion": (
            (len(unanswerable) - len(refused_unanswerable)) / len(unanswerable)
            if unanswerable else None
        ),
    }


def generation_metrics(
    rows: list[dict],
    system: str | None = None,
    quality_rows: list[dict] | None = None,
    vram_pico_mb: float | None = None,
) -> dict:
    if system:
        rows = [r for r in rows if r.get("system") == system]
    quality_rows = quality_rows or []
    if system:
        quality_rows = [q for q in quality_rows if q.get("system") == system]

    base = _subgroup_metrics(rows)
    latencies = []
    top_scores = []
    question_words = []
    answer_words = []
    prompt_tokens = []
    new_tokens = []
    for row in rows:
        retrieval_s = _as_float(row.get("retrieval_s"))
        generation_s = _as_float(row.get("generation_s"))
        if retrieval_s is not None and generation_s is not None:
            latencies.append((retrieval_s + generation_s) * 1000)
        score = _as_float(row.get("top_score"))
        if score is not None:
            top_scores.append(score)
        question = row.get("question") or ""
        question_words.append(len(question.split()))
        if _answered(row):
            answer_words.append(len((row.get("output") or "").split()))
        prompt = _as_float(row.get("prompt_tokens"))
        if prompt is not None:
            prompt_tokens.append(prompt)
        new = _as_float(row.get("new_tokens"))
        if new is not None:
            new_tokens.append(new)

    quality = {}
    if quality_rows:
        by_id = {q.get("qa_id"): q for q in quality_rows}
        pairs = [(r, by_id.get(r.get("qa_id"))) for r in rows if _as_bool(r.get("answerable"))]
        pairs = [(r, q) for r, q in pairs if q is not None]
        quality = {
            "n_calidad": len(pairs),
            "rougeL": _mean(_as_float(q.get("rougeL")) for _, q in pairs),
            "bertscore": _mean(_as_float(q.get("bertscore")) for _, q in pairs),
            "fidelidad": _mean(_as_float(q.get("fidelidad")) for _, q in pairs),
            "respaldada": _mean(
                1.0 if _as_bool(q.get("respaldada")) else 0.0 for _, q in pairs
            ),
        }

    by_norm = defaultdict(list)
    by_style = defaultdict(list)
    for row in rows:
        by_norm[row.get("norm_id") or "sin_norma"].append(row)
        by_style[row.get("style") or "sin_estilo"].append(row)

    return {
        **base,
        "n": len(rows),
        "latencia_total_p50_ms": quantile(latencies, 0.50),
        "latencia_total_p95_ms": quantile(latencies, 0.95),
        "top_score_media": _mean(top_scores),
        "top_score_p50": quantile(top_scores, 0.50),
        "longitud_pregunta_media": _mean(question_words),
        "longitud_respuesta_media": _mean(answer_words),
        "tokens_prompt_media": _mean(prompt_tokens),
        "tokens_new_media": _mean(new_tokens),
        "vram_pico_mb": vram_pico_mb,
        **quality,
        "por_norma": {
            key: _subgroup_metrics(group) for key, group in sorted(by_norm.items())
        },
        "por_estilo": {
            key: _subgroup_metrics(group) for key, group in sorted(by_style.items())
        },
    }


def retrieval_metrics(rows: list[dict], retriever: str | None = None) -> dict:
    if retriever:
        rows = [r for r in rows if r.get("retriever") == retriever]
    if rows and "answerable" in rows[0]:
        rows = [r for r in rows if _as_bool(r.get("answerable"))]
    n = len(rows)
    result = {"recuperador": retriever, "n": n}
    for k in (1, 3, 5, 10):
        key = f"hit@{k}"
        result[f"recall@{k}"] = (
            sum(1 for r in rows if _as_bool(r.get(key))) / n if n else None
        )
    result["MRR"] = _mean(_as_float(r.get("rr")) for r in rows)
    by_style = defaultdict(list)
    for row in rows:
        by_style[row.get("style") or "sin_estilo"].append(row)
    result["por_estilo"] = {}
    for style, group in sorted(by_style.items()):
        m = len(group)
        result["por_estilo"][style] = {
            "n": m,
            "recall@1": sum(1 for r in group if _as_bool(r.get("hit@1"))) / m,
            "recall@3": sum(1 for r in group if _as_bool(r.get("hit@3"))) / m,
            "recall@5": sum(1 for r in group if _as_bool(r.get("hit@5"))) / m,
            "recall@10": sum(1 for r in group if _as_bool(r.get("hit@10"))) / m,
            "MRR": _mean(_as_float(r.get("rr")) for r in group),
        }
    return result


def _threshold_state(value: float | None, threshold: float, direction: str, margin: float = 0.05) -> str:
    if value is None:
        return "sin_dato"
    if direction == "min":
        if value < threshold * (1 - margin):
            return "fail"
        if value < threshold:
            return "warn"
        return "ok"
    if value > threshold * (1 + margin):
        return "fail"
    if value > threshold:
        return "warn"
    return "ok"


def evaluate_thresholds(metrics: dict, cfg: dict) -> list[dict]:
    u = cfg["umbrales"]
    checks = [
        ("recall@5", "recall@5", "recuperacion", "min", u["recall_at_5_min"]),
        ("MRR", "MRR", "recuperacion", "min", u["mrr_min"]),
        ("rechazo_correcto", "rechazo_correcto", "seguridad", "min", u["rechazo_correcto_min"]),
        ("rechazo_indebido", "rechazo_indebido", "seguridad", "max", u["rechazo_indebido_max"]),
        ("cita_correcta_global", "cita_correcta_global", "calidad", "min", u["cita_correcta_global_min"]),
        ("fidelidad", "fidelidad", "calidad", "min", u["fidelidad_min"]),
        ("latencia_total_p95_ms", "latencia_p95_ms", "costo", "max", u["latencia_p95_max_ms"]),
        ("vram_pico_mb", "vram_pico_mb", "costo", "max", u["vram_max_mb"]),
        ("alucinacion", "alucinacion", "seguridad", "max", u["alucinacion_max"]),
    ]
    rows = []
    for key, label, category, direction, threshold in checks:
        value = metrics.get(key)
        rows.append(
            {
                "metrica": label,
                "categoria": category,
                "valor": value,
                "umbral": threshold,
                "direccion": direction,
                "estado": _threshold_state(value, threshold, direction),
            }
        )
    return rows


def overall_status(threshold_rows: list[dict], alerts: list[dict] | None = None) -> str:
    states = [r["estado"] for r in threshold_rows]
    if "fail" in states:
        return "critico"
    if "warn" in states:
        return "advertencia"
    if alerts and any(a.get("severidad") == "critical" for a in alerts):
        return "critico"
    if alerts and any(a.get("severidad") == "warning" for a in alerts):
        return "advertencia"
    return "ok"


def subgroup_alerts(metrics: dict, cfg: dict) -> list[dict]:
    u = cfg["umbrales"]
    rows = []
    minimum = u.get("minimo_preguntas_norma", 10)
    for norm, values in metrics.get("por_norma", {}).items():
        n = values.get("n_con_respuesta", 0)
        citation = values.get("cita_correcta_global")
        if n >= minimum and citation is not None and citation < u.get("cita_por_norma_min", 0.5):
            rows.append(
                {
                    "norma": norm,
                    "n": n,
                    "cita_correcta_global": citation,
                    "umbral": u.get("cita_por_norma_min", 0.5),
                }
            )
    return rows
