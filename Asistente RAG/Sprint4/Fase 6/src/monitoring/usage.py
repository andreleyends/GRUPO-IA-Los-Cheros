"""Agregacion de contadores diarios de uso sin guardar texto de consultas."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

CAMPOS_PERMITIDOS = [
    "fecha",
    "total_consultas",
    "rechazos",
    "respondidas",
    "latencia_p50_ms",
    "latencia_p95_ms",
    "top_score_p50",
    "norma_mas_consultada",
]


def validate_columns(headers: list[str]) -> None:
    extras = [h for h in headers if h not in CAMPOS_PERMITIDOS]
    if extras:
        raise ValueError(
            "El archivo de uso contiene campos no permitidos: "
            + ", ".join(extras)
            + ". No se debe guardar texto de consultas ni datos personales."
        )
    missing = [h for h in CAMPOS_PERMITIDOS if h not in headers]
    if missing:
        raise ValueError("Faltan campos obligatorios: " + ", ".join(missing))


def read_usage_csv(path: str | Path) -> tuple[list[dict], list[str]]:
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        validate_columns(headers)
        rows = list(reader)
    return rows, headers


def _as_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def aggregate_usage(
    rows: list[dict],
    window_days: int = 7,
    baseline_refusal: float = 0.1481,
    max_delta_pp: float = 5.0,
    today: date | None = None,
) -> dict:
    parsed = []
    for row in rows:
        try:
            day = date.fromisoformat(str(row.get("fecha", ""))[:10])
        except ValueError:
            continue
        parsed.append((day, row))
    if not parsed:
        return {
            "estado": "sin_datos",
            "mensaje": "No hay filas con fecha valida en el archivo de uso.",
            "n_dias": 0,
        }

    last_day = today or max(day for day, _ in parsed)
    start = last_day - timedelta(days=max(window_days - 1, 0))
    window = [(day, row) for day, row in parsed if start <= day <= last_day]
    if not window:
        return {
            "estado": "sin_datos",
            "mensaje": f"No hay contadores entre {start} y {last_day}.",
            "n_dias": 0,
            "desde": start.isoformat(),
            "hasta": last_day.isoformat(),
        }

    total = sum(_as_int(r.get("total_consultas")) for _, r in window)
    refused = sum(_as_int(r.get("rechazos")) for _, r in window)
    answered = sum(_as_int(r.get("respondidas")) for _, r in window)
    refusal_rate = refused / total if total else None
    delta_pp = (
        (refusal_rate - baseline_refusal) * 100
        if refusal_rate is not None
        else None
    )

    if delta_pp is None:
        status = "sin_datos"
    elif abs(delta_pp) <= max_delta_pp:
        status = "ok"
    elif abs(delta_pp) <= 2 * max_delta_pp:
        status = "advertencia"
    else:
        status = "critico"

    p50_values = [v for v in (_as_float(r.get("latencia_p50_ms")) for _, r in window) if v is not None]
    p95_values = [v for v in (_as_float(r.get("latencia_p95_ms")) for _, r in window) if v is not None]
    score_values = [v for v in (_as_float(r.get("top_score_p50")) for _, r in window) if v is not None]
    norms = Counter(
        r.get("norma_mas_consultada")
        for _, r in window
        if r.get("norma_mas_consultada")
    )

    return {
        "estado": status,
        "desde": start.isoformat(),
        "hasta": last_day.isoformat(),
        "ventana_dias": window_days,
        "n_dias": len(window),
        "total_consultas": total,
        "rechazos": refused,
        "respondidas": answered,
        "tasa_rechazo": refusal_rate,
        "tasa_rechazo_referencia": baseline_refusal,
        "delta_pp": delta_pp,
        "max_delta_pp": max_delta_pp,
        "latencia_p50_media_ms": sum(p50_values) / len(p50_values) if p50_values else None,
        "latencia_p95_max_ms": max(p95_values) if p95_values else None,
        "top_score_p50_media": sum(score_values) / len(score_values) if score_values else None,
        "norma_mas_frecuente": norms.most_common(1)[0][0] if norms else None,
        "privacidad": "Solo contadores agregados; no se guarda texto de consultas ni datos personales.",
    }


def _fmt(value, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_markdown(report: dict) -> str:
    if report.get("estado") == "sin_datos":
        return f"""# Uso real agregado

**Estado:** `sin_datos`  
**Mensaje:** {report.get('mensaje')}

> El archivo de uso debe tener solo estos campos: {', '.join(CAMPOS_PERMITIDOS)}.
> No se debe guardar el texto de las consultas ni datos personales (Ley N.o 29733).
"""
    rate = report.get("tasa_rechazo")
    delta = report.get("delta_pp")
    return f"""# Uso real agregado

**Estado:** `{report['estado']}`  
**Ventana:** {report['desde']} a {report['hasta']} ({report['n_dias']} dias)  
**Consultas:** {report['total_consultas']}  
**Rechazos / respondidas:** {report['rechazos']} / {report['respondidas']}  
**Tasa de rechazo:** {_fmt(rate * 100 if rate is not None else None, 1)} % (referencia {report['tasa_rechazo_referencia'] * 100:.1f} %)  
**Diferencia:** {f'{delta:+.1f}' if delta is not None else '-'} pp (maximo permitido {report['max_delta_pp']:.1f} pp)  
**Latencia p50 media:** {_fmt(report.get('latencia_p50_media_ms'))} ms  
**Latencia p95 maxima:** {_fmt(report.get('latencia_p95_max_ms'))} ms  
**Top score p50 medio:** {_fmt(report.get('top_score_p50_media'), 4)}  
**Norma mas frecuente:** {report.get('norma_mas_frecuente')}

> {report['privacidad']}
"""
