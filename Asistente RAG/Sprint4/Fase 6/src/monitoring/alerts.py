"""Construccion de alertas a partir de umbrales, deriva, desempeno y frescura."""
from __future__ import annotations

from .metrics import overall_status

ACTION_BY_METRIC = {
    "recall@5": "Revisar el indice y el recuperador; recalibrar en validacion.",
    "MRR": "Revisar el ranking del recuperador y la indexacion.",
    "rechazo_correcto": "Revisar el umbral tau y los casos fuera del corpus.",
    "rechazo_indebido": "Revisar el umbral tau y la cobertura del corpus.",
    "cita_correcta_global": "Revisar el prompt de cita y los errores por norma.",
    "fidelidad": "Muestrear respuestas y verificar el juez NLI.",
    "latencia_p95_ms": "Revisar lote, cuantizacion y hardware.",
    "vram_pico_mb": "Revisar cuantizacion y tamano de contexto.",
    "alucinacion": "Revisar el umbral y las preguntas fuera del corpus.",
    "cita_correcta_por_norma": "Revisar la norma con peor cita y sus fragmentos.",
    "tasa_rechazo": "Revisar el umbral y la mezcla de consultas.",
    "top_score": "Comparar puntajes y recalibrar tau en validacion.",
    "longitud_pregunta_palabras": "Revisar la mezcla de consultas recibidas.",
    "longitud_respuesta_palabras": "Revisar la generacion y el largo de las respuestas.",
    "estilo": "Revisar la composicion de estilos de consulta.",
    "norma": "Revisar la composicion de normas consultadas.",
    "frescura": "Actualizar el corpus, reindexar y recalibrar tau.",
}


def _code(prefix: str, name: str) -> str:
    clean = "".join(ch if ch.isalnum() else "_" for ch in name.upper())
    return f"{prefix}_{clean}"


def build_alerts(
    threshold_rows: list[dict],
    drift_rows: list[dict],
    performance_rows: list[dict],
    freshness: dict,
    subgroup_rows: list[dict] | None = None,
) -> list[dict]:
    alerts = []
    for row in threshold_rows:
        if row["estado"] not in {"warn", "fail"}:
            continue
        severity = "critical" if row["estado"] == "fail" else "warning"
        alerts.append(
            {
                "codigo": _code("UMBRAL", row["metrica"]),
                "severidad": severity,
                "categoria": row["categoria"],
                "metrica": row["metrica"],
                "observado": row["valor"],
                "umbral": row["umbral"],
                "mensaje": (
                    f"{row['metrica']} = {row['valor']:.4f} fuera del umbral "
                    f"{row['umbral']:.4f} ({row['direccion']})."
                ),
                "accion": ACTION_BY_METRIC.get(row["metrica"], "Revisar la metrica."),
            }
        )

    for row in drift_rows:
        if row["nivel"] not in {"revisar", "accion"}:
            continue
        severity = "critical" if row["nivel"] == "accion" else "warning"
        if row["caracteristica"] in {"estilo", "norma"}:
            severity = "warning"
        alerts.append(
            {
                "codigo": _code("DERIVA", row["caracteristica"]),
                "severidad": severity,
                "categoria": "deriva",
                "metrica": row["caracteristica"],
                "observado": row["valor"],
                "umbral": row["metrica"],
                "mensaje": (
                    f"Deriva {row['metrica']} en {row['caracteristica']}: "
                    f"{row['valor']:.4f} ({row['nivel']})."
                ),
                "accion": ACTION_BY_METRIC.get(row["caracteristica"], "Revisar la deriva."),
            }
        )

    for row in performance_rows:
        if row["nivel"] not in {"revisar", "accion"}:
            continue
        severity = "critical" if row["nivel"] == "accion" else "warning"
        alerts.append(
            {
                "codigo": _code("DESEMPENO", row["metrica"]),
                "severidad": severity,
                "categoria": row["categoria"],
                "metrica": row["metrica"],
                "observado": row["delta_pp"],
                "umbral": row["nivel"],
                "mensaje": (
                    f"{row['metrica']} cambia {row['delta_pp']:+.2f} pp "
                    f"frente a la referencia ({row['nivel']})."
                ),
                "accion": ACTION_BY_METRIC.get(row["metrica"], "Reabrir la revision de calidad."),
            }
        )

    if freshness.get("estado_antiguedad") in {"advertencia", "critico"}:
        severity = "critical" if freshness["estado_antiguedad"] == "critico" else "warning"
        alerts.append(
            {
                "codigo": "FRESCURA_ANTIGUEDAD",
                "severidad": severity,
                "categoria": "datos",
                "metrica": "dias_desde_corte",
                "observado": freshness.get("dias_desde_corte"),
                "umbral": "max_dias",
                "mensaje": (
                    f"El corpus tiene {freshness.get('dias_desde_corte')} dias desde el corte "
                    f"{freshness.get('fecha_corte')}."
                ),
                "accion": ACTION_BY_METRIC["frescura"],
            }
        )
    if freshness.get("estado_integridad") == "critico":
        alerts.append(
            {
                "codigo": "FRESCURA_HASH",
                "severidad": "critical",
                "categoria": "datos",
                "metrica": "hash_corpus",
                "observado": False,
                "umbral": True,
                "mensaje": "Al menos un archivo del corpus no coincide con el hash del manifiesto.",
                "accion": "Repetir la adquisicion y la limpieza; no reindexar hasta resolver.",
            }
        )
    elif freshness.get("estado_integridad") == "advertencia":
        alerts.append(
            {
                "codigo": "FRESCURA_VERSION_REMOTA",
                "severidad": "warning",
                "categoria": "datos",
                "metrica": "hash_remoto",
                "observado": False,
                "umbral": True,
                "mensaje": "La fuente remota difiere del manifiesto: hay una version nueva.",
                "accion": ACTION_BY_METRIC["frescura"],
            }
        )

    for row in subgroup_rows or []:
        alerts.append(
            {
                "codigo": _code("NORMA", row["norma"]),
                "severidad": "warning",
                "categoria": "calidad",
                "metrica": "cita_correcta_por_norma",
                "observado": row["cita_correcta_global"],
                "umbral": row["umbral"],
                "mensaje": (
                    f"{row['norma']} tiene cita correcta global {row['cita_correcta_global']:.3f} "
                    f"con n={row['n']}."
                ),
                "accion": ACTION_BY_METRIC["cita_correcta_por_norma"],
            }
        )

    order = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda a: (order.get(a["severidad"], 9), a["codigo"]))
    return alerts


def status_from_alerts(threshold_rows: list[dict], alerts: list[dict]) -> str:
    return overall_status(threshold_rows, alerts)
