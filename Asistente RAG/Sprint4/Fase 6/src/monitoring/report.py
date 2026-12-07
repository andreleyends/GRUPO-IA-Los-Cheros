"""Generacion del reporte de monitoreo en JSON, CSV, Markdown y figuras."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .drift import feature_values
from .io_utils import write_csv, write_json
from .metrics import _as_bool


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "si" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value, digits: int = 1) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.{digits}f} %"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join("-" if cell is None else str(cell) for cell in row) + " |")
    return "\n".join(lines)


METRIC_KEYS = {
    "recall@5": "recall@5",
    "MRR": "MRR",
    "rechazo_correcto": "rechazo_correcto",
    "rechazo_indebido": "rechazo_indebido",
    "cita_correcta_global": "cita_correcta_global",
    "fidelidad": "fidelidad",
    "latencia_p95_ms": "latencia_total_p95_ms",
    "vram_pico_mb": "vram_pico_mb",
    "alucinacion": "alucinacion",
}

PERCENT_METRICS = {
    "recall@5",
    "MRR",
    "rechazo_correcto",
    "rechazo_indebido",
    "cita_correcta_global",
    "fidelidad",
    "alucinacion",
}


def _metric_value(metrics: dict, label: str) -> float | None:
    return metrics.get(METRIC_KEYS.get(label, label))


def build_report(
    cfg: dict,
    reference_metrics: dict,
    current_metrics: dict,
    reference_retrieval: dict,
    current_retrieval: dict,
    threshold_rows: list[dict],
    drift_rows: list[dict],
    performance_rows: list[dict],
    freshness: dict,
    alerts: list[dict],
    subgroup_rows: list[dict],
    execution_date: str,
) -> dict:
    severity = Counter(a["severidad"] for a in alerts)
    status = "critico" if severity["critical"] else ("advertencia" if severity["warning"] else "ok")
    return {
        "meta": {
            "fase": "Fase 6 - Monitoreo y mantenimiento (CRISP-ML(Q))",
            "fecha_ejecucion": execution_date,
            "referencia": "validacion (Fase 3)",
            "actual": "prueba (Fase 4)",
            "sistema": cfg["sistema_final"],
            "recuperador": cfg["recuperador_final"],
            "umbral_rechazo": cfg["umbral_rechazo"],
            "n_referencia": reference_metrics.get("n"),
            "n_actual": current_metrics.get("n"),
            "config": Path(cfg["_config_path"]).relative_to(Path(cfg["_base_dir"])).as_posix(),
        },
        "estado_global": status,
        "resumen": {
            "alertas": len(alerts),
            "criticas": severity["critical"],
            "advertencias": severity["warning"],
            "metricas_fuera_de_umbral": sum(1 for r in threshold_rows if r["estado"] == "fail"),
            "metricas_en_aviso": sum(1 for r in threshold_rows if r["estado"] == "warn"),
        },
        "metricas": {
            "referencia": reference_metrics,
            "actual": current_metrics,
            "umbrales": threshold_rows,
            "desempeno": performance_rows,
        },
        "recuperacion": {
            "referencia": reference_retrieval,
            "actual": current_retrieval,
        },
        "deriva": drift_rows,
        "frescura": freshness,
        "alertas": alerts,
        "subgrupos": subgroup_rows,
        "limitaciones": [
            "La referencia es validacion y la foto actual es prueba: la deriva es una senal de cambio poblacional, no una serie temporal de produccion.",
            "No hay registro de consultas reales porque la demo no guarda preguntas (Ley 29733). El plan define como habilitar solo contadores agregados.",
            "La calidad de referencia (ROUGE-L, BERTScore, fidelidad) no se calculo en validacion; la comparacion de calidad usa el umbral operativo y la foto de prueba.",
            "La revision manual de alucinaciones con muestra sigue pendiente; el monitoreo automatico no sustituye esa revision.",
            "La comprobacion remota del corpus esta desactivada por defecto; se activa con --remote antes de una actualizacion.",
        ],
    }


def _threshold_table(report: dict) -> str:
    ref = report["metricas"]["referencia"]
    cur = report["metricas"]["actual"]
    rows = []
    for row in report["metricas"]["umbrales"]:
        label = row["metrica"]
        ref_value = _metric_value(ref, label)
        cur_value = _metric_value(cur, label)
        if label in PERCENT_METRICS:
            ref_text, cur_text = _pct(ref_value), _pct(cur_value)
            delta = (cur_value - ref_value) * 100 if ref_value is not None and cur_value is not None else None
            delta_text = f"{delta:+.1f} pp" if delta is not None else "-"
            threshold_text = _pct(row["umbral"])
        elif label in {"latencia_p95_ms", "vram_pico_mb"}:
            unit = "ms" if label == "latencia_p95_ms" else "MB"
            ref_text = f"{ref_value:.0f} {unit}" if ref_value is not None else "-"
            cur_text = f"{cur_value:.0f} {unit}" if cur_value is not None else "-"
            delta = cur_value - ref_value if ref_value is not None and cur_value is not None else None
            delta_text = f"{delta:+.0f} {unit}" if delta is not None else "-"
            threshold_text = f"{row['umbral']:.0f} {unit}"
        else:
            ref_text, cur_text = _fmt(ref_value), _fmt(cur_value)
            delta_text = "-"
            threshold_text = _fmt(row["umbral"])
        rows.append(
            [
                label,
                row["categoria"],
                ref_text,
                cur_text,
                delta_text,
                f"{row['direccion']} {threshold_text}",
                row["estado"],
            ]
        )
    return _table(
        ["Metrica", "Categoria", "Referencia", "Actual", "Cambio", "Umbral", "Estado"],
        rows,
    )


def _drift_table(report: dict) -> str:
    rows = []
    for row in report["deriva"]:
        if row["metrica"] == "PSI":
            value = _fmt(row["valor"], 3)
        elif row["metrica"] == "TVD":
            value = _fmt(row["valor"], 3)
        else:
            value = f"{row['valor']:+.1f} pp" if row["valor"] is not None else "-"
        rows.append(
            [
                row["caracteristica"],
                row["tipo"],
                row["metrica"],
                value,
                f"{row['n_referencia']}/{row['n_actual']}",
                row["nivel"],
            ]
        )
    return _table(
        ["Caracteristica", "Tipo", "Metrica", "Valor", "n ref/actual", "Nivel"],
        rows,
    )


def _performance_table(report: dict) -> str:
    rows = []
    for row in report["metricas"]["desempeno"]:
        delta = row.get("delta_pp")
        delta_text = f"{delta:+.1f}" if delta is not None else "-"
        rows.append(
            [
                row["metrica"],
                row["categoria"],
                _fmt(row.get("referencia")),
                _fmt(row.get("actual")),
                delta_text,
                row["nivel"],
            ]
        )
    return _table(
        ["Metrica", "Categoria", "Referencia", "Actual", "Delta", "Nivel"],
        rows,
    )


def _freshness_table(report: dict) -> str:
    f = report["frescura"]
    return _table(
        ["Campo", "Valor"],
        [
            ["Fecha de corte", _fmt(f.get("fecha_corte"))],
            ["Dias desde el corte", _fmt(f.get("dias_desde_corte"))],
            ["Estado de antiguedad", f.get("estado_antiguedad")],
            ["Hashes locales coinciden", _fmt(f.get("hashes_locales_ok"))],
            ["Normas / articulos / chunks", f"{f.get('total_normas')} / {f.get('articulos')} / {f.get('chunks')}"],
            ["Verificacion remota", _fmt(f.get("verificacion_remota"))],
            ["Estado de integridad", f.get("estado_integridad")],
            ["Estado global de datos", f.get("estado_global")],
        ],
    )


def _alerts_table(report: dict) -> str:
    if not report["alertas"]:
        return "Sin alertas: todas las metricas y la frescura estan dentro de lo esperado."
    rows = [
        [
            a["codigo"],
            a["severidad"],
            a["categoria"],
            _fmt(a["observado"]),
            _fmt(a["umbral"]),
            a["mensaje"],
        ]
        for a in report["alertas"]
    ]
    return _table(["Codigo", "Severidad", "Categoria", "Observado", "Umbral", "Mensaje"], rows)


def _subgroup_table(report: dict) -> str:
    rows = []
    for row in report["subgrupos"]:
        rows.append(
            [
                row["norma"],
                str(row["n"]),
                _pct(row["cita_correcta_global"]),
                _pct(row["rechazo_indebido"]),
                _pct(row["rechazo_correcto"]),
            ]
        )
    return _table(
        ["Norma", "n con respuesta", "Cita correcta global", "Rechazo indebido", "Rechazo correcto"],
        rows,
    )


def render_markdown(report: dict) -> str:
    meta = report["meta"]
    res = report["resumen"]
    status = report["estado_global"]
    actions = []
    for alert in report["alertas"]:
        if alert["accion"] not in actions:
            actions.append(alert["accion"])
    if not actions:
        actions.append("Mantener el monitoreo programado y repetir la foto en el siguiente ciclo.")
    actions_md = "\n".join(f"- {a}" for a in actions)
    limitations_md = "\n".join(f"- {x}" for x in report["limitaciones"])

    return f"""# Fase 6 - Monitoreo y mantenimiento (CRISP-ML(Q))

**Estado global:** `{status}`  
**Fecha de ejecucion:** {meta['fecha_ejecucion']}  
**Sistema:** `{meta['sistema']}` + `{meta['recuperador']}` + tau = {meta['umbral_rechazo']:.6f}  
**Referencia:** {meta['referencia']} (n = {meta['n_referencia']})  
**Actual:** {meta['actual']} (n = {meta['n_actual']})  
**Alertas:** {res['alertas']} ({res['criticas']} criticas, {res['advertencias']} advertencias)

> Este reporte no reentrena ni recalibra el sistema. Solo compara una foto actual contra la referencia
> congelada y contra los umbrales operativos. Cualquier cambio de modelo, corpus o tau se hace en un
> ciclo de mantenimiento y se vuelve a evaluar en validacion.

## 1. Resumen ejecutivo

- Umbrales fuera de rango: **{res['metricas_fuera_de_umbral']}**; en aviso: **{res['metricas_en_aviso']}**.
- Deriva: se vigilan puntajes, largo de pregunta/respuesta, estilo, norma y tasa de rechazo.
- Frescura del corpus: **{report['frescura'].get('estado_global')}**; hashes locales coinciden: **{_fmt(report['frescura'].get('hashes_locales_ok'))}**.
- La revision manual de alucinaciones sigue siendo necesaria; el reporte automatico es una senal, no un dictamen.

## 2. Metricas frente a umbrales

{_threshold_table(report)}

## 3. Deriva referencia -> actual

{_drift_table(report)}

## 4. Desempeno frente a la referencia

{_performance_table(report)}

## 5. Frescura e integridad del corpus

{_freshness_table(report)}

## 6. Alertas

{_alerts_table(report)}

## 7. Subgrupos por norma (foto actual)

{_subgroup_table(report)}

## 8. Acciones recomendadas

{actions_md}

## 9. Limitaciones

{limitations_md}

## 10. Archivos generados

- `monitoring_report.json`: reporte completo y trazable.
- `metrics_current.csv`: metricas actuales, referencia, umbral y estado.
- `drift_reference_vs_current.csv`: PSI/TVD y diferencia de rechazo.
- `performance_drift.csv`: cambios de desempeno en puntos porcentuales.
- `corpus_freshness.csv`: hash por norma.
- `subgroup_norms.csv`: cita y rechazo por norma.
- `alerts.csv`: alertas priorizadas.
- `figures/`: distribuciones y tasas para revision visual.
"""


def write_outputs(
    report: dict,
    out_dir: Path,
    reference_rows: list[dict],
    current_rows: list[dict],
    reference_retrieval: dict,
    current_retrieval: dict,
    make_figures: bool = True,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    write_json(out_dir / "monitoring_report.json", report)
    written.append(out_dir / "monitoring_report.json")

    metric_rows = []
    ref = report["metricas"]["referencia"]
    cur = report["metricas"]["actual"]
    for row in report["metricas"]["umbrales"]:
        label = row["metrica"]
        ref_value = _metric_value(ref, label)
        cur_value = _metric_value(cur, label)
        has_both = ref_value is not None and cur_value is not None
        if label in PERCENT_METRICS:
            delta = (cur_value - ref_value) * 100 if has_both else None
            unit = "pp"
        elif label == "latencia_p95_ms":
            delta = cur_value - ref_value if has_both else None
            unit = "ms"
        elif label == "vram_pico_mb":
            delta = cur_value - ref_value if has_both else None
            unit = "MB"
        else:
            delta = cur_value - ref_value if has_both else None
            unit = "valor"
        metric_rows.append(
            {
                "metrica": label,
                "categoria": row["categoria"],
                "referencia": ref_value,
                "actual": cur_value,
                "delta": delta,
                "unidad_delta": unit,
                "umbral": row["umbral"],
                "direccion": row["direccion"],
                "estado": row["estado"],
            }
        )
    write_csv(out_dir / "metrics_current.csv", metric_rows)
    written.append(out_dir / "metrics_current.csv")

    write_csv(out_dir / "drift_reference_vs_current.csv", report["deriva"])
    written.append(out_dir / "drift_reference_vs_current.csv")

    performance_rows = []
    for row in report["metricas"]["desempeno"]:
        delta = row.get("delta_pp")
        unit = "%" if row["metrica"] == "latencia_total_p95_ms" else "pp"
        performance_rows.append(
            {
                "metrica": row["metrica"],
                "categoria": row["categoria"],
                "referencia": row.get("referencia"),
                "actual": row.get("actual"),
                "delta": delta,
                "unidad_delta": unit if delta is not None else None,
                "nivel": row["nivel"],
            }
        )
    write_csv(out_dir / "performance_drift.csv", performance_rows)
    written.append(out_dir / "performance_drift.csv")

    freshness_rows = []
    for row in report["frescura"].get("hashes", []):
        freshness_rows.append(
            {
                "id": row.get("id"),
                "archivo": row.get("archivo"),
                "hash_manifiesto": row.get("hash_manifiesto"),
                "hash_local": row.get("hash_local"),
                "coincide": row.get("coincide"),
                "detalle": row.get("detalle"),
            }
        )
    write_csv(out_dir / "corpus_freshness.csv", freshness_rows)
    written.append(out_dir / "corpus_freshness.csv")

    write_csv(out_dir / "subgroup_norms.csv", report["subgrupos"])
    written.append(out_dir / "subgroup_norms.csv")

    alert_fields = ["codigo", "severidad", "categoria", "metrica", "observado", "umbral", "mensaje", "accion"]
    write_csv(out_dir / "alerts.csv", report["alertas"], fieldnames=alert_fields)
    written.append(out_dir / "alerts.csv")

    md_path = out_dir / "monitoring_report.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    written.append(md_path)

    if make_figures:
        written.extend(make_figures_for_report(report, reference_rows, current_rows, reference_retrieval, current_retrieval, out_dir / "figures"))
    return written


def make_figures_for_report(
    report: dict,
    reference_rows: list[dict],
    current_rows: list[dict],
    reference_retrieval: dict,
    current_retrieval: dict,
    figures_dir: Path,
) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = []

    ref_scores = feature_values(reference_rows, "top_score")
    cur_scores = feature_values(current_rows, "top_score")
    if ref_scores and cur_scores:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(ref_scores, bins=20, alpha=0.55, label="Validacion (referencia)", density=True)
        ax.hist(cur_scores, bins=20, alpha=0.55, label="Prueba (actual)", density=True)
        ax.set_xlabel("top_score del recuperador denso")
        ax.set_ylabel("Densidad")
        ax.set_title("Distribucion de puntajes de recuperacion")
        ax.legend()
        fig.tight_layout()
        path = figures_dir / "top_score_ref_vs_actual.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path)

    ref_refusal = sum(1 for r in reference_rows if _as_bool(r.get("refused")) or _as_bool(r.get("refused_by_threshold")))
    cur_refusal = sum(1 for r in current_rows if _as_bool(r.get("refused")) or _as_bool(r.get("refused_by_threshold")))
    ref_rate = ref_refusal / len(reference_rows) if reference_rows else 0
    cur_rate = cur_refusal / len(current_rows) if current_rows else 0
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Referencia", "Actual"], [ref_rate * 100, cur_rate * 100], color=["#7f8c8d", "#2e86c1"])
    ax.set_ylabel("Tasa de rechazo (%)")
    ax.set_title("Rechazo por umbral")
    ax.set_ylim(0, max(10, ref_rate * 100 * 1.3, cur_rate * 100 * 1.3))
    fig.tight_layout()
    path = figures_dir / "refusal_rate_ref_vs_actual.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    retrievers = ["recall@1", "recall@3", "recall@5", "recall@10", "MRR"]
    ref_values = [reference_retrieval.get(k) or 0 for k in retrievers]
    cur_values = [current_retrieval.get(k) or 0 for k in retrievers]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(retrievers))
    width = 0.38
    ax.bar([i - width / 2 for i in x], ref_values, width, label="Referencia", color="#7f8c8d")
    ax.bar([i + width / 2 for i in x], cur_values, width, label="Actual", color="#2e86c1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(retrievers)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor")
    ax.set_title("Recuperacion densa: referencia vs actual")
    ax.legend()
    fig.tight_layout()
    path = figures_dir / "retrieval_ref_vs_actual.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    return written
