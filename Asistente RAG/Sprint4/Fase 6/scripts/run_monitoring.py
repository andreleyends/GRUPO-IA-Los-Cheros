"""Ejecuta la foto de monitoreo de la Fase 6 y escribe el reporte."""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from monitoring.alerts import build_alerts, status_from_alerts  # noqa: E402
from monitoring.config import load_config, resolve_path  # noqa: E402
from monitoring.drift import distribution_drift, performance_drift  # noqa: E402
from monitoring.freshness import freshness_report  # noqa: E402
from monitoring.io_utils import read_json, read_jsonl  # noqa: E402
from monitoring.metrics import (  # noqa: E402
    evaluate_thresholds,
    generation_metrics,
    retrieval_metrics,
    subgroup_alerts,
)
from monitoring.report import build_report, write_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitoreo Fase 6: referencia vs foto actual")
    parser.add_argument("--config", help="Ruta a monitoring.yaml")
    parser.add_argument("--out", help="Carpeta de salida (por defecto results/)")
    parser.add_argument("--today", help="Fecha de evaluacion en formato YYYY-MM-DD")
    parser.add_argument("--remote", action="store_true", help="Comprobar tambien los hashes remotos")
    parser.add_argument("--no-figures", action="store_true", help="No generar figuras")
    parser.add_argument("--strict", action="store_true", help="Salir con codigo 1 si hay alerta critica")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    paths = cfg["_paths"]

    reference_rows = [
        r for r in read_jsonl(paths["referencia_generacion"])
        if r.get("system") == cfg["sistema_final"]
    ]
    current_rows = [
        r for r in read_jsonl(paths["actual_generacion"])
        if r.get("system") == cfg["sistema_final"]
    ]
    quality_rows = read_jsonl(paths["actual_calidad"])
    reference_retrieval_rows = read_jsonl(paths["referencia_recuperacion"])
    current_retrieval_rows = read_jsonl(paths["actual_recuperacion"])

    if not reference_rows or not current_rows:
        raise SystemExit(
            "No se encontraron las respuestas del sistema final. "
            f"Revisar {paths['referencia_generacion']} y {paths['actual_generacion']}."
        )

    meta = read_json(paths["actual_meta"]) if paths["actual_meta"].exists() else {}
    vram = meta.get(cfg["sistema_final"], {}).get("vram_pico_mb")

    reference_metrics = generation_metrics(reference_rows, system=cfg["sistema_final"])
    current_metrics = generation_metrics(
        current_rows,
        system=cfg["sistema_final"],
        quality_rows=quality_rows,
        vram_pico_mb=vram,
    )
    reference_retrieval = retrieval_metrics(reference_retrieval_rows, cfg["recuperador_final"])
    current_retrieval = retrieval_metrics(current_retrieval_rows, cfg["recuperador_final"])

    current_all = {**current_retrieval, **current_metrics}
    reference_all = {**reference_retrieval, **reference_metrics}

    threshold_rows = evaluate_thresholds(current_all, cfg)
    drift_rows = distribution_drift(reference_rows, current_rows, cfg)
    performance_rows = performance_drift(reference_all, current_all, cfg)
    today = date.fromisoformat(args.today) if args.today else date.today()
    freshness = freshness_report(cfg, today=today, check_remote=args.remote)

    current_subgroups = []
    for norm, values in current_metrics.get("por_norma", {}).items():
        if norm == "sin_norma":
            continue
        current_subgroups.append(
            {
                "norma": norm,
                "n": values.get("n_con_respuesta", 0),
                "cita_correcta_global": values.get("cita_correcta_global"),
                "rechazo_indebido": values.get("rechazo_indebido"),
                "rechazo_correcto": values.get("rechazo_correcto"),
            }
        )
    current_subgroups.sort(key=lambda r: (-r["n"], r["norma"]))

    alerts = build_alerts(
        threshold_rows,
        drift_rows,
        performance_rows,
        freshness,
        subgroup_alerts(current_metrics, cfg),
    )

    report = build_report(
        cfg,
        reference_all,
        current_all,
        reference_retrieval,
        current_retrieval,
        threshold_rows,
        drift_rows,
        performance_rows,
        freshness,
        alerts,
        current_subgroups,
        datetime.now().isoformat(timespec="seconds"),
    )
    report["estado_global"] = status_from_alerts(threshold_rows, alerts)

    out_dir = resolve_path(args.out) if args.out else paths["salida"]
    written = write_outputs(
        report,
        out_dir,
        reference_rows,
        current_rows,
        reference_retrieval,
        current_retrieval,
        make_figures=not args.no_figures,
    )

    print(f"Estado global: {report['estado_global']}")
    print(
        f"Referencia: {len(reference_rows)} respuestas | Actual: {len(current_rows)} respuestas | "
        f"Alertas: {len(alerts)}"
    )
    print("Archivos escritos:")
    for path in written:
        print(f"  - {path}")
    return 1 if args.strict and report["estado_global"] == "critico" else 0


if __name__ == "__main__":
    raise SystemExit(main())
