"""Comprueba si el corpus local o remoto cambio respecto del manifiesto de la Fase 2."""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from monitoring.config import load_config, resolve_path  # noqa: E402
from monitoring.freshness import freshness_report  # noqa: E402
from monitoring.io_utils import write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frescura e integridad del corpus (Fase 6)")
    parser.add_argument("--config", help="Ruta a monitoring.yaml")
    parser.add_argument("--out", help="Carpeta de salida (por defecto results/)")
    parser.add_argument("--today", help="Fecha de evaluacion en formato YYYY-MM-DD")
    parser.add_argument("--local", action="store_true", help="No consultar la fuente remota")
    return parser.parse_args()


def render_markdown(report: dict) -> str:
    rows = "\n".join(
        f"| {r['id']} | `{r['archivo']}` | {r['coincide']} | {r['detalle']} |"
        for r in report["hashes"]
    )
    remote = ""
    if report.get("remoto"):
        remote_rows = "\n".join(
            f"| {r['id']} | {r['coincide']} | {r['detalle']} |"
            for r in report["remoto"]
        )
        remote = f"""
## Fuente remota

| Norma | Coincide | Detalle |
|---|---|---|
{remote_rows}
"""
    return f"""# Frescura e integridad del corpus

**Fecha de corte:** {report['fecha_corte']}  
**Fecha de evaluacion:** {report['fecha_evaluacion']}  
**Dias desde el corte:** {report['dias_desde_corte']}  
**Estado de antiguedad:** `{report['estado_antiguedad']}`  
**Estado de integridad:** `{report['estado_integridad']}`  
**Estado global:** `{report['estado_global']}`  
**Normas / articulos / chunks:** {report['total_normas']} / {report['articulos']} / {report['chunks']}  
**Hashes locales coinciden:** {report['hashes_locales_ok']}

## Hashes locales

| Norma | Archivo | Coincide | Detalle |
|---|---|---|---|
{rows}
{remote}
> {report['nota']}
"""


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    today = date.fromisoformat(args.today) if args.today else date.today()
    report = freshness_report(cfg, today=today, check_remote=not args.local)
    out_dir = resolve_path(args.out) if args.out else cfg["_paths"]["salida"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "corpus_freshness.json", report)
    (out_dir / "corpus_freshness.md").write_text(render_markdown(report), encoding="utf-8")

    print(f"Estado de frescura: {report['estado_global']}")
    print(f"Antiguedad: {report['dias_desde_corte']} dias (corte {report['fecha_corte']})")
    print(f"Hashes locales OK: {report['hashes_locales_ok']}")
    if report["verificacion_remota"]:
        print(f"Hashes remotos OK: {report['hashes_remotos_ok']}")
    print(f"Escrito: {out_dir / 'corpus_freshness.json'}")
    print(f"Escrito: {out_dir / 'corpus_freshness.md'}")
    return 0 if report["estado_global"] != "critico" else 1


if __name__ == "__main__":
    raise SystemExit(main())
