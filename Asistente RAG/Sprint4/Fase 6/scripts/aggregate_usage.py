"""Agrega contadores diarios de uso y compara la tasa de rechazo con la referencia."""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from monitoring.config import load_config, resolve_path  # noqa: E402
from monitoring.io_utils import write_json  # noqa: E402
from monitoring.usage import aggregate_usage, read_usage_csv, render_markdown  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uso real agregado (Fase 6)")
    parser.add_argument("--config", help="Ruta a monitoring.yaml")
    parser.add_argument("--out", help="Carpeta de salida (por defecto results/)")
    parser.add_argument("--today", help="Fecha de corte en formato YYYY-MM-DD")
    parser.add_argument("--strict", action="store_true", help="Salir con codigo 1 si el estado es critico")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(args.config)
    use_cfg = cfg.get("monitoreo_uso", {})
    out_dir = resolve_path(args.out) if args.out else cfg["_paths"]["salida"]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.fromisoformat(args.today) if args.today else None
    path = cfg["_paths"]["uso_diario"]

    def relative(value: Path) -> str:
        return Path(value).relative_to(BASE_DIR).as_posix()

    if not path.exists():
        report = {
            "estado": "sin_datos",
            "mensaje": (
                f"No existe {relative(path)}. Copiar "
                f"{cfg['_paths']['plantilla_uso'].name} y completar solo contadores agregados."
            ),
            "archivo": relative(path),
            "plantilla": relative(cfg["_paths"]["plantilla_uso"]),
            "privacidad": "No se guarda texto de consultas ni datos personales.",
        }
    else:
        rows, headers = read_usage_csv(path)
        report = aggregate_usage(
            rows,
            window_days=use_cfg.get("ventana_dias", 7),
            baseline_refusal=use_cfg.get("tasa_rechazo_referencia", 0.1481),
            max_delta_pp=use_cfg.get("max_delta_pp", 5.0),
            today=today,
        )
        report["archivo"] = relative(path)
        report["columnas"] = headers

    write_json(out_dir / "usage_summary.json", report)
    (out_dir / "usage_summary.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"Estado de uso: {report['estado']}")
    print(f"Escrito: {out_dir / 'usage_summary.json'}")
    print(f"Escrito: {out_dir / 'usage_summary.md'}")
    return 1 if args.strict and report["estado"] == "critico" else 0


if __name__ == "__main__":
    raise SystemExit(main())
