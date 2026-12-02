"""Punto de entrada de la Fase 2.

Uso:
    python scripts/run_pipeline.py                # pipeline completo
    python scripts/run_pipeline.py --force-download
    python scripts/run_pipeline.py --qa-backend llm
    python scripts/run_pipeline.py --only N01,N07
    python scripts/run_pipeline.py --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de Ingeniería de Datos (Fase 2)")
    parser.add_argument("--force-download", action="store_true", help="Redescargar las normas")
    parser.add_argument("--qa-backend", choices=["template", "llm"], default="template")
    parser.add_argument("--seed", type=int, default=None, help="Semilla para partición/reproducibilidad")
    parser.add_argument("--only", type=str, default=None, help="IDs de norma separados por coma, p.ej. N01,N07")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    if args.seed is not None:
        settings.split["seed"] = args.seed
    only = [s.strip() for s in args.only.split(",")] if args.only else None

    run_pipeline(
        settings,
        force_download=args.force_download,
        qa_backend=args.qa_backend,
        only_norms=only,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
