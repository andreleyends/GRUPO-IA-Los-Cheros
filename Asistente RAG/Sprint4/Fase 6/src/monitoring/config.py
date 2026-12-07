"""Carga de la configuracion de monitoreo y resolucion de rutas."""
from __future__ import annotations

from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = BASE_DIR / "config" / "monitoring.yaml"


def resolve_path(value: str | Path, base: Path = BASE_DIR) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = resolve_path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path)
    cfg["_base_dir"] = str(BASE_DIR)
    cfg["_paths"] = {
        key: resolve_path(value)
        for key, value in cfg.get("rutas", {}).items()
    }
    return cfg
