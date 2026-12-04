"""Carga de la configuración de la Fase 3 y fijación de semillas."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

FASE3_DIR = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """Lee config/fase3.yaml y resuelve las rutas a absolutas en cfg['_resolved']."""
    path = Path(path) if path else FASE3_DIR / "config" / "fase3.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg["paths"]
    fase2 = (FASE3_DIR / p["fase2_dir"]).resolve()
    cfg["_resolved"] = {
        "fase2_dir": fase2,
        "chunks": fase2 / p["chunks"],
        "splits_dir": fase2 / p["splits_dir"],
        "results_dir": FASE3_DIR / p["results_dir"],
        "index_dir": FASE3_DIR / p["index_dir"],
        "models_dir": FASE3_DIR / p["models_dir"],
    }
    for key in ("results_dir", "index_dir"):
        cfg["_resolved"][key].mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int = 42) -> None:
    """Fija semillas de random, numpy y torch (si está instalado)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
