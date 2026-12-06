"""Enlace con el código de la Fase 3 (Sprint 2): se reutiliza tal cual, sin copiarlo.

La Fase 4 NO toma decisiones nuevas: usa la configuración congelada (config/final_sprint2.yaml)
y el umbral τ calibrado en validación (results/thresholds_val.json de la Fase 3).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FASE4_DIR = Path(__file__).resolve().parents[1]
FASE3_DIR = FASE4_DIR.parents[1] / "Sprint2" / "Fase 3"
sys.path.insert(0, str(FASE3_DIR))
sys.path.insert(0, str(FASE3_DIR / "scripts"))

import yaml  # noqa: E402

from src.config import load_config, set_seed  # noqa: E402
from src.data import load_split  # noqa: E402

FINAL = yaml.safe_load((FASE3_DIR / "config" / "final_sprint2.yaml").read_text(encoding="utf-8"))
THRESHOLDS_VAL = json.loads((FASE3_DIR / "results" / "thresholds_val.json").read_text(encoding="utf-8"))


def setup(out: str | None = None) -> dict:
    """Config de la Fase 3 con los resultados redirigidos a Fase 4/results (o a --out)."""
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    set_seed(cfg["seed"])
    res = Path(out) if out else FASE4_DIR / "results"
    res.mkdir(parents=True, exist_ok=True)
    cfg["_resolved"]["results_dir"] = res
    # La config de trabajo debe coincidir con la congelada: si no, la evaluación no sería la del Sprint 2.
    assert cfg["experiments"]["retriever_for_rag"] == FINAL["recuperador"]["nombre"]
    assert cfg["generation"]["context_k"] == FINAL["recuperador"]["k_contexto"]
    assert cfg["generation"]["models"]["qwen"] == FINAL["generador"]["modelo"]
    assert abs(THRESHOLDS_VAL["dense"]["tau"] - FINAL["umbral_rechazo"]["tau"]) < 1e-9
    return cfg


def load_eval_split(cfg: dict, split: str) -> list[dict]:
    """Fase 4: aquí sí se abre el conjunto de prueba (allow_test=True). 'val' sirve para ensayos."""
    return load_split(cfg, split, allow_test=(split == "test"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
