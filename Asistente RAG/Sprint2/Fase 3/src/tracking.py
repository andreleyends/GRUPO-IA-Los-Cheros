"""Registro de experimentos: results/runs.jsonl siempre; MLflow si está activado e instalado."""
from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path


def log_run(cfg: dict, name: str, params: dict, metrics: dict) -> None:
    record = {"run": name, "fecha": dt.datetime.now().isoformat(timespec="seconds"),
              "seed": cfg["seed"], "python": platform.python_version(), "params": params, "metrics": metrics}
    path = Path(cfg["_resolved"]["results_dir"]) / "runs.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    if cfg.get("tracking", {}).get("mlflow"):
        try:
            import mlflow

            mlflow.set_experiment("rag-normativa-fase3")
            with mlflow.start_run(run_name=name):
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        except ImportError:
            print("[AVISO] tracking.mlflow=true pero mlflow no está instalado; solo se escribió runs.jsonl")
