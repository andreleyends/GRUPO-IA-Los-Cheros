"""Carga de configuración y rutas del proyecto (Fase 2).

Toda la parametrización vive en ``config/norms.yaml`` para que el pipeline sea
reproducible y auditable (normas, chunking, QA y partición).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config" / "norms.yaml"


@dataclass
class Norm:
    id: str
    identifier: str
    title: str
    short_title: str
    rank: str
    source_tier: str
    publication_date: str
    file: str

    @property
    def legalize_url(self) -> str:
        """URL amigable del visor Legalize.pe (trazabilidad para el informe)."""
        slug = self.identifier.lower()
        return f"https://legalize-pe.vercel.app/laws/{slug}"


@dataclass
class Settings:
    base_dir: Path
    data_dir: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    figures_dir: Path
    splits_dir: Path
    chunks_by_split_dir: Path
    corpus: dict[str, Any]
    norms: list[Norm]
    chunking: dict[str, Any]
    qa: dict[str, Any]
    split: dict[str, Any]

    @property
    def seed(self) -> int:
        return int(self.split.get("seed", 42))

    @property
    def raw_base_url(self) -> str:
        return str(self.corpus["raw_base_url"]).rstrip("/")

    def norm_by_id(self, norm_id: str) -> Norm:
        for n in self.norms:
            if n.id == norm_id:
                return n
        raise KeyError(norm_id)


def load_settings(create_dirs: bool = True) -> Settings:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    norms = [Norm(**n) for n in cfg["norms"]]
    data_dir = BASE_DIR / "data"
    settings = Settings(
        base_dir=BASE_DIR,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        interim_dir=data_dir / "interim",
        processed_dir=data_dir / "processed",
        reports_dir=data_dir / "reports",
        figures_dir=data_dir / "reports" / "figures",
        splits_dir=data_dir / "processed" / "splits",
        chunks_by_split_dir=data_dir / "processed" / "chunks_by_split",
        corpus=cfg["corpus"],
        norms=norms,
        chunking=cfg["chunking"],
        qa=cfg["qa"],
        split=cfg["split"],
    )

    if create_dirs:
        for d in (
            settings.data_dir,
            settings.raw_dir,
            settings.interim_dir,
            settings.processed_dir,
            settings.reports_dir,
            settings.figures_dir,
            settings.splits_dir,
            settings.chunks_by_split_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    return settings
