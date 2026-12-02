"""Manifiesto del corpus: procedencia, hashes y conteos (Fase 1, sección 3.7)."""
from __future__ import annotations

import csv
import hashlib

from .config import Settings
from .utils import write_json

MANIFEST_FIELDS = [
    "id",
    "identifier",
    "title",
    "short_title",
    "rank",
    "source_tier",
    "publication_date",
    "last_updated",
    "status",
    "official_journal",
    "declared_source",
    "legalize_url",
    "raw_url",
    "raw_file",
    "raw_sha256",
    "cleaned_sha256",
    "raw_bytes",
    "cutoff_date",
    "chars_original",
    "chars_clean",
    "notes_extracted",
    "articles",
    "chunks",
    "words",
    "chunk_words",
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_entry(
    settings: Settings,
    norm,
    acquire_rec: dict,
    meta: dict,
    clean_stats: dict,
    cleaned_body: str,
    n_articles: int,
    chunks: list[dict],
) -> dict:
    return {
        "id": norm.id,
        "identifier": norm.identifier,
        "title": norm.title,
        "short_title": norm.short_title,
        "rank": meta.get("rank", norm.rank),
        "source_tier": norm.source_tier,
        "publication_date": meta.get("publication_date", norm.publication_date),
        "last_updated": meta.get("last_updated", ""),
        "status": meta.get("status", ""),
        "official_journal": meta.get("official_journal", ""),
        "declared_source": meta.get("source", ""),
        "legalize_url": norm.legalize_url,
        "raw_url": acquire_rec["raw_url"],
        "raw_file": acquire_rec["raw_path"],
        "raw_sha256": acquire_rec["sha256"],
        "cleaned_sha256": sha256_text(cleaned_body),
        "raw_bytes": acquire_rec["size_bytes"],
        "cutoff_date": settings.corpus["cutoff_date"],
        "chars_original": clean_stats.get("chars_original", 0),
        "chars_clean": clean_stats.get("chars_clean", 0),
        "notes_extracted": clean_stats.get("notes_extracted", 0),
        "articles": n_articles,
        "chunks": len(chunks),
        "words": sum(a["words"] for a in chunks) if chunks else 0,
        "chunk_words": sum(c["words"] for c in chunks),
    }


def write_manifest(settings: Settings, entries: list[dict]) -> dict:
    payload = {
        "project": "Asistente RAG sobre normativa peruana",
        "phase": "Fase 2 · Ingeniería de Datos (CRISP-ML(Q))",
        "source": {
            "repo": settings.corpus["source_repo"],
            "website": settings.corpus["website"],
            "cutoff_date": settings.corpus["cutoff_date"],
            "license": settings.corpus["license"],
        },
        "totals": {
            "norms": len(entries),
            "raw_bytes": sum(e["raw_bytes"] for e in entries),
            "articles": sum(e["articles"] for e in entries),
            "chunks": sum(e["chunks"] for e in entries),
            "chunk_words": sum(e["chunk_words"] for e in entries),
            "notes_extracted": sum(e["notes_extracted"] for e in entries),
        },
        "norms": entries,
    }
    write_json(settings.processed_dir / "manifest.json", payload)

    with (settings.processed_dir / "manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for e in entries:
            writer.writerow({k: e.get(k, "") for k in MANIFEST_FIELDS})
    return payload
