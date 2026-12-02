"""Orquestador de la Fase 2 (Ingeniería de Datos).

Ejecuta de punta a punta: adquisición → limpieza → segmentación → chunking →
manifiesto → EDA → generación QA → partición 70/15/15 → validación.
"""
from __future__ import annotations

import time
from collections import Counter

import pandas as pd
from tqdm import tqdm

from .acquire import acquire_corpus
from .chunking import build_chunks, refine_group_ids
from .cleaning import clean_norm
from .config import Settings
from .dataset_split import build_splits
from .eda import build_report
from .manifest import build_entry, write_manifest
from .qa import generate_qa
from .segmentation import segment_norm
from .utils import write_json, write_jsonl
from .validation import run_validation

QA_CSV_FIELDS = [
    "qa_id", "question", "answer", "style", "answerable", "norm_id", "identifier",
    "norm_short_title", "article_label", "article_title", "chapter", "source_chunk_id",
    "source_excerpt", "generation", "needs_review", "split",
]


def run_pipeline(
    settings: Settings,
    force_download: bool = False,
    qa_backend: str = "template",
    only_norms: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    started = time.time()
    norms = settings.norms
    if only_norms:
        wanted = {n.upper() for n in only_norms}
        norms = [n for n in settings.norms if n.id.upper() in wanted]

    if verbose:
        print(f"[1/7] Adquisición de {len(norms)} normas desde Legalize.pe...")
    acquired = acquire_corpus(settings, force=force_download)
    acquired_by_id = {r["norm_id"]: r for r in acquired}

    if verbose:
        print("[2/7] Limpieza + segmentación + chunking...")
    clean_rows: list[dict] = []
    articles_by_norm: dict[str, list] = {}
    all_articles = []
    chunks: list[dict] = []
    norm_chunks: dict[str, list[dict]] = {}
    clean_stats_by_id: dict[str, dict] = {}
    meta_by_id: dict[str, dict] = {}
    body_by_id: dict[str, str] = {}

    for norm in tqdm(norms, disable=not verbose):
        raw = (settings.raw_dir / norm.file).read_text(encoding="utf-8", errors="replace")
        result = clean_norm(raw, norm, settings.corpus["cutoff_date"])
        (settings.interim_dir / f"{norm.id}_clean.txt").write_text(result.body, encoding="utf-8")
        write_json(settings.interim_dir / f"{norm.id}_notes.json", result.notes)

        arts = segment_norm(result.body, norm, result.meta)
        articles_by_norm[norm.id] = arts
        all_articles.extend(arts)

        chs: list[dict] = []
        for art in arts:
            chs.extend(build_chunks(art, norm, settings.chunking))
        norm_chunks[norm.id] = chs
        chunks.extend(chs)

        clean_stats_by_id[norm.id] = result.stats
        meta_by_id[norm.id] = result.meta
        body_by_id[norm.id] = result.body
        clean_rows.append(
            {
                "id": norm.id,
                "identifier": norm.identifier,
                "short_title": norm.short_title,
                "source_tier": norm.source_tier,
                "publication_date": result.meta.get("publication_date", norm.publication_date),
                "last_updated": result.meta.get("last_updated", ""),
                "status": result.meta.get("status", ""),
                **result.stats,
            }
        )

    refine_group_ids(chunks, int(settings.chunking["max_group_chunks"]))
    write_jsonl(settings.processed_dir / "corpus_articles.jsonl", [a.to_dict() for a in all_articles])
    write_jsonl(settings.processed_dir / "chunks.jsonl", chunks)

    if verbose:
        print("[3/7] Manifiesto del corpus (procedencia + hashes)...")
    entries = [
        build_entry(
            settings,
            norm,
            acquired_by_id[norm.id],
            meta_by_id[norm.id],
            clean_stats_by_id[norm.id],
            body_by_id[norm.id],
            len(articles_by_norm[norm.id]),
            norm_chunks[norm.id],
        )
        for norm in norms
    ]
    manifest_payload = write_manifest(settings, entries)

    if verbose:
        print("[4/7] Generación del conjunto pregunta-respuesta...")
    if qa_backend == "llm":
        try:
            from .llm_backend import generate_qa_llm

            pairs = generate_qa_llm(settings, chunks)
            if pairs is None:
                raise RuntimeError("backend LLM no configurado")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Backend LLM no disponible ({exc}); se usa el backend plantilla.")
            pairs = generate_qa(settings, chunks)
    else:
        pairs = generate_qa(settings, chunks)

    if verbose:
        print(f"  -> {len(pairs)} pares generados; guardando QA y particiones...")
    write_jsonl(settings.processed_dir / "qa_dataset.jsonl", pairs)

    if verbose:
        print("[5/7] Partición 70/15/15 por grupo (norma + capítulo)...")
    split_manifest = build_splits(settings, chunks, pairs)

    # CSV del dataset QA (para revisión y anexos del informe).
    df = pd.DataFrame(
        [{k: p.get(k, "") for k in QA_CSV_FIELDS} for p in pairs]
    )
    df.to_csv(settings.processed_dir / "qa_dataset.csv", index=False, encoding="utf-8")

    if verbose:
        print("[6/7] EDA (tablas y figuras)...")
    eda_summary = build_report(settings, clean_rows, articles_by_norm, chunks, pairs, split_manifest)

    if verbose:
        print("[7/7] Validación de calidad de datos...")
    validation = run_validation(
        settings, chunks, pairs, articles_by_norm, split_manifest, manifest_payload
    )

    elapsed = round(time.time() - started, 2)
    style_counts = Counter(p["style"] for p in pairs if p["answerable"])
    summary = {
        "elapsed_seconds": elapsed,
        "norms": len(norms),
        "articles": len(all_articles),
        "chunks": len(chunks),
        "qa_total": len(pairs),
        "qa_answerable": sum(1 for p in pairs if p["answerable"]),
        "qa_unanswerable": sum(1 for p in pairs if not p["answerable"]),
        "qa_styles": dict(style_counts),
        "split_totals": split_manifest["totals"],
        "leakage_ok": split_manifest["leakage_check"]["ok"],
        "validation_overall": validation["overall"],
        "eda": eda_summary,
    }
    write_json(settings.reports_dir / "run_summary.json", summary)

    if verbose:
        print("\n=== RESUMEN FASE 2 ===")
        print(f"Normas      : {summary['norms']}")
        print(f"Artículos   : {summary['articles']}")
        print(f"Chunks      : {summary['chunks']}")
        print(f"QA total    : {summary['qa_total']} "
              f"(resp. {summary['qa_answerable']}, sin resp. {summary['qa_unanswerable']})")
        print(f"Particiones : {summary['split_totals']}")
        print(f"Fuga        : {'OK' if summary['leakage_ok'] else 'REVISAR'}")
        print(f"Validación  : {summary['validation_overall']}")
        print(f"Tiempo      : {elapsed}s")
    return summary
