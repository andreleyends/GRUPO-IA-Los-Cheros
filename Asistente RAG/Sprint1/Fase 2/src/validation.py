"""Validación de calidad de datos (Fase 1, sección 3.7 → verificación en Fase 2).

Genera un reporte con verificaciones automáticas y las plantillas para las dos
verificaciones que requieren criterio humano (muestreo de segmentación y kappa
inter-revisor), tal como exige el plan de calidad.
"""
from __future__ import annotations

import csv
import random
from collections import Counter

from .config import Settings
from .utils import write_json

REQUIRED_CHUNK_FIELDS = ("chunk_id", "norm_id", "article_label", "publication_date", "text", "group_id")


def cohen_kappa(a: list[int], b: list[int]) -> float:
    """Kappa de Cohen para dos anotadores (etiquetas 0/1)."""
    if not a or len(a) != len(b):
        raise ValueError("Se requieren dos listas no vacías del mismo tamaño")
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = Counter(a)
    pb = Counter(b)
    pe = sum((pa[k] / n) * (pb.get(k, 0) / n) for k in set(a) | set(b))
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def _sample_articles(settings: Settings, articles_by_norm: dict, per_norm: int = 10):
    rng = random.Random(settings.seed)
    rows = []
    for norm_id in sorted(articles_by_norm):
        arts = articles_by_norm[norm_id]
        take = min(per_norm, len(arts))
        for a in rng.sample(arts, take):
            rows.append(a)
    return rows


def write_review_samples(settings: Settings, articles_by_norm: dict, pairs: list[dict]) -> None:
    rows = _sample_articles(settings, articles_by_norm)
    path = settings.reports_dir / "segmentation_review_sample.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["norm_id", "identifier", "article_label", "article_title", "chapter",
             "words", "text_excerpt", "revisado", "correcto (si/no)", "observacion"]
        )
        for a in rows:
            w.writerow(
                [a.norm_id, a.identifier, a.article_label, a.article_title, a.chapter,
                 a.words, " ".join(a.text.split())[:400], "", "", ""]
            )

    rng = random.Random(settings.seed + 1)
    answerable = [p for p in pairs if p["answerable"]]
    sample = rng.sample(answerable, min(50, len(answerable)))
    path2 = settings.reports_dir / "kappa_review_50.csv"
    with path2.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["item_id", "question", "answer", "fuente", "revisor_1 (1=correcto/0=incorrecto)",
             "revisor_2 (1=correcto/0=incorrecto)", "comentario"]
        )
        for p in sample:
            w.writerow(
                [p["qa_id"], p["question"], p["answer"],
                 f"{p['article_label']} · {p['norm_short_title']}",
                 "", "", ""]
            )


def run_validation(
    settings: Settings,
    chunks: list[dict],
    pairs: list[dict],
    articles_by_norm: dict,
    split_manifest: dict,
    manifest_payload: dict,
) -> dict:
    write_review_samples(settings, articles_by_norm, pairs)

    checks: list[dict] = []

    def add(cid, desc, value, target, status):
        checks.append({"id": cid, "description": desc, "value": value, "target": target, "status": status})

    # C1: siete normas
    n_norms = len(manifest_payload["norms"])
    add("C1", "Normas incluidas con fecha de corte", n_norms, "7", "pass" if n_norms == 7 else "fail")

    # C2: manifiesto con URL y hash
    complete_manifest = sum(
        1 for e in manifest_payload["norms"] if e.get("raw_url") and e.get("raw_sha256") and e.get("publication_date")
    )
    add("C2", "Normas con URL de origen, fecha y SHA-256", f"{complete_manifest}/{n_norms}", "100%",
        "pass" if complete_manifest == n_norms else "fail")

    # C3: metadatos completos en fragmentos
    complete_chunks = sum(
        1 for c in chunks if all(str(c.get(f, "")).strip() for f in REQUIRED_CHUNK_FIELDS)
    )
    pct_chunks = round(100 * complete_chunks / max(len(chunks), 1), 2)
    add("C3", "Fragmentos con metadatos completos", f"{pct_chunks}%", "100%",
        "pass" if pct_chunks == 100 else "fail")

    # C4: pares válidos
    add("C4", "Pares pregunta-respuesta generados", len(pairs), ">= 1000",
        "pass" if len(pairs) >= 1000 else "fail")

    # C5: preguntas únicas
    n_unique = len({p["question"].strip().lower() for p in pairs})
    add("C5", "Preguntas únicas", f"{n_unique}/{len(pairs)}", "100%",
        "pass" if n_unique == len(pairs) else "warn")

    # C6: vínculo par → fragmento fuente
    chunk_ids = {c["chunk_id"] for c in chunks}
    bad_link = sum(
        1 for p in pairs if p["answerable"] and p["source_chunk_id"] not in chunk_ids
    )
    bad_unans = sum(
        1 for p in pairs if (not p["answerable"]) and p["source_chunk_id"] is not None
    )
    add("C6", "Pares respondibles enlazados a un fragmento existente",
        f"{len(pairs) - bad_link}/{len(pairs)}", "100%",
        "pass" if bad_link == 0 and bad_unans == 0 else "fail")

    # C7: fuga entre particiones
    lk = split_manifest["leakage_check"]
    add("C7", "Fuga entre particiones (grupos y fragmentos compartidos)",
        f"grupos={lk['shared_groups']}, chunks={lk['shared_chunks']}", "0 y 0",
        "pass" if lk["ok"] else "fail")

    # C8: particiones no vacías
    empty = [s for s in ("train", "val", "test") if split_manifest["totals"][s]["pairs"] == 0]
    add("C8", "Particiones train/val/test no vacías", ", ".join(empty) or "ninguna", "ninguna",
        "pass" if not empty else "fail")

    # C9: proporción de no respondibles
    n_un = sum(1 for p in pairs if not p["answerable"])
    pct_un = round(100 * n_un / max(len(pairs), 1), 2)
    add("C9", "Proporción de preguntas sin respuesta", f"{pct_un}%", "10% - 15%",
        "pass" if 10 <= pct_un <= 15 else "warn")

    # Manuales
    add("M1", "Artículos bien segmentados (muestreo 10/norma, revisión manual)",
        "plantilla generada: segmentation_review_sample.csv", ">= 95%", "pending")
    add("M2", "Acuerdo entre revisores (kappa, 50 ítems)",
        "plantilla generada: kappa_review_50.csv", ">= 0.6", "pending")

    critical = [c for c in checks if c["status"] == "fail"]
    report = {
        "overall": "pass" if not critical else "fail",
        "summary": {
            "passed": sum(1 for c in checks if c["status"] == "pass"),
            "warn": sum(1 for c in checks if c["status"] == "warn"),
            "failed": sum(1 for c in checks if c["status"] == "fail"),
            "pending_manual": sum(1 for c in checks if c["status"] == "pending"),
        },
        "checks": checks,
    }
    write_json(settings.reports_dir / "validation_report.json", report)

    md = ["# Fase 2 · Reporte de validación de calidad\n",
          f"**Estado global:** {report['overall']}\n",
          "| ID | Verificación | Valor | Meta | Estado |",
          "|----|--------------|-------|------|--------|"]
    for c in checks:
        md.append(f"| {c['id']} | {c['description']} | {c['value']} | {c['target']} | {c['status']} |")
    md.append("\n> M1 y M2 quedan **pendientes** hasta que el equipo complete las plantillas CSV con la revisión manual.\n")
    (settings.reports_dir / "validation_report.md").write_text("\n".join(md), encoding="utf-8")
    return report
