"""Análisis exploratorio de datos (EDA) del corpus y del conjunto QA.

Reemplaza las cifras aproximadas de la auditoría de la Fase 1 por conteos reales
del pipeline y produce tablas y figuras listas para el informe.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import Settings
from .utils import write_json


def _bar(series: pd.Series, title: str, xlabel: str, path, color="#2b6cb0", rotate=True):
    fig, ax = plt.subplots(figsize=(11, 5))
    series.plot(kind="bar", ax=ax, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frecuencia")
    if rotate:
        plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_report(
    settings: Settings,
    clean_rows: list[dict],
    articles_by_norm: dict[str, list],
    chunks: list[dict],
    pairs: list[dict],
    split_manifest: dict,
) -> dict:
    settings.figures_dir.mkdir(parents=True, exist_ok=True)

    per_norm = []
    for row in clean_rows:
        nid = row["id"]
        arts = articles_by_norm.get(nid, [])
        n_chunks = [c for c in chunks if c["norm_id"] == nid]
        n_pairs = [p for p in pairs if p["norm_id"] == nid]
        per_norm.append(
            {
                "id": nid,
                "identifier": row["identifier"],
                "short_title": row["short_title"],
                "source_tier": row["source_tier"],
                "publication_date": row["publication_date"],
                "last_updated": row.get("last_updated", ""),
                "status": row.get("status", ""),
                "chars_original": row["chars_original"],
                "chars_clean": row["chars_clean"],
                "pct_removed": row["pct_removed"],
                "notes_extracted": row["notes_extracted"],
                "articles": len(arts),
                "article_words": sum(a.words for a in arts),
                "chunks": len(n_chunks),
                "chunk_words": sum(c["words"] for c in n_chunks),
                "qa_pairs": len(n_pairs),
            }
        )

    df = pd.DataFrame(per_norm)
    df.to_csv(settings.reports_dir / "eda_norms.csv", index=False, encoding="utf-8")

    art_words = [a.words for arts in articles_by_norm.values() for a in arts]
    chunk_words = [c["words"] for c in chunks]
    answerable = [p for p in pairs if p["answerable"]]
    unanswerable = [p for p in pairs if not p["answerable"]]

    style_counts = Counter(
        ("in respuesta" if not p["answerable"] else p["style"]) for p in pairs
    )
    split_counts = Counter(p["split"] for p in pairs)
    norm_counts = Counter(p["norm_id"] or "sin_respuesta" for p in pairs)

    summary = {
        "corpus": {
            "norms": len(per_norm),
            "raw_chars": int(df["chars_original"].sum()),
            "clean_chars": int(df["chars_clean"].sum()),
            "pct_removed": round(float(df["chars_original"].sum() - df["chars_clean"].sum())
                                 / max(int(df["chars_original"].sum()), 1) * 100, 2),
            "notes_extracted": int(df["notes_extracted"].sum()),
            "articles": int(df["articles"].sum()),
            "chunks": len(chunks),
            "chunk_words": int(sum(chunk_words)),
            "article_words": int(sum(art_words)),
        },
        "article_length_words": {
            "min": int(min(art_words)) if art_words else 0,
            "median": float(median(art_words)) if art_words else 0,
            "mean": round(mean(art_words), 2) if art_words else 0,
            "max": int(max(art_words)) if art_words else 0,
        },
        "chunk_length_words": {
            "min": int(min(chunk_words)) if chunk_words else 0,
            "median": float(median(chunk_words)) if chunk_words else 0,
            "mean": round(mean(chunk_words), 2) if chunk_words else 0,
            "max": int(max(chunk_words)) if chunk_words else 0,
        },
        "qa": {
            "total": len(pairs),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "pct_unanswerable": round(100 * len(unanswerable) / max(len(pairs), 1), 2),
            "by_style": dict(style_counts),
            "by_split": dict(split_counts),
            "by_norm": dict(sorted(norm_counts.items())),
        },
        "leakage_check": split_manifest["leakage_check"],
    }
    write_json(settings.reports_dir / "eda_summary.json", summary)

    # Figuras
    _bar(df.set_index("short_title")["articles"], "Artículos detectados por norma",
         "Norma", settings.figures_dir / "fig_articles_by_norm.png")
    _bar(df.set_index("short_title")["chunks"], "Fragmentos (chunks) por norma",
         "Norma", settings.figures_dir / "fig_chunks_by_norm.png", color="#2f855a")
    _bar(pd.Series(dict(style_counts)).sort_values(ascending=False),
         "Pares pregunta-respuesta por estilo", "Estilo",
         settings.figures_dir / "fig_qa_by_style.png", color="#b7791f")
    _bar(pd.Series({s: split_counts.get(s, 0) for s in ("train", "val", "test")}),
         "Pares por partición", "Partición",
         settings.figures_dir / "fig_qa_by_split.png", color="#6b46c1", rotate=False)
    _bar(pd.Series(dict(sorted(norm_counts.items()))),
         "Pares por norma (incluye preguntas sin respuesta)", "Norma",
         settings.figures_dir / "fig_qa_by_norm.png", color="#c53030")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(art_words, bins=40, color="#2b6cb0", alpha=0.85)
    ax.set_title("Distribución de la longitud de los artículos (palabras)")
    ax.set_xlabel("Palabras por artículo")
    ax.set_ylabel("Cantidad de artículos")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(settings.figures_dir / "fig_article_length_hist.png", dpi=130)
    plt.close(fig)

    # Informe Markdown
    md = []
    md.append("# Fase 2 · Reporte EDA (generado automáticamente)\n")
    md.append("## Resumen del corpus\n")
    c = summary["corpus"]
    md.append(f"- Normas: **{c['norms']}**")
    md.append(f"- Artículos detectados: **{c['articles']}**")
    md.append(f"- Fragmentos (chunks): **{c['chunks']}**")
    md.append(f"- Palabras del corpus fragmentado: **{c['chunk_words']:,}**")
    md.append(f"- Caracteres eliminados en limpieza: **{summary['corpus']['pct_removed']}%**")
    md.append(f"- Notas SPIJ separadas: **{c['notes_extracted']}**\n")
    md.append("## Longitud\n")
    a = summary["article_length_words"]
    ch = summary["chunk_length_words"]
    md.append(f"- Artículos (palabras): min {a['min']}, mediana {a['median']}, media {a['mean']}, máx {a['max']}")
    md.append(f"- Chunks (palabras): min {ch['min']}, mediana {ch['median']}, media {ch['mean']}, máx {ch['max']}\n")
    md.append("## Conjunto pregunta-respuesta\n")
    q = summary["qa"]
    md.append(f"- Total: **{q['total']}** (respondibles {q['answerable']}, sin respuesta {q['unanswerable']} = {q['pct_unanswerable']}%)")
    md.append(f"- Por estilo: {q['by_style']}")
    md.append(f"- Por partición: {q['by_split']}\n")
    md.append("## Detalle por norma\n")
    md.append("| ID | Norma | Fuente | Artículos | Chunks | Palabras chunk | QA |")
    md.append("|----|-------|--------|-----------|--------|----------------|----|")
    for r in per_norm:
        md.append(
            f"| {r['id']} | {r['short_title']} | {r['source_tier']} | {r['articles']} | "
            f"{r['chunks']} | {r['chunk_words']:,} | {r['qa_pairs']} |"
        )
    md.append("")
    (settings.reports_dir / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")

    return summary
