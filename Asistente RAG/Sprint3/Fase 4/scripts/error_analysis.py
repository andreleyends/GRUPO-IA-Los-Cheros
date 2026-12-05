"""Fase 4 · Análisis de errores del sistema principal (rag_qwen) y de sesgos por norma y tipo de pregunta.

Cada respuesta cae en una sola categoría, en este orden:
    sin respuesta  → rechazo correcto | alucinación (respondió algo que el corpus no cubre)
    con respuesta  → rechazo indebido (umbral) | rechazo indebido (modelo) | falla de recuperación
                     (el artículo fuente no está entre los k fragmentos) | cita copiada de la pregunta (no
                     recuperó la fuente pero acertó la cita porque la pregunta trae el número) | sin cita |
                     cita incorrecta | correcta
Además: matriz de confusión del rechazo y cita correcta por norma y por estilo (sesgo del sistema).

Uso: python scripts/error_analysis.py [--split test] [--system rag_qwen] [--out <dir>]   (CPU)
Salidas: errors_<split>.csv, error_analysis_<split>.md, figures/fig_confusion_rechazo_<split>.png
"""
from __future__ import annotations

import argparse

import pandas as pd

from _common import load_eval_split, read_jsonl, setup

from src.data import build_gold_map, gold_for, load_chunks  # noqa: E402

ORDER = ["correcta", "cita copiada de la pregunta", "cita incorrecta", "sin cita", "falla de recuperación", "rechazo indebido (umbral)",
         "rechazo indebido (modelo)", "rechazo correcto", "alucinación"]


def categorize(r: dict, gold: set[str]) -> str:
    if not r["answerable"]:
        return "rechazo correcto" if r["refused"] else "alucinación"
    if r["refused_by_threshold"]:
        return "rechazo indebido (umbral)"
    if r["refused"]:
        return "rechazo indebido (modelo)"
    if not set(r["retrieved"]) & gold:  # sin la fuente, una cita correcta solo puede venir de la pregunta
        return "cita copiada de la pregunta" if r["cita_correcta"] else "falla de recuperación"
    if not r["citations"]:
        return "sin cita"
    return "correcta" if r["cita_correcta"] else "cita incorrecta"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--system", default="rag_qwen")
    ap.add_argument("--out", default=None)
    ap.add_argument("--examples", type=int, default=2, help="ejemplos por categoría en el informe")
    a = ap.parse_args()
    cfg = setup(a.out)
    res = cfg["_resolved"]["results_dir"]

    qa = {q["qa_id"]: q for q in load_eval_split(cfg, a.split)}
    gold_map = build_gold_map(load_chunks(cfg))
    rows = [r for r in read_jsonl(res / f"generation_{a.split}.jsonl") if r["system"] == a.system]
    if not rows:
        raise SystemExit(f"No hay filas de {a.system} en generation_{a.split}.jsonl")
    for r in rows:
        q = qa[r["qa_id"]]
        r["categoria"] = categorize(r, gold_for(q, gold_map))
        r["norma"] = q.get("norm_short_title") or "(fuera del corpus)"
        r["estilo"] = {"literal": "literal", "paraphrased": "parafraseada"}.get(q["style"], q["style"])
    df = pd.DataFrame(rows)
    df[["qa_id", "estilo", "norma", "answerable", "categoria", "top_score", "question", "output"]].to_csv(
        res / f"errors_{a.split}.csv", index=False)

    counts = df.categoria.value_counts().reindex(ORDER).dropna().astype(int)
    ans = df[df.answerable]
    by_norm = ans.groupby("norma").agg(n=("qa_id", "size"), cita_correcta=("cita_correcta", "mean"),
                                       rechazo_indebido=("refused", "mean")).sort_values("cita_correcta")
    by_style = ans.groupby("estilo").agg(n=("qa_id", "size"), cita_correcta=("cita_correcta", "mean"),
                                         rechazo_indebido=("refused", "mean"))
    conf = pd.crosstab(df.answerable.map({True: "con respuesta", False: "sin respuesta"}),
                       df.refused.map({True: "rechazó", False: "respondió"}))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (res / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    ax.imshow(conf.to_numpy(), cmap="Blues")
    ax.set_xticks(range(conf.shape[1]), conf.columns)
    ax.set_yticks(range(conf.shape[0]), conf.index)
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax.text(j, i, int(conf.iat[i, j]), ha="center", va="center")
    ax.set_title(f"Rechazo de {a.system} ({a.split})")
    fig.tight_layout()
    fig.savefig(res / "figures" / f"fig_confusion_rechazo_{a.split}.png", dpi=150)
    plt.close(fig)

    pct = lambda x: f"{100 * x:.1f} %"  # noqa: E731
    lines = [f"# Análisis de errores de {a.system} en {a.split}", "",
             f"{len(df)} preguntas ({len(ans)} con respuesta, {len(df) - len(ans)} sin respuesta).", "",
             "## Categorías", "", "| Categoría | n | % |", "|---|---|---|"]
    lines += [f"| {c} | {n} | {pct(n / len(df))} |" for c, n in counts.items()]
    lines += ["", "## Matriz de confusión del rechazo", "", "| | " + " | ".join(conf.columns) + " |",
              "|---" * (conf.shape[1] + 1) + "|"]
    lines += [f"| {i} | " + " | ".join(str(int(v)) for v in row) + " |" for i, row in conf.iterrows()]
    lines += ["", "## Sesgo por norma (preguntas con respuesta)", "", "| Norma | n | Cita correcta | Rechazo indebido |",
              "|---|---|---|---|"]
    lines += [f"| {n} | {int(r.n)} | {pct(r.cita_correcta)} | {pct(r.rechazo_indebido)} |" for n, r in by_norm.iterrows()]
    lines += ["", "## Por tipo de pregunta", "", "| Estilo | n | Cita correcta | Rechazo indebido |", "|---|---|---|---|"]
    lines += [f"| {n} | {int(r.n)} | {pct(r.cita_correcta)} | {pct(r.rechazo_indebido)} |" for n, r in by_style.iterrows()]
    lines += ["", "## Ejemplos por categoría de error", ""]
    for c in [c for c in ORDER if c not in ("correcta", "rechazo correcto")]:
        ex = df[df.categoria == c].head(a.examples)
        for _, r in ex.iterrows():
            out = " ".join(str(r.output).split())[:300]
            lines += [f"- **{c}** · {r.qa_id} · {r.norma} · puntaje {r.top_score:.3f}" if pd.notna(r.top_score)
                      else f"- **{c}** · {r.qa_id} · {r.norma}",
                      f"  - Pregunta: {r.question}", f"  - Respuesta: {out}"]
    (res / f"error_analysis_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
