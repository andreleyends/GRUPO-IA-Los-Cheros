"""Fase 4 · Contraste de H1, H2 y H3 sobre el conjunto de PRUEBA, con las reglas de decisión de la Fase 1.

H1  rag_qwen frente a A_qwen (preguntas con respuesta): BERTScore-F1 y fidelidad NLI (Wilcoxon pareado),
    respuesta respaldada y cita correcta (McNemar). Se acepta si el RAG gana con p < 0.05 en BERTScore y fidelidad.
H2  denso frente a BM25, por subconjunto: recall@3 y recall@5 (McNemar), MRR (Wilcoxon).
    Se acepta si el denso gana en recall@5 en parafraseadas y no hay diferencia significativa en literales.
H3  rag_qwen frente a rag_qwen_sin_rechazo: alucinación en preguntas SIN respuesta (responder en vez de
    rechazar, McNemar) y rechazo indebido en preguntas con respuesta. Se acepta si la alucinación baja con p < 0.05.
Todos los intervalos son IC 95 % bootstrap pareado (10 000 remuestreos, semilla 42).

Uso: python scripts/hypotheses.py [--split test] [--out <dir>]   (CPU; no necesita GPU)
Salidas: summary_<split>.csv, hypotheses_<split>.json, report_<split>.md y figures/*.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _common import read_jsonl, setup
from stats_utils import ALPHA, better, bootstrap_ci, compare_binary, compare_continuous

SYSTEM_ORDER = ["A_qwen", "B_bm25_extractivo", "rag_qwen", "rag_qwen_sin_rechazo", "rag_llama"]
STYLE_ES = {"literal": "literal", "paraphrased": "parafraseada"}


def md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    head = "| " + " | ".join(df.columns) + " |\n" + "|---" * len(df.columns) + "|"
    return head + "".join("\n| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False))


def ci_txt(m, lo, hi, pct=True):
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(m)} [{f(lo)}–{f(hi)}]"


def system_summary(gen: pd.DataFrame, qual: pd.DataFrame | None, meta: dict) -> pd.DataFrame:
    rows = []
    for system in [s for s in SYSTEM_ORDER if s in set(gen.system)]:
        g = gen[gen.system == system]
        ans, unans = g[g.answerable], g[~g.answerable]
        answered = ans[~ans.refused]
        row = {"sistema": system, "n": len(g)}
        metrics = {
            "rechazo_correcto": unans.refused, "rechazo_indebido": ans.refused,
            "cita_correcta_respondidas": answered.cita_correcta,
            "cita_correcta_global": ans.cita_correcta,  # rechazar una pregunta con respuesta cuenta como error
        }
        if qual is not None:
            q = qual[qual.system == system]
            for c in ("rougeL", "bertscore", "fidelidad", "respaldada"):
                if c in q:
                    metrics[c] = q[c]
        for name, v in metrics.items():
            m, lo, hi = bootstrap_ci(v.astype(float))
            row.update({name: m, f"{name}_lo": lo, f"{name}_hi": hi})
        lat = (g.retrieval_s + g.generation_s) * 1000
        row.update(latencia_p50_ms=lat.median(), latencia_p95_ms=lat.quantile(0.95),
                   vram_pico_mb=meta.get(system, {}).get("vram_pico_mb"))
        rows.append(row)
    return pd.DataFrame(rows)


def paired(gen_or_q: pd.DataFrame, a: str, b: str, col: str, mask=None) -> tuple[np.ndarray, np.ndarray]:
    df = gen_or_q if mask is None else gen_or_q[mask]
    piv = df[df.system.isin([a, b])].pivot_table(index="qa_id", columns="system", values=col, aggfunc="first")
    piv = piv.dropna()
    return piv[a].astype(float).to_numpy(), piv[b].astype(float).to_numpy()


def h1(gen, qual):
    a, b = "rag_qwen", "A_qwen"
    out = {"compara": f"{a} (a) frente a {b} (b), preguntas con respuesta", "metricas": {}}
    out["metricas"]["cita_correcta"] = compare_binary(*paired(gen, a, b, "cita_correcta", gen.answerable))
    decisive = []
    if qual is not None:
        for col, cmp in (("bertscore", compare_continuous), ("fidelidad", compare_continuous),
                         ("respaldada", compare_binary), ("rougeL", compare_continuous)):
            if col in qual:
                out["metricas"][col] = cmp(*paired(qual, a, b, col))
        decisive = [c for c in ("bertscore", "fidelidad") if c in out["metricas"]]
    if len(decisive) < 2:
        out["decision"] = "PENDIENTE: faltan BERTScore y/o fidelidad (corra quality_metrics.py en GPU)"
    else:
        ok = all(better(out["metricas"][c]) for c in decisive)
        out["decision"] = "SE ACEPTA" if ok else "NO SE ACEPTA"
    return out


def h2(per_q):
    a, b = "dense", "bm25"
    out = {"compara": f"{a} (a) frente a {b} (b), por subconjunto", "subconjuntos": {}}
    rq = per_q[per_q["hit@5"].notna()] if "hit@5" in per_q else per_q.iloc[0:0]
    for style in ("paraphrased", "literal"):
        s = rq[rq["style"] == style]
        res = {}
        for col, cmp in (("hit@3", compare_binary), ("hit@5", compare_binary), ("rr", compare_continuous)):
            piv = s[s.retriever.isin([a, b])].pivot_table(index="qa_id", columns="retriever", values=col).dropna()
            if {a, b} <= set(piv.columns) and len(piv):
                res[col.replace("hit@", "recall@").replace("rr", "MRR")] = cmp(piv[a].to_numpy(), piv[b].to_numpy())
        out["subconjuntos"][STYLE_ES[style]] = res
    para, lit = out["subconjuntos"].get("parafraseada", {}), out["subconjuntos"].get("literal", {})
    if "recall@5" not in para or "recall@5" not in lit:
        out["decision"] = "PENDIENTE: falta el recuperador denso o BM25"
    else:
        ok = better(para["recall@5"]) and lit["recall@5"]["p"] >= ALPHA
        out["decision"] = "SE ACEPTA" if ok else "NO SE ACEPTA"
    out["validez"] = ("Limitación: las preguntas son de plantilla y todas incluyen el número y el título del artículo "
                      "(las 'parafraseadas' también), lo que favorece a BM25. El resultado no generaliza a consultas "
                      "reales; ver Fase 3, sección 5.")
    return out


def h3(gen):
    a, b = "rag_qwen", "rag_qwen_sin_rechazo"
    out = {"compara": f"{a} (a, con umbral) frente a {b} (b)"}
    gen = gen.assign(alucina=~gen.refused)  # en una pregunta sin respuesta, responder es alucinar
    xa, xb = paired(gen, a, b, "alucina", ~gen.answerable)
    if not len(xa):
        out["decision"] = "PENDIENTE: faltan rag_qwen y/o rag_qwen_sin_rechazo"
        return out
    out["alucinacion_sin_respuesta"] = compare_binary(xa, xb)
    out["rechazo_indebido_con_respuesta"] = compare_binary(*paired(gen, a, b, "refused", gen.answerable))
    r = out["alucinacion_sin_respuesta"]
    out["decision"] = "SE ACEPTA" if (r["dif"] < 0 and r["p"] < ALPHA) else "NO SE ACEPTA"
    return out


def fmt_cmp(name, r):
    pct = r["prueba"].startswith("McNemar")
    f = (lambda x: f"{100 * x:.1f} %") if pct else (lambda x: f"{x:.3f}")
    extra = f" · discordantes {r['solo_a']}/{r['solo_b']}" if pct else ""
    return (f"| {name} | {f(r['a'])} | {f(r['b'])} | {f(r['dif'])} [{f(r['ic95'][0])}, {f(r['ic95'][1])}] | "
            f"{r['prueba']}{extra} | {r['p']:.4g} |")


def figures(summary, retrieval, res, split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)
    cols = [c for c in ("cita_correcta_global", "rechazo_correcto", "fidelidad", "bertscore") if c in summary]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / max(len(summary), 1)
    for i, (_, r) in enumerate(summary.iterrows()):
        x = np.arange(len(cols)) + i * w
        m = [r[c] for c in cols]
        err = [[r[c] - r[f"{c}_lo"] for c in cols], [r[f"{c}_hi"] - r[c] for c in cols]]
        ax.bar(x, m, w, yerr=err, capsize=3, label=r["sistema"])
    ax.set_xticks(np.arange(len(cols)) + w * (len(summary) - 1) / 2, cols)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Sistemas en {split} (IC 95 % bootstrap)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig_sistemas_{split}.png", dpi=150)
    plt.close(fig)

    s = summary[summary.latencia_p50_ms.notna()]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for _, r in s.iterrows():
        vram = r.vram_pico_mb if pd.notna(r.vram_pico_mb) else 0
        ax.scatter(r.latencia_p50_ms / 1000, r.cita_correcta_global, s=60 + vram / 10)
        label = f"{r.sistema}\n{vram / 1024:.1f} GB" if vram else r.sistema
        ax.annotate(label, (r.latencia_p50_ms / 1000,
                    r.cita_correcta_global), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("Latencia p50 por pregunta (s, escala log)")
    ax.set_ylabel("Cita correcta (sobre preguntas con respuesta)")
    ax.set_title(f"Costo frente a calidad ({split}); tamaño = VRAM pico")
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig_costo_calidad_{split}.png", dpi=150)
    plt.close(fig)

    if retrieval is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        for (name, sub), g in retrieval[retrieval.subconjunto != "todas"].groupby(["recuperador", "subconjunto"]):
            ks = [c for c in g.columns if c.startswith("recall@")]
            ax.plot([int(k.split("@")[1]) for k in ks], g[ks].iloc[0].to_numpy(), marker="o",
                    ls="-" if sub == "literal" else "--", label=f"{name} · {sub}")
        ax.set_xlabel("k")
        ax.set_ylabel("recall@k")
        ax.set_title(f"Recuperación en {split}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"fig_recall_{split}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = setup(a.out)
    res = cfg["_resolved"]["results_dir"]

    gen = pd.DataFrame(read_jsonl(res / f"generation_{a.split}.jsonl"))
    if gen.empty:
        raise SystemExit("Falta generation_<split>.jsonl: corra scripts/run_test.py")
    gen = gen.drop_duplicates(["system", "qa_id"], keep="last")
    q_rows = read_jsonl(res / f"quality_{a.split}.jsonl")
    qual = pd.DataFrame(q_rows) if q_rows else None
    per_q = pd.DataFrame(read_jsonl(res / f"retrieval_{a.split}_per_question.jsonl"))
    ret_path = res / f"retrieval_{a.split}.csv"
    retrieval = pd.read_csv(ret_path) if ret_path.exists() else None
    meta_path = res / f"generation_{a.split}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    summary = system_summary(gen, qual, meta)
    summary.to_csv(res / f"summary_{a.split}.csv", index=False, float_format="%.4f")
    hyp = {"split": a.split, "alfa": ALPHA, "H1": h1(gen, qual), "H2": h2(per_q), "H3": h3(gen)}
    (res / f"hypotheses_{a.split}.json").write_text(json.dumps(hyp, indent=2, ensure_ascii=False), encoding="utf-8")
    figures(summary, retrieval, res, a.split)

    pct_cols = ["rechazo_correcto", "rechazo_indebido", "cita_correcta_respondidas", "cita_correcta_global",
                "fidelidad", "respaldada"]
    num_cols = ["bertscore", "rougeL"]
    show = [c for c in pct_cols + num_cols if c in summary]
    lines = [f"# Fase 4 · Resultados en {a.split} (generado por scripts/hypotheses.py)", "",
             "Porcentajes y medias con IC 95 % bootstrap. Cita correcta global: sobre todas las preguntas con "
             "respuesta (rechazar cuenta como error).", "",
             "| Sistema | " + " | ".join(show) + " | Latencia p50 | VRAM pico |",
             "|---" * (len(show) + 3) + "|"]
    for _, r in summary.iterrows():
        cells = [ci_txt(r[c], r[f"{c}_lo"], r[f"{c}_hi"], c in pct_cols) for c in show]
        vram = f"{r.vram_pico_mb / 1024:.1f} GB" if pd.notna(r.vram_pico_mb) else "—"
        lines.append(f"| {r.sistema} | " + " | ".join(cells) + f" | {r.latencia_p50_ms / 1000:.2f} s | {vram} |")
    if retrieval is not None:
        lines += ["", "## Recuperación", "", md_table(retrieval)]
    for key in ("H1", "H2", "H3"):
        h = hyp[key]
        lines += ["", f"## {key}: **{h['decision']}**", "", h["compara"], "",
                  "| Métrica | a | b | a − b [IC 95 %] | Prueba | p |", "|---|---|---|---|---|---|"]
        if key == "H1":
            lines += [fmt_cmp(n, r) for n, r in h["metricas"].items()]
        elif key == "H2":
            lines += [fmt_cmp(f"{sub} · {n}", r) for sub, d in h["subconjuntos"].items() for n, r in d.items()]
            lines += ["", f"> {h['validez']}"]
        elif "alucinacion_sin_respuesta" in h:
            lines += [fmt_cmp("alucinación (sin respuesta)", h["alucinacion_sin_respuesta"]),
                      fmt_cmp("rechazo indebido (con respuesta)", h["rechazo_indebido_con_respuesta"])]
    (res / f"report_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
