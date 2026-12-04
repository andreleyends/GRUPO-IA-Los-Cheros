"""Experimento de recuperación (H2) + calibración del umbral de rechazo (H3), sobre VALIDACIÓN.

Uso (desde la carpeta Fase 3):
    python scripts/run_retrieval.py                       # bm25, dense e hybrid
    python scripts/run_retrieval.py --retrievers bm25     # solo BM25 (no necesita torch)

Salidas en results/:
    retrieval_val.csv                  recall@k y MRR por recuperador y subconjunto (literal / parafraseada)
    retrieval_val_per_question.jsonl   acierto@k por pregunta (para McNemar en la Fase 4)
    thresholds_val.json                τ por recuperador + rechazo correcto / indebido
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config, set_seed  # noqa: E402
from src.cost import latency_stats  # noqa: E402
from src.data import build_gold_map, gold_for, load_chunks, load_split  # noqa: E402
from src.rag.threshold import calibrate_threshold  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402
from src.retrieval.metrics import hit_at_k, reciprocal_rank, summarize  # noqa: E402
from src.tracking import log_run  # noqa: E402

STYLE_ES = {"literal": "literal", "paraphrased": "parafraseada"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--retrievers", default="bm25,dense,hybrid")
    a = ap.parse_args()

    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    res = cfg["_resolved"]["results_dir"]
    ks = cfg["retrieval"]["ks"]
    chunks = load_chunks(cfg)
    qa = load_split(cfg, a.split)
    gold_map = build_gold_map(chunks)
    print(f"Corpus: {len(chunks)} fragmentos · {a.split}: {len(qa)} preguntas "
          f"({sum(q['answerable'] for q in qa)} con respuesta)")

    tables, per_q_rows, thresholds, cache = [], [], {}, {}
    for name in [r.strip() for r in a.retrievers.split(",") if r.strip()]:
        retriever, index_s = build_retriever(name, cfg, chunks, cache)
        per_q, lat, top_scores, answerable = [], [], [], []
        for q in qa:
            t0 = time.perf_counter()
            hits = retriever.search(q["question"], max(ks))
            lat.append(time.perf_counter() - t0)
            top_scores.append(hits[0]["score"] if hits else float("-inf"))
            answerable.append(q["answerable"])
            if not q["answerable"]:
                continue
            ranked = [h["chunk_id"] for h in hits]
            gold = gold_for(q, gold_map)
            per_q.append({"qa_id": q["qa_id"], "style": STYLE_ES.get(q["style"], q["style"]),
                          "norm_id": q["norm_id"], "ranked": ranked, "gold": gold})
            per_q_rows.append({"retriever": name, "qa_id": q["qa_id"], "style": q["style"],
                               **{f"hit@{k}": hit_at_k(ranked, gold, k) for k in ks},
                               "rr": reciprocal_rank(ranked, gold)})
        table = summarize(per_q, ks)
        table.insert(0, "recuperador", name)
        lat_ms = latency_stats(lat)
        table["indexacion_s"] = round(index_s, 2)
        table["latencia_p50_ms"] = round(lat_ms["p50_ms"], 1)
        tables.append(table)
        thresholds[name] = calibrate_threshold(top_scores, answerable)
        log_run(cfg, f"retrieval-{name}-{a.split}", {"retriever": name, "split": a.split, "ks": ks},
                {**{f"{c}": float(table.loc[table.subconjunto == "todas", c].iloc[0])
                    for c in table.columns if c.startswith(("recall", "MRR"))},
                 "indexacion_s": index_s, **lat_ms})

    out = pd.concat(tables, ignore_index=True)
    out.to_csv(res / f"retrieval_{a.split}.csv", index=False, float_format="%.4f")
    with open(res / f"retrieval_{a.split}_per_question.jsonl", "w", encoding="utf-8") as f:
        for r in per_q_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (res / f"thresholds_{a.split}.json").write_text(json.dumps(thresholds, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nUmbral de rechazo calibrado en", a.split)
    for name, t in thresholds.items():
        print(f"  {name:7s} τ={t['tau']:.4f} · rechazo correcto {t['rechazo_correcto']:.1%} · "
              f"rechazo indebido {t['rechazo_indebido']:.1%}")


if __name__ == "__main__":
    main()
