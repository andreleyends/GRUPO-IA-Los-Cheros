"""Fase 4 · Evaluación final en el conjunto de PRUEBA con la configuración congelada del Sprint 2.

Etapas:
    retrieval   BM25, denso e híbrido: recall@k, MRR y rechazo con el τ de VALIDACIÓN (H2, H3).  CPU o GPU.
    generation  A_qwen, B_bm25_extractivo, rag_qwen, rag_qwen_sin_rechazo (H1, H3).            GPU (Colab).

Uso (desde la carpeta Fase 4):
    python scripts/run_test.py --stage all                         # corrida oficial (Colab)
    python scripts/run_test.py --stage retrieval --split val --retrievers bm25    # ensayo local en val

La generación se reanuda: si la sesión de Colab se corta, al relanzar salta las preguntas ya respondidas.
Nada se recalibra aquí: τ, k y el modelo vienen de la Fase 3.
"""
from __future__ import annotations

import argparse
import json
import time

from _common import FINAL, THRESHOLDS_VAL, load_eval_split, read_jsonl, setup

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_generation as rg  # noqa: E402  (scripts/ de la Fase 3)
from src.cost import gpu_name, gpu_peak_mb, latency_stats, reset_gpu_peak  # noqa: E402
from src.data import build_gold_map, gold_for, load_chunks  # noqa: E402
from src.generation.generator import HFGenerator  # noqa: E402
from src.generation.prompts import citation_is_correct  # noqa: E402
from src.rag import RAGSystem  # noqa: E402
from src.rag.threshold import rates_at  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402
from src.retrieval.metrics import hit_at_k, reciprocal_rank, summarize  # noqa: E402
from src.tracking import log_run  # noqa: E402

STYLE_ES = {"literal": "literal", "paraphrased": "parafraseada"}
DEFAULT_SYSTEMS = "B_bm25_extractivo,A_qwen,rag_qwen,rag_qwen_sin_rechazo"


def run_retrieval(cfg, split, qa, chunks, names, cache):
    res, ks = cfg["_resolved"]["results_dir"], cfg["retrieval"]["ks"]
    gold_map = build_gold_map(chunks)
    tables, rows, refusal = [], [], []
    for name in names:
        retriever, index_s = build_retriever(name, cfg, chunks, cache)
        per_q, lat, top, answerable = [], [], [], []
        for q in qa:
            t0 = time.perf_counter()
            hits = retriever.search(q["question"], max(ks))
            lat.append(time.perf_counter() - t0)
            top.append(hits[0]["score"] if hits else float("-inf"))
            answerable.append(q["answerable"])
            row = {"retriever": name, "qa_id": q["qa_id"], "style": q["style"], "answerable": q["answerable"],
                   "norm_id": q.get("norm_id"), "top_score": top[-1]}
            if q["answerable"]:
                ranked, gold = [h["chunk_id"] for h in hits], gold_for(q, gold_map)
                per_q.append({"style": STYLE_ES.get(q["style"], q["style"]), "ranked": ranked, "gold": gold})
                row.update({f"hit@{k}": hit_at_k(ranked, gold, k) for k in ks}, rr=reciprocal_rank(ranked, gold))
            rows.append(row)
        table = summarize(per_q, ks)
        table.insert(0, "recuperador", name)
        table["indexacion_s"] = round(index_s, 2)
        table["latencia_p50_ms"] = round(latency_stats(lat)["p50_ms"], 1)
        tables.append(table)
        # τ fijo de validación: en prueba solo se mide, no se recalibra.
        r = rates_at(THRESHOLDS_VAL[name]["tau"], np.asarray(top), np.asarray(answerable))
        refusal.append({"recuperador": name, **r})
        log_run(cfg, f"fase4-retrieval-{name}-{split}", {"retriever": name, "split": split},
                {**table.loc[table.subconjunto == "todas"].iloc[0].drop("subconjunto").to_dict(), **r})

    out = pd.concat(tables, ignore_index=True)
    out.to_csv(res / f"retrieval_{split}.csv", index=False, float_format="%.4f")
    pd.DataFrame(refusal).to_csv(res / f"refusal_{split}.csv", index=False, float_format="%.4f")
    with open(res / f"retrieval_{split}_per_question.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nRechazo con τ de validación:\n" + pd.DataFrame(refusal).to_string(index=False))


def run_generation(cfg, split, qa, chunks, systems, cache):
    res = cfg["_resolved"]["results_dir"]
    out_path = res / f"generation_{split}.jsonl"
    meta_path = res / f"generation_{split}_meta.json"
    done = {(r["system"], r["qa_id"]) for r in read_jsonl(out_path)}
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    k, generators = cfg["generation"]["context_k"], {}
    rag_ret = cfg["experiments"]["retriever_for_rag"]
    order = sorted(systems, key=lambda s: str(rg.SYSTEMS[s][1]))  # un generador cargado a la vez
    with open(out_path, "a", encoding="utf-8") as fout:
        for system in order:
            mode, gen_key, ret_name, use_tau, refusal = rg.SYSTEMS[system]
            ret_name = rag_ret if ret_name == "RAG" else ret_name
            pending = [q for q in qa if (system, q["qa_id"]) not in done]
            print(f"\n== {system}: {len(qa) - len(pending)} hechas, {len(pending)} pendientes")
            if not pending:
                continue
            retriever = build_retriever(ret_name, cfg, chunks, cache)[0] if ret_name else None
            generator = None
            if gen_key:
                for other in [g for g in generators if g != gen_key]:
                    generators.pop(other).unload()
                if gen_key not in generators:
                    reset_gpu_peak()
                    g = cfg["generation"]
                    generators[gen_key] = HFGenerator(g["models"][gen_key], g["load_in_4bit"],
                                                      g["max_new_tokens"]).load()
                generator = generators[gen_key]
            tau = THRESHOLDS_VAL[ret_name]["tau"] if (use_tau and ret_name) else None
            rag = RAGSystem(mode, retriever, generator, k=k, tau=tau, refusal_instruction=refusal)
            for i, q in enumerate(pending, start=1):
                r = rag.answer(q["question"])
                row = {"system": system, "qa_id": q["qa_id"], "style": q["style"], "answerable": q["answerable"],
                       "norm_id": q.get("norm_id"), "norm_short_title": q.get("norm_short_title"),
                       "article_label": q.get("article_label"), "source_chunk_id": q.get("source_chunk_id"),
                       "question": q["question"], "reference": q["answer"], "output": r["text"],
                       "refused": r["refused"], "refused_by_threshold": r["refused_by_threshold"],
                       "citations": r["citations"], "top_score": r["top_score"],
                       "retrieved": [h["chunk_id"] for h in r["hits"]],
                       "cita_correcta": citation_is_correct(r["citations"], q.get("norm_short_title"),
                                                            q.get("article_label")),
                       "retrieval_s": r["retrieval_s"], "generation_s": r["generation_s"],
                       "prompt_tokens": r["prompt_tokens"], "new_tokens": r["new_tokens"]}
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()  # cada respuesta queda guardada aunque Colab se corte
                if i % 20 == 0:
                    print(f"  {i}/{len(pending)}")
            gen = generators.get(gen_key)
            meta[system] = {"tau": tau, "k": k, "vram_pico_mb": gpu_peak_mb() if gen_key else None,
                            "carga_modelo_s": gen.load_seconds if gen else None, "dispositivo": gpu_name()}
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = read_jsonl(out_path)
    summaries = []
    for system in systems:
        srows = [r for r in rows if r["system"] == system]
        m = meta.get(system, {})
        s = rg.summarize(system, srows, m.get("vram_pico_mb"), m.get("carga_modelo_s"))
        s["dispositivo"] = m.get("dispositivo", s["dispositivo"])
        summaries.append(s)
        log_run(cfg, f"fase4-generation-{system}-{split}", {"system": system, **m}, s)
    table = pd.DataFrame(summaries)
    table.to_csv(res / f"generation_{split}_summary.csv", index=False, float_format="%.4f")
    print("\n" + table.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["retrieval", "generation", "all"], default="all")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--retrievers", default="bm25,dense,hybrid")
    ap.add_argument("--systems", default=DEFAULT_SYSTEMS)
    ap.add_argument("--limit", type=int, default=None, help="solo para pruebas de humo: primeras N preguntas")
    ap.add_argument("--out", default=None, help="carpeta de resultados (p. ej. Google Drive en Colab)")
    a = ap.parse_args()

    cfg = setup(a.out)
    qa = load_eval_split(cfg, a.split)[: a.limit]
    chunks = load_chunks(cfg)
    print(f"Config congelada {FINAL['fecha_congelamiento']} · {a.split}: {len(qa)} preguntas "
          f"({sum(q['answerable'] for q in qa)} con respuesta) · resultados en {cfg['_resolved']['results_dir']}")
    cache = {}
    if a.stage in ("retrieval", "all"):
        run_retrieval(cfg, a.split, qa, chunks, [r.strip() for r in a.retrievers.split(",") if r.strip()], cache)
    if a.stage in ("generation", "all"):
        systems = [s.strip() for s in a.systems.split(",") if s.strip()]
        unknown = [s for s in systems if s not in rg.SYSTEMS]
        if unknown:
            raise SystemExit(f"Sistemas desconocidos: {unknown}. Opciones: {list(rg.SYSTEMS)}")
        run_generation(cfg, a.split, qa, chunks, systems, cache)


if __name__ == "__main__":
    main()
