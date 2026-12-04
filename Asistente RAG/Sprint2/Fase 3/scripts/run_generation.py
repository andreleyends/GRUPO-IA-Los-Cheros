"""Corrida de generación sobre VALIDACIÓN (necesita GPU: Colab, Kaggle o local con CUDA).

Sistemas (se elige con --systems):
    A_qwen                  baseline A: Qwen2.5-1.5B sin recuperación (H1)
    B_bm25_extractivo       baseline B: BM25 + oración extractiva
    rag_qwen                RAG denso + Qwen2.5-1.5B + umbral de rechazo (sistema principal)
    rag_qwen_sin_rechazo    RAG sin umbral ni instrucción de rechazo (contraste de H3)
    rag_llama               RAG denso + Llama 3.2 1B (generador alternativo)

Uso:
    python scripts/run_generation.py --systems A_qwen,rag_qwen,rag_qwen_sin_rechazo --limit 120

Requiere antes: python scripts/run_retrieval.py  (para leer thresholds_val.json)
Salidas: results/generation_val.jsonl y results/generation_val_summary.csv
Las métricas de calidad (BERTScore, ROUGE, fidelidad NLI) se calculan en la Fase 4.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config, set_seed  # noqa: E402
from src.cost import gpu_name, gpu_peak_mb, latency_stats, reset_gpu_peak  # noqa: E402
from src.data import load_chunks, load_split  # noqa: E402
from src.generation.generator import HFGenerator  # noqa: E402
from src.generation.prompts import citation_is_correct  # noqa: E402
from src.rag import RAGSystem  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402
from src.tracking import log_run  # noqa: E402

# nombre -> (modo, generador, recuperador, usa umbral, instrucción de rechazo)
SYSTEMS = {
    "A_qwen": ("no_retrieval", "qwen", None, False, False),
    "B_bm25_extractivo": ("extractive", None, "bm25", True, False),
    "rag_qwen": ("rag", "qwen", "RAG", True, True),
    "rag_qwen_sin_rechazo": ("rag", "qwen", "RAG", False, False),
    "rag_llama": ("rag", "llama", "RAG", True, True),
    "rag_qwen_lora": ("rag", "qwen_lora", "RAG", True, True),
}

# Generadores con adaptador LoRA: clave -> (modelo base de la config, carpeta del adaptador en models/).
# Se usa la semilla 42 (semilla principal de la config), fijada antes de ver los resultados.
ADAPTERS = {"qwen_lora": ("qwen", "lora_qwen_seed42")}


def sample_questions(qa: list[dict], limit: int, seed: int) -> list[dict]:
    """Todas las preguntas sin respuesta + una muestra con respuesta, balanceada por estilo."""
    rng = random.Random(seed)
    unans = [q for q in qa if not q["answerable"]]
    sample = []
    for style in ("literal", "paraphrased"):
        pool = [q for q in qa if q["answerable"] and q["style"] == style]
        sample += rng.sample(pool, min(len(pool), limit // 2))
    return sample + unans


def summarize(system: str, rows: list[dict], vram: float | None, load_s: float | None) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    lat = latency_stats([r["retrieval_s"] + r["generation_s"] for r in rows])
    gen_lat = latency_stats([r["generation_s"] for r in rows if not r["refused_by_threshold"]])
    pct = lambda n, d: (n / d) if d else None  # noqa: E731
    return {
        "sistema": system, "n": len(rows), "n_con_respuesta": len(ans), "n_sin_respuesta": len(unans),
        "rechazo_correcto": pct(sum(r["refused"] for r in unans), len(unans)),
        "rechazo_indebido": pct(sum(r["refused"] for r in ans), len(ans)),
        "con_cita": pct(sum(bool(r["citations"]) for r in answered), len(answered)),
        "cita_correcta": pct(sum(r["cita_correcta"] for r in answered), len(answered)),
        "latencia_total_p50_ms": lat["p50_ms"], "latencia_total_p95_ms": lat["p95_ms"],
        "latencia_generacion_p50_ms": gen_lat["p50_ms"],
        "tokens_prompt_media": sum(r["prompt_tokens"] for r in rows) / max(len(rows), 1),
        "vram_pico_mb": vram, "carga_modelo_s": load_s, "dispositivo": gpu_name(),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--systems", default="A_qwen,B_bm25_extractivo,rag_qwen,rag_qwen_sin_rechazo,rag_llama")
    ap.add_argument("--limit", type=int, default=None, help="preguntas con respuesta (por defecto, la config)")
    ap.add_argument("--suffix", default="", help="sufijo de los archivos de salida, p. ej. _lora (no pisa otros)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    set_seed(cfg["seed"])
    res = cfg["_resolved"]["results_dir"]
    thr_path = res / f"thresholds_{a.split}.json"
    if not thr_path.exists():
        raise SystemExit(f"Falta {thr_path.name}: corra primero scripts/run_retrieval.py")
    thresholds = json.loads(thr_path.read_text(encoding="utf-8"))
    chunks = load_chunks(cfg)
    qa = sample_questions(load_split(cfg, a.split), a.limit or cfg["experiments"]["val_answerable_limit"],
                          cfg["seed"])
    rag_retriever = cfg["experiments"]["retriever_for_rag"]
    k = cfg["generation"]["context_k"]
    systems = [s.strip() for s in a.systems.split(",") if s.strip()]
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        raise SystemExit(f"Sistemas desconocidos: {unknown}. Opciones: {list(SYSTEMS)}")
    # Agrupar por generador: se carga uno a la vez para no exceder la VRAM.
    order = sorted(systems, key=lambda s: str(SYSTEMS[s][1]))

    cache, generators, summaries = {}, {}, []
    out_path = res / f"generation_{a.split}{a.suffix}.jsonl"
    with open(out_path, "w", encoding="utf-8") as fout:
        for system in order:
            mode, gen_key, ret_name, use_tau, refusal = SYSTEMS[system]
            ret_name = rag_retriever if ret_name == "RAG" else ret_name
            retriever = build_retriever(ret_name, cfg, chunks, cache)[0] if ret_name else None
            generator = None
            if gen_key:
                for other in [g for g in generators if g != gen_key]:
                    generators.pop(other).unload()
                if gen_key not in generators:
                    reset_gpu_peak()
                    base_key, adapter = ADAPTERS.get(gen_key, (gen_key, None))
                    adapter_path = cfg["_resolved"]["models_dir"] / adapter if adapter else None
                    generators[gen_key] = HFGenerator(cfg["generation"]["models"][base_key],
                                                      cfg["generation"]["load_in_4bit"],
                                                      cfg["generation"]["max_new_tokens"],
                                                      adapter_path=adapter_path).load()
                generator = generators[gen_key]
            tau = thresholds[ret_name]["tau"] if (use_tau and ret_name) else None
            rag = RAGSystem(mode, retriever, generator, k=k, tau=tau, refusal_instruction=refusal)
            rows = []
            print(f"\n== {system} (modo={mode}, recuperador={ret_name}, τ={tau}) · {len(qa)} preguntas")
            for i, q in enumerate(qa, start=1):
                r = rag.answer(q["question"])
                row = {"system": system, "qa_id": q["qa_id"], "style": q["style"], "answerable": q["answerable"],
                       "question": q["question"], "reference": q["answer"], "output": r["text"],
                       "refused": r["refused"], "refused_by_threshold": r["refused_by_threshold"],
                       "citations": r["citations"], "top_score": r["top_score"],
                       "retrieved": [h["chunk_id"] for h in r["hits"]],
                       "cita_correcta": citation_is_correct(r["citations"], q.get("norm_short_title"),
                                                            q.get("article_label")),
                       "retrieval_s": r["retrieval_s"], "generation_s": r["generation_s"],
                       "prompt_tokens": r["prompt_tokens"], "new_tokens": r["new_tokens"]}
                rows.append(row)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 20 == 0:
                    print(f"  {i}/{len(qa)}")
            gen = generators.get(gen_key)
            summary = summarize(system, rows, gpu_peak_mb() if gen_key else None,
                                gen.load_seconds if gen else None)
            summaries.append(summary)
            log_run(cfg, f"generation-{system}-{a.split}", {"system": system, "k": k, "tau": tau}, summary)
    table = pd.DataFrame(summaries)
    table.to_csv(res / f"generation_{a.split}{a.suffix}_summary.csv", index=False, float_format="%.4f")
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
