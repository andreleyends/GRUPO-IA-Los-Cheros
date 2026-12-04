"""Demo en Gradio (esqueleto del Sprint 2; se completa y despliega en la Fase 5).

- Muestra la respuesta, los fragmentos citados con norma, artículo y puntaje, y un aviso legal.
- Permite comparar con y sin recuperación.
- NO guarda las preguntas ni las respuestas (Ley N.° 29733).

Uso:
    python app/app.py                         # recuperador denso + Qwen2.5-1.5B (GPU)
    python app/app.py --retriever bm25 --share
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, set_seed  # noqa: E402
from src.data import load_chunks  # noqa: E402
from src.generation.generator import HFGenerator  # noqa: E402
from src.rag import RAGSystem  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402

AVISO = ("**Aviso:** este asistente orienta sobre normativa peruana y **no reemplaza la asesoría de un abogado**. "
         "Verifique siempre el artículo citado y su vigencia. Corpus con fecha de corte 01/12/2026. "
         "Las consultas no se guardan.")


def build_app(retriever_name: str):
    import gradio as gr

    cfg = load_config()
    set_seed(cfg["seed"])
    chunks = load_chunks(cfg)
    retriever, _ = build_retriever(retriever_name, cfg, chunks)
    thr = cfg["_resolved"]["results_dir"] / "thresholds_val.json"
    tau = json.loads(thr.read_text(encoding="utf-8"))[retriever_name]["tau"] if thr.exists() else None
    gcfg = cfg["generation"]
    generator = HFGenerator(gcfg["models"]["qwen"], gcfg["load_in_4bit"], gcfg["max_new_tokens"])
    rag = RAGSystem("rag", retriever, generator, k=gcfg["context_k"], tau=tau)
    baseline = RAGSystem("no_retrieval", generator=generator)

    def responder(pregunta: str, usar_recuperacion: bool):
        if not pregunta.strip():
            return "Escriba una pregunta.", []
        r = (rag if usar_recuperacion else baseline).answer(pregunta)
        tabla = [[h["rank"], h["norm_short_title"], h["article_label"], round(h["score"], 4),
                  (h["text"] or "")[:300]] for h in r["hits"]]
        return r["text"], tabla

    with gr.Blocks(title="Asistente RAG sobre normativa peruana") as demo:
        gr.Markdown("# Asistente RAG sobre normativa peruana")
        gr.Markdown(AVISO)
        pregunta = gr.Textbox(label="Pregunta", placeholder="¿Qué plazo tiene la entidad para responder…?")
        usar = gr.Checkbox(value=True, label="Usar recuperación (desmarcar = modelo sin recuperación)")
        boton = gr.Button("Consultar", variant="primary")
        respuesta = gr.Markdown(label="Respuesta")
        fragmentos = gr.Dataframe(headers=["#", "Norma", "Artículo", "Puntaje", "Fragmento"],
                                  label="Fragmentos recuperados", wrap=True)
        boton.click(responder, [pregunta, usar], [respuesta, fragmentos])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="dense", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_app(a.retriever).launch(share=a.share)
