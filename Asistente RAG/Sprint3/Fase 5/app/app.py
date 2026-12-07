"""Fase 5 · Interfaz de la demo (rediseño del Sprint 3).

Mismo sistema que la Fase 3 (denso e5 + FAISS, k = 3, τ de validación, Qwen2.5-1.5B): solo cambia la interfaz.
- La cita de la respuesta se marca y el artículo citado se resalta entre las fuentes.
- Si el sistema rechaza, explica por qué (similitud de la fuente más parecida frente al umbral τ).
- Mantiene el endpoint /responder de la Fase 3, para que scripts/test_demo.py siga funcionando.
- No guarda preguntas ni respuestas (Ley N.° 29733).

Uso (desde la carpeta Fase 5):
    python app/app.py --share                          # demo real (GPU: Colab)
    python app/app.py --retriever bm25 --fake-generator  # ensayo de la interfaz sin GPU
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
# En el repositorio el código está en Sprint2/Fase 3; en el Space, en la raíz del paquete.
for candidate in (HERE.parents[3] / "Sprint2" / "Fase 3", HERE.parents[1]):
    if (candidate / "src").is_dir():
        sys.path.insert(0, str(candidate))
        break

from src.config import load_config, set_seed  # noqa: E402
from src.data import load_chunks  # noqa: E402
from src.generation.prompts import citation_is_correct  # noqa: E402
from src.rag import RAGSystem  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402

NORMAS = [
    ("Ley 30220", "Ley Universitaria"),
    ("Ley 28740", "Ley del Sistema Nacional de Evaluación, Acreditación y Certificación de la Calidad Educativa"),
    ("Res. 006-2017-SUNEDU/CD", "Reglamento de Supervisión de la SUNEDU"),
    ("Res. 000030-2021-SINEACE/CDAH", "Reglamento del Procedimiento Administrativo Sancionador del SINEACE"),
    ("Ley 29733", "Ley de Protección de Datos Personales"),
    ("D.S. 016-2024-JUS", "Reglamento de la Ley de Protección de Datos Personales"),
    ("TUO Ley 27444", "Ley del Procedimiento Administrativo General"),
]

# Preguntas que la demo responde bien (pruebas de humo de la Fase 3) y una fuera del corpus.
EJEMPLOS = [
    "¿Cuál es el plazo máximo de un procedimiento de evaluación previa?",
    "¿Cuándo no se necesita el consentimiento del titular para tratar sus datos personales?",
    "¿Cuál es la finalidad del SINEACE?",
    "¿Qué órgano de la Sunedu ejerce la función de supervisión?",
    "¿Cuántos días de vacaciones le corresponden a un trabajador?",
]

AVISO = ("Este asistente orienta y no reemplaza la asesoría de un abogado. Verifique siempre el artículo citado y "
         "su vigencia: las normas están actualizadas al 01/12/2026. Las consultas no se guardan.")

FONTS = ("https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600"
         "&family=Public+Sans:wght@400;500;600;700&display=swap")

CSS = """
:root {
  --papel: #F7F8FA; --tinta: #1A2433; --pizarra: #5A6474; --linea: #D9DEE6;
  --sello: #23498A; --sello-suave: #E6EDF8; --ambar: #8A5300; --ambar-suave: #FDF3E1;
  --serif: 'Literata', Georgia, serif; --sans: 'Public Sans', system-ui, sans-serif;
}
body, gradio-app { background: var(--papel) !important; }
details summary { cursor: pointer; color: var(--sello); font-weight: 600; font-size: 0.92rem; margin-bottom: 1rem; }
details summary:focus-visible { outline: 3px solid #8FB0E8; outline-offset: 2px; }
.gradio-container { background: var(--papel) !important; font-family: var(--sans) !important;
  color: var(--tinta); max-width: 1180px !important; margin: 0 auto !important; }
.cabecera h1 { font-family: var(--serif); font-weight: 600; font-size: 2.1rem; line-height: 1.15;
  letter-spacing: -0.01em; margin: 0.4rem 0 0.35rem; color: var(--tinta); }
.cabecera p { font-size: 1.02rem; color: var(--pizarra); max-width: 62ch; margin: 0; line-height: 1.5; }
.panel-pregunta { gap: 14px !important; }
.panel-pregunta textarea { font-size: 1.05rem !important; line-height: 1.45 !important; }
#consultar { background: var(--sello) !important; color: #fff !important; border: none !important;
  font-weight: 600 !important; font-size: 1rem !important; }
#consultar:hover { background: #1B3A70 !important; }
#consultar:focus-visible, .ejemplo:focus-visible { outline: 3px solid #8FB0E8; outline-offset: 2px; }
.normas h3, .resultado h3 { font-size: 0.95rem; font-weight: 600; color: var(--pizarra); margin: 0 0 0.5rem; }
.normas { margin-top: 1.5rem; }
.normas ul { list-style: none; padding: 0; margin: 0; display: grid; gap: 0 1.5rem;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }
.normas li { padding: 0.45rem 0; border-top: 1px solid var(--linea); font-size: 0.9rem; line-height: 1.35; }
.normas li b { display: block; font-weight: 600; color: var(--tinta); }
.normas li span { color: var(--pizarra); }

.resultado { font-family: var(--sans); color: var(--tinta); }
.vacio { color: var(--pizarra); font-size: 1.02rem; line-height: 1.55; padding: 2.5rem 0.25rem; max-width: 52ch; }
.respuesta { font-family: var(--serif); font-size: 1.22rem; line-height: 1.65; margin: 0 0 0.75rem;
  max-width: 68ch; }
.cita { font-family: var(--sans); font-size: 0.82rem; font-weight: 600; color: var(--sello);
  background: var(--sello-suave); border-radius: 4px; padding: 0.1rem 0.4rem; white-space: nowrap; }
.meta { font-size: 0.85rem; color: var(--pizarra); margin: 0 0 1.75rem; }
.alerta { border-left: 4px solid var(--ambar); background: var(--ambar-suave); padding: 0.9rem 1.1rem;
  margin: 0 0 1.5rem; border-radius: 0 6px 6px 0; line-height: 1.5; }
.alerta strong { display: block; font-size: 1.05rem; margin-bottom: 0.25rem; }
.fuente { border-left: 3px solid var(--linea); padding: 0.2rem 0 0.2rem 1rem; margin: 0 0 1.4rem; }
.fuente.citada { border-left-color: var(--sello); }
.fuente header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.25rem 0.75rem; }
.fuente h4 { font-size: 1rem; font-weight: 700; margin: 0; }
.fuente .titulo { color: var(--pizarra); font-size: 0.92rem; }
.fuente .marca { font-size: 0.78rem; font-weight: 600; color: var(--sello); }
.fuente blockquote { font-family: var(--serif); font-size: 0.98rem; line-height: 1.7; margin: 0.2rem 0 0.3rem !important;
  padding: 0; border: none; color: #2E3746; max-width: 70ch; }
.similitud { font-size: 0.8rem; color: var(--pizarra); }
.aviso { font-size: 0.85rem; color: var(--pizarra); border-top: 1px solid var(--linea); padding-top: 0.9rem;
  margin-top: 0.5rem; max-width: 90ch; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

HEAD = f'<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="{FONTS}">'

_CITE_RE = re.compile(r"\[([^\[\]]+?)\]")


def e(text) -> str:
    return html.escape(str(text or ""))


def render_answer(text: str) -> str:
    """Escapa la respuesta del modelo y convierte cada [Norma, Artículo N] en una marca de cita."""
    return _CITE_RE.sub(lambda m: f'<span class="cita">{m.group(1)}</span>', e(text))


def render_sources(hits: list[dict], citations: list, tau: float | None) -> str:
    if not hits:
        return ""
    out = ["<h3>Artículos consultados</h3>"]
    for h in hits:
        cited = any(citation_is_correct([c], h["norm_short_title"], h["article_label"]) for c in citations)
        text, title = (h.get("text") or "").strip(), (h.get("article_title") or "").strip()
        if title and text.startswith(title):  # el fragmento repite el título del artículo al inicio
            text = text[len(title):].lstrip()
        words = text.split()
        body = " ".join(words[:120]) + (" …" if len(words) > 120 else "")
        sim = f"Similitud {h['score']:.3f}"
        if tau is not None and h["rank"] == 1:
            sim += f" (mínimo para responder: {tau:.3f})"
        out.append(
            f'<article class="fuente{" citada" if cited else ""}"><header>'
            f'<h4>{e(h["norm_short_title"])}, {e(h["article_label"])}</h4>'
            f'<span class="titulo">{e(h.get("article_title"))}</span>'
            + ('<span class="marca">Citado en la respuesta</span>' if cited else "")
            + f'</header><blockquote>{e(body)}</blockquote><div class="similitud">{sim}</div></article>')
    return "".join(out)


def render_result(r: dict, use_retrieval: bool, tau: float | None, seconds: float) -> str:
    hits = r["hits"]
    if r["refused_by_threshold"]:
        top = hits[0] if hits else None
        why = (f"El artículo más parecido ({e(top['norm_short_title'])}, {e(top['article_label'])}) tiene similitud "
               f"{top['score']:.3f} y el mínimo para responder es {tau:.3f}. Prefiere no responder antes que "
               "inventar.") if top else "No se recuperó ningún artículo."
        return (f'<div class="resultado"><div class="alerta"><strong>No encuentro esta información en las normas '
                f'indexadas.</strong>{why} Pruebe con otra pregunta sobre las 7 normas de la lista.</div>'
                f'<p class="meta">Respondido en {seconds:.1f} s</p>'
                f'<details><summary>Ver los artículos más parecidos</summary>{render_sources(hits, [], tau)}'
                '</details></div>')
    parts = ['<div class="resultado">']
    if not use_retrieval:
        parts.append('<div class="alerta"><strong>Respuesta sin consultar las normas.</strong>El modelo responde de '
                     'memoria: puede citar artículos que no existen o que no dicen eso. Marque "Buscar en las normas antes '
                     'de responder" para comparar.</div>')
    elif r["refused"]:
        parts.append('<div class="alerta"><strong>Los artículos recuperados no responden la pregunta.</strong>'
                     'El modelo leyó los artículos de abajo y no encontró la respuesta en ellos.</div>')
    if not r["refused"]:
        parts.append(f'<p class="respuesta">{render_answer(r["text"])}</p>')
    parts.append(f'<p class="meta">Respondido en {seconds:.1f} s</p>')
    parts.append(render_sources(hits, r["citations"], tau))
    parts.append("</div>")
    return "".join(parts)


EMPTY = ('<div class="resultado"><p class="vacio">Escriba una pregunta o elija un ejemplo. La respuesta aparece aquí, '
         'junto con los artículos de la norma que la respaldan.</p></div>')


def build_app(retriever_name: str = "dense", fake_generator: bool = False):
    import gradio as gr

    cfg = load_config()
    set_seed(cfg["seed"])
    chunks = load_chunks(cfg)
    retriever, _ = build_retriever(retriever_name, cfg, chunks)
    thr = cfg["_resolved"]["results_dir"] / "thresholds_val.json"
    tau = json.loads(thr.read_text(encoding="utf-8"))[retriever_name]["tau"] if thr.exists() else None
    gcfg = cfg["generation"]
    if fake_generator:  # solo para revisar la interfaz sin GPU
        from src.generation.generator import EchoGenerator as Gen

        generator = Gen()
    else:
        from src.generation.generator import HFGenerator

        generator = HFGenerator(gcfg["models"]["qwen"], gcfg["load_in_4bit"], gcfg["max_new_tokens"])
    rag = RAGSystem("rag", retriever, generator, k=gcfg["context_k"], tau=tau)
    baseline = RAGSystem("no_retrieval", generator=generator)

    def consultar(pregunta: str, usar: bool) -> str:
        if not (pregunta or "").strip():
            return ('<div class="resultado"><div class="alerta"><strong>Falta la pregunta.</strong>Escríbala en el '
                    'cuadro de la izquierda o elija un ejemplo.</div></div>')
        t0 = time.perf_counter()
        r = (rag if usar else baseline).answer(pregunta.strip())
        return render_result(r, usar, tau if usar else None, time.perf_counter() - t0)

    def responder(pregunta: str, usar: bool):
        """Endpoint de la Fase 3 (texto y tabla de fragmentos) para scripts/test_demo.py."""
        if not (pregunta or "").strip():
            return "Escriba una pregunta.", []
        r = (rag if usar else baseline).answer(pregunta)
        return r["text"], [[h["rank"], h["norm_short_title"], h["article_label"], round(h["score"], 4),
                            (h["text"] or "")[:300]] for h in r["hits"]]

    normas_html = ('<div class="normas"><h3>Normas que conoce</h3><ul>'
                   + "".join(f"<li><b>{e(c)}</b><span>{e(n)}</span></li>" for c, n in NORMAS) + "</ul></div>")

    style = {"css": CSS, "head": HEAD, "theme": gr.themes.Base()}
    gr6 = int(gr.__version__.split(".")[0]) >= 6  # Gradio 6 recibe el estilo en launch(); antes, en Blocks()
    with gr.Blocks(title="Asistente de normativa peruana", **({} if gr6 else style)) as demo:
        gr.HTML('<header class="cabecera"><h1>Asistente de normativa peruana</h1><p>Responde preguntas sobre '
                'educación universitaria, datos personales y procedimiento administrativo citando el artículo que '
                'lo respalda. Si la respuesta no está en sus 7 normas, lo dice.</p></header>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300, elem_classes="panel-pregunta"):
                pregunta = gr.Textbox(label="Su pregunta", lines=3, max_lines=6, autofocus=True,
                                      placeholder="Por ejemplo: ¿en cuántos días debe practicarse una notificación?")
                usar = gr.Checkbox(value=True, label="Buscar en las normas antes de responder",
                                   info="Desmárquelo para ver cómo responde el mismo modelo sin fuentes.")
                boton = gr.Button("Consultar", elem_id="consultar")
                gr.Examples(EJEMPLOS, inputs=pregunta, label="Ejemplos")
            with gr.Column(scale=7, min_width=320):
                salida = gr.HTML(EMPTY)
        gr.HTML(normas_html)
        gr.HTML(f'<p class="aviso">{AVISO}</p>')

        boton.click(consultar, [pregunta, usar], salida, api_name="consultar")
        pregunta.submit(consultar, [pregunta, usar], salida, api_name=False)
        # Endpoint oculto con la salida de la Fase 3 (lo usan las pruebas de humo).
        oculto_txt, oculto_tab = gr.Textbox(visible=False), gr.Dataframe(visible=False)
        gr.Button(visible=False).click(responder, [pregunta, usar], [oculto_txt, oculto_tab], api_name="responder")
    return demo, (style if gr6 else {})


def launch(retriever_name: str = "dense", fake_generator: bool = False, **kwargs):
    demo, style = build_app(retriever_name, fake_generator)
    return demo.queue(default_concurrency_limit=1).launch(**style, **kwargs)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="dense", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--fake-generator", action="store_true", help="generador falso para revisar la interfaz sin GPU")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    launch(a.retriever, a.fake_generator, share=a.share, server_port=a.port)
