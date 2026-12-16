"""Fase 5 · Interfaz de la demo (rediseño del Sprint 3).

Mismo sistema que la Fase 3 (denso e5 + FAISS, k = 3, τ de validación, Qwen2.5-1.5B): solo cambia la interfaz.
- La cita de la respuesta se marca y el artículo citado se resalta entre las fuentes.
- Si el sistema rechaza, explica por qué (similitud de la fuente más parecida frente al umbral τ).
- Mantiene el endpoint /responder de la Fase 3, para que scripts/test_demo.py siga funcionando.
- Muestra cada etapa: primero los artículos recuperados y luego la respuesta mientras se escribe.
- No guarda preguntas ni respuestas (Ley N.° 29733).

Uso (desde la carpeta Fase 5):
    python app/app.py                                  # demo real (GPU o CPU; publicada en Hugging Face)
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
from src.generation.prompts import (REFUSAL, build_messages, citation_is_correct, is_refusal,  # noqa: E402
                                    parse_citations)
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

AVISO = ("Este sistema orienta y no reemplaza la asesoría de un abogado. Verifique siempre el artículo citado y "
         "su vigencia: las normas están actualizadas al 01/12/2026. Las consultas no se guardan.")

FONTS = ("https://fonts.googleapis.com/css2?family=Libre+Caslon+Text:ital,wght@0,400;0,700;1,400"
         "&family=Public+Sans:wght@400;500;600;700&display=swap")

# Identidad jurídica: membrete azul noche con guilloché (el grabado de seguridad de títulos y billetes) y sello de
# latón; lacre de sello notarial para la acción y la cita. Los artículos van con el formato de El Peruano.
CSS = """
:root {
  --papel: #E9ECF1; --hoja: #FFFFFF; --tinta: #16213A; --noche: #121C33; --pizarra: #556072; --linea: #D6DAE2;
  --lacre: #7A1E2C; --lacre-hondo: #5E1521; --lacre-suave: #F7EBED; --laton: #7E5E22; --laton-claro: #CDA968;
  --laton-suave: #F7EFDD; --serif: 'Libre Caslon Text', Georgia, serif; --sans: 'Public Sans', system-ui, sans-serif;
}
body, gradio-app, .gradio-container { background: var(--papel) !important; }
.gradio-container { font-family: var(--sans) !important; color: var(--tinta); max-width: 1220px !important;
  margin: 0 auto !important; padding-top: 18px !important; }
footer { display: none !important; }

/* Membrete: la única pieza oscura de la página */
.membrete { position: relative; overflow: hidden; background: var(--noche); border-radius: 6px;
  padding: 2.1rem 2.4rem 1.9rem; display: flex; gap: 1.6rem; align-items: center;
  box-shadow: 0 10px 30px -18px rgba(18,28,51,0.7); }
.membrete::after { content: ""; position: absolute; inset: auto 0 0 0; height: 4px;
  background: linear-gradient(90deg, var(--lacre) 0 33%, var(--laton-claro) 33% 66%, var(--lacre) 66%); }
.membrete .guilloche { position: absolute; right: -90px; top: 50%; transform: translateY(-50%); width: 460px;
  height: 460px; opacity: 0.18; pointer-events: none; }
.membrete .emblema { flex: none; width: 84px; height: 84px; position: relative; }
.membrete .texto { position: relative; }
.membrete h1 { font-family: var(--serif); font-weight: 700; font-size: 2.5rem; line-height: 1.08; margin: 0 0 0.5rem;
  letter-spacing: -0.015em; }
.membrete p { font-size: 1.02rem; line-height: 1.55; max-width: 60ch; margin: 0; }
.membrete .datos { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; margin-top: 1rem; font-size: 0.86rem; }
.membrete .datos span { padding-left: 0.85rem; border-left: 2px solid var(--laton-claro); }
.membrete .datos b { font-family: var(--serif); font-size: 1.1rem; margin-right: 0.3rem; }

/* Panel de consulta */
.fila-principal { margin-top: 22px !important; gap: 22px !important; align-items: flex-start !important; }
.html-container { padding: 0 !important; }
#salida { padding: 0 !important; margin: 0 !important; border: none !important; background: transparent !important; }
.panel-pregunta { background: var(--hoja) !important; border: 1px solid var(--linea) !important;
  border-radius: 6px !important; padding: 1.4rem 1.4rem 1.1rem !important; gap: 14px !important;
  box-shadow: 0 1px 2px rgba(18,28,51,0.06), 0 8px 24px -16px rgba(18,28,51,0.25); }
.panel-pregunta .block, .panel-pregunta .form { background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important; }
.panel-pregunta span[data-testid="block-info"] { font-family: var(--serif) !important; font-size: 1.2rem !important;
  color: var(--tinta) !important; margin-bottom: 0.5rem !important; }
.panel-pregunta textarea { font-family: var(--serif) !important; font-size: 1.1rem !important; line-height: 1.55 !important;
  background: #FAFAFB !important; color: var(--tinta) !important; border: 1px solid var(--linea) !important;
  border-radius: 4px !important; padding: 0.8rem 0.9rem !important; }
.panel-pregunta textarea:focus { border-color: var(--lacre) !important; box-shadow: 0 0 0 3px var(--lacre-suave) !important; }
.panel-pregunta .label-text { color: var(--tinta) !important; font-weight: 500; }
.panel-pregunta .info-text { color: var(--pizarra) !important; font-size: 0.82rem !important; }
.panel-pregunta input[type=checkbox]:checked { background-color: var(--lacre) !important; border-color: var(--lacre) !important; }
#consultar { background: var(--lacre) !important; color: #fff !important; border: none !important; border-radius: 4px !important;
  font-weight: 600 !important; font-size: 1.02rem !important; padding: 0.8rem !important;
  box-shadow: 0 6px 16px -10px rgba(122,30,44,0.9) !important; transition: background 0.15s, transform 0.15s; }
#consultar:hover { background: var(--lacre-hondo) !important; }
#consultar:active { transform: translateY(1px); }
.ejemplos-titulo { font-family: var(--serif); font-style: italic; font-size: 1.05rem; margin: 0.5rem 0 0;
  padding-top: 1rem; border-top: 1px solid var(--linea); }
.ejemplo { justify-content: flex-start !important; text-align: left !important; background: transparent !important;
  border: 1px solid transparent !important; border-left: 2px solid var(--linea) !important; border-radius: 0 4px 4px 0 !important;
  box-shadow: none !important; padding: 0.5rem 0.7rem 0.5rem 0.8rem !important; font-weight: 400 !important;
  font-size: 0.93rem !important; line-height: 1.4 !important; color: var(--tinta) !important; min-height: 0 !important;
  transition: background 0.15s, border-color 0.15s; }
.ejemplo:hover { background: var(--lacre-suave) !important; border-left-color: var(--lacre) !important; color: var(--lacre-hondo) !important; }
#consultar:focus-visible, .ejemplo:focus-visible, details summary:focus-visible {
  outline: 3px solid #C98A95 !important; outline-offset: 2px; }
.nota-cpu { font-size: 0.85rem; line-height: 1.45; margin: 0; }

/* Hoja de resultado, con sello de agua */
.hoja { position: relative; overflow: hidden; background: var(--hoja); border: 1px solid var(--linea); border-radius: 6px;
  padding: 1.7rem 2rem 1.5rem; font-family: var(--sans); min-height: 420px;
  box-shadow: 0 1px 2px rgba(18,28,51,0.06), 0 8px 24px -16px rgba(18,28,51,0.25); }
.hoja > * { position: relative; }
.hoja .agua { position: absolute; right: -56px; bottom: -56px; width: 220px; height: 220px; opacity: 0.045; }
.hoja h3 { font-family: var(--serif); font-weight: 400; font-style: italic; font-size: 1.1rem; margin: 0 0 0.7rem;
  padding-bottom: 0.45rem; border-bottom: 1px solid var(--linea); }
.encabezado-respuesta { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  border-bottom: 1px solid var(--linea); margin-bottom: 0.9rem; padding-bottom: 0.45rem; }
.encabezado-respuesta h3 { border: none; margin: 0; padding: 0; }
.meta { font-size: 0.82rem; margin: 0; white-space: nowrap; }
.respuesta { font-family: var(--serif); font-size: 1.32rem; line-height: 1.7; margin: 0 0 1.8rem; max-width: 64ch; }
.cita { font-family: var(--sans); font-size: 0.8rem; font-weight: 600; background: var(--lacre-suave);
  border: 1px solid #E3C4C9; border-radius: 3px; padding: 0.1rem 0.45rem; white-space: nowrap; }
.alerta { border-left: 4px solid var(--laton); background: var(--laton-suave); padding: 1rem 1.2rem;
  margin: 0 0 1.3rem; border-radius: 0 4px 4px 0; line-height: 1.55; }
.alerta strong { display: block; font-family: var(--serif); font-size: 1.15rem; margin-bottom: 0.25rem; }

/* Vista inicial: cómo responde, en tres pasos */
.inicio h2 { font-family: var(--serif); font-weight: 400; font-size: 1.55rem; line-height: 1.3; margin: 0.2rem 0 1.4rem;
  max-width: 30ch; }
.inicio ol { list-style: none; padding: 0; margin: 0; counter-reset: paso; display: grid; gap: 1.1rem; }
.inicio li { counter-increment: paso; display: grid; grid-template-columns: 2.6rem 1fr; gap: 0.9rem; align-items: start;
  font-size: 0.98rem; line-height: 1.55; }
.inicio li::before { content: counter(paso); font-family: var(--serif); font-size: 1.15rem; color: var(--lacre);
  width: 2.3rem; height: 2.3rem; border: 1.5px solid var(--lacre); border-radius: 50%; display: grid; place-items: center; }
.inicio li b { display: block; font-weight: 600; margin-bottom: 0.1rem; }

/* Base legal, con el formato de El Peruano */
.fuente { padding: 0.95rem 0.9rem 1rem 1.15rem; border-left: 3px solid var(--linea); margin: 0 0 0.6rem;
  border-radius: 0 4px 4px 0; }
.fuente.citada { border-left-color: var(--lacre); background: linear-gradient(90deg, var(--lacre-suave), rgba(247,235,237,0) 70%); }
.fuente .norma { font-size: 0.82rem; font-weight: 600; margin: 0 0 0.35rem; }
.fuente .norma span { font-weight: 400; }
.fuente .articulo { font-family: var(--serif); font-size: 1.02rem; line-height: 1.72; margin: 0; max-width: 70ch; }
.fuente .articulo b { font-weight: 700; }
.fuente .pie { display: flex; flex-wrap: wrap; gap: 0.3rem 0.9rem; align-items: center; margin-top: 0.5rem; font-size: 0.8rem; }
.sello-cita { font-weight: 700; font-size: 0.74rem; border: 1.5px solid var(--lacre); border-radius: 999px;
  padding: 0.08rem 0.6rem; background: #fff; }
details summary { cursor: pointer; font-weight: 600; font-size: 0.92rem; margin-bottom: 0.9rem; }

/* Estados mientras responde */
.estado { display: flex; align-items: center; gap: 0.6rem; font-size: 0.92rem; margin: 0 0 1.1rem; }
.estado::before { content: ""; width: 0.8rem; height: 0.8rem; border-radius: 50%; flex: none;
  border: 2px solid var(--lacre); border-right-color: transparent; animation: girar 0.9s linear infinite; }
.cursor::after { content: "▍"; color: var(--lacre); animation: parpadeo 1s steps(1) infinite; }
@keyframes girar { to { transform: rotate(360deg); } }
@keyframes parpadeo { 50% { opacity: 0; } }

/* Fichas de normas y aviso */
.normas { margin-top: 2.2rem; }
.normas h3 { font-family: var(--serif); font-weight: 400; font-style: italic; font-size: 1.3rem; margin: 0 0 0.9rem; }
.normas ol { list-style: none; padding: 0; margin: 0; display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); counter-reset: norma; }
.normas li { counter-increment: norma; display: grid; grid-template-columns: 2.7rem 1fr; gap: 0.2rem;
  background: var(--hoja); border: 1px solid var(--linea); border-radius: 6px; padding: 0.85rem 1rem;
  font-size: 0.9rem; line-height: 1.4; }
.normas li::before { content: "N" counter(norma, decimal-leading-zero); font-family: var(--serif); font-size: 1rem;
  color: var(--laton); }
.normas li b { display: block; font-weight: 700; margin-bottom: 0.1rem; }
.aviso { display: flex; gap: 0.8rem; align-items: flex-start; font-size: 0.86rem; margin-top: 1.6rem;
  padding: 1rem 1.2rem; border: 1px solid var(--linea); border-left: 4px solid var(--tinta); border-radius: 0 6px 6px 0;
  background: rgba(255,255,255,0.55); line-height: 1.55; }
.aviso svg { flex: none; width: 20px; height: 20px; margin-top: 1px; }

/* Colores fijos aunque el navegador esté en modo oscuro */
.membrete h1, .membrete .datos b { color: #FFFFFF !important; }
.membrete p, .membrete .datos, .membrete .datos span { color: #C3CBDA !important; }
.hoja, .hoja p, .respuesta, .alerta, .alerta strong, .fuente .norma, .fuente .articulo, .inicio h2, .inicio li b,
.normas li b, .ejemplos-titulo, .aviso { color: var(--tinta) !important; }
.vacio, .meta, .hoja h3, .fuente .norma span, .fuente .pie, .normas h3, .normas li span, .inicio li,
.estado, .nota-cpu { color: var(--pizarra) !important; }
.cita, .sello-cita, details summary { color: var(--lacre) !important; }
@media (max-width: 720px) {
  .membrete { flex-direction: column; align-items: flex-start; gap: 0.9rem; padding: 1.5rem 1.3rem 1.5rem; }
  .membrete .emblema { width: 56px; height: 56px; } .membrete h1 { font-size: 1.75rem; }
  .membrete .guilloche { width: 340px; height: 340px; right: -150px; top: 30%; }
  .hoja { padding: 1.2rem 1.1rem; min-height: 0; } .respuesta { font-size: 1.18rem; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""


def _guilloche(color: str, n: int = 36) -> str:
    """Rosetón de elipses rotadas, como el grabado de seguridad de los documentos oficiales."""
    el = "".join(f'<ellipse cx="200" cy="200" rx="190" ry="70" transform="rotate({i * 180 / n:.1f} 200 200)"/>'
                 f'<ellipse cx="200" cy="200" rx="120" ry="38" transform="rotate({i * 180 / n + 2.5:.1f} 200 200)"/>'
                 for i in range(n))
    return (f'<svg class="guilloche" viewBox="0 0 400 400" aria-hidden="true" fill="none" stroke="{color}" '
            f'stroke-width="0.6">{el}<circle cx="200" cy="200" r="196"/><circle cx="200" cy="200" r="60"/></svg>')


def _emblema(color: str, cls: str) -> str:
    """Balanza dentro de un sello."""
    return (f'<svg class="{cls}" viewBox="0 0 64 64" aria-hidden="true" fill="none" stroke="{color}" stroke-width="1.6" '
            'stroke-linecap="round" stroke-linejoin="round"><circle cx="32" cy="32" r="30"/>'
            '<circle cx="32" cy="32" r="26" stroke-dasharray="1.5 2.5"/><path d="M32 16v30M24 47h16M19 21h26"/>'
            '<circle cx="32" cy="14" r="1.8"/><path d="M19 21l-6 13h12zM45 21l-6 13h12z"/>'
            '<path d="M13 34a6 3 0 0 0 12 0M39 34a6 3 0 0 0 12 0"/></svg>')


GUILLOCHE = _guilloche("#CDA968")
EMBLEMA = _emblema("#CDA968", "emblema")
AGUA = _emblema("#16213A", "agua")
ICONO_AVISO = ('<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="#16213A" stroke-width="1.8" '
               'stroke-linecap="round"><circle cx="12" cy="12" r="9.5"/><path d="M12 7.5v6M12 16.5v.01"/></svg>')

# El diseño es claro: si el navegador está en modo oscuro, Gradio pondría texto blanco sobre fondo claro.
FORCE_LIGHT = ("<script>(()=>{const u=new URL(location.href);if(u.searchParams.get('__theme')!=='light')"
               "{u.searchParams.set('__theme','light');location.replace(u.href);}})();</script>")
HEAD = (f'<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="{FONTS}">'
        + FORCE_LIGHT)

_CITE_RE = re.compile(r"\[([^\[\]]+?)\]")


def e(text) -> str:
    return html.escape(str(text or ""))


def render_answer(text: str) -> str:
    """Escapa la respuesta del modelo y convierte cada [Norma, Artículo N] en una marca de cita."""
    return _CITE_RE.sub(lambda m: f'<span class="cita">{m.group(1)}</span>', e(text))


NOMBRE_NORMA = dict(NORMAS)


def render_sources(hits: list[dict], citations: list, tau: float | None) -> str:
    """Base legal con el formato de El Peruano: "Artículo 6.- Título" seguido del texto."""
    if not hits:
        return ""
    out = ["<h3>Base legal consultada</h3>"]
    for h in hits:
        cited = any(citation_is_correct([c], h["norm_short_title"], h["article_label"]) for c in citations)
        text, title = (h.get("text") or "").strip(), (h.get("article_title") or "").strip()
        if title and text.startswith(title):  # el fragmento repite el título del artículo al inicio
            text = text[len(title):].lstrip(" .-")
        words = text.split()
        body = " ".join(words[:120]) + (" …" if len(words) > 120 else "")
        sim = f"Similitud {h['score']:.3f}"
        if tau is not None and h["rank"] == 1:
            sim += f" (mínimo para responder: {tau:.3f})"
        nombre = NOMBRE_NORMA.get(h["norm_short_title"])
        out.append(
            f'<article class="fuente{" citada" if cited else ""}">'
            f'<p class="norma">{e(h["norm_short_title"])}' + (f' <span>{e(nombre)}</span>' if nombre else "") + "</p>"
            f'<p class="articulo"><b>{e(h["article_label"])}.-</b> ' + (f"<i>{e(title)}.</i> " if title else "")
            + f'{e(body)}</p><div class="pie"><span>{sim}</span>'
            + ('<span class="sello-cita">Citado en la respuesta</span>' if cited else "") + "</div></article>")
    return "".join(out)


def encabezado(seconds: float | None = None) -> str:
    meta = f'<p class="meta">Respondido en {seconds:.1f} s</p>' if seconds is not None else ""
    return f'<div class="encabezado-respuesta"><h3>Respuesta</h3>{meta}</div>'


def render_result(r: dict, use_retrieval: bool, tau: float | None, seconds: float) -> str:
    hits = r["hits"]
    if r["refused_by_threshold"]:
        top = hits[0] if hits else None
        why = (f"El artículo más parecido ({e(top['norm_short_title'])}, {e(top['article_label'])}) tiene similitud "
               f"{top['score']:.3f} y el mínimo para responder es {tau:.3f}. Prefiere no responder antes que "
               "inventar.") if top else "No se recuperó ningún artículo."
        return (f'<div class="resultado hoja">{AGUA}{encabezado(seconds)}<div class="alerta"><strong>No encuentro esta '
                f'información en las normas indexadas.</strong>{why} Pruebe con otra pregunta sobre las 7 normas de la '
                f'lista.</div><details><summary>Ver los artículos más parecidos</summary>{render_sources(hits, [], tau)}'
                '</details></div>')
    parts = [f'<div class="resultado hoja">{AGUA}{encabezado(seconds)}']
    if not use_retrieval:
        parts.append('<div class="alerta"><strong>Respuesta sin consultar las normas.</strong>El modelo responde de '
                     'memoria: puede citar artículos que no existen o que no dicen eso. Marque "Buscar en las normas antes '
                     'de responder" para comparar.</div>')
    elif r["refused"]:
        parts.append('<div class="alerta"><strong>Los artículos recuperados no responden la pregunta.</strong>'
                     'El modelo leyó los artículos de abajo y no encontró la respuesta en ellos.</div>')
    if not r["refused"]:
        parts.append(f'<p class="respuesta">{render_answer(r["text"])}</p>')
    parts.append(render_sources(hits, r["citations"], tau))
    parts.append("</div>")
    return "".join(parts)


EMPTY = (f'<div class="resultado hoja inicio">{AGUA}<h2>Escriba su consulta o elija un ejemplo. Así la responde:</h2><ol>'
         '<li><div><b>Busca en las 7 normas</b>Encuentra los 3 artículos más parecidos a su pregunta.</div></li>'
         '<li><div><b>Decide si puede responder</b>Si ningún artículo se parece lo suficiente, lo dice en lugar de '
         'inventar.</div></li>'
         '<li><div><b>Responde citando el artículo</b>La cita aparece resaltada y el texto del artículo queda abajo '
         'para que lo verifique.</div></li></ol></div>')


def render_progress(status: str, text: str, hits: list[dict], tau: float | None) -> str:
    """Vista mientras se responde: estado, respuesta parcial y los artículos ya recuperados."""
    answer = f'<p class="respuesta cursor">{e(text)}</p>' if text else ""
    return (f'<div class="resultado hoja" aria-busy="true">{AGUA}{encabezado()}'
            f'<p class="estado" role="status">{e(status)}</p>{answer}'
            f'{render_sources(hits, [], tau)}</div>')


def stream_text(generator, messages: list[dict]):
    """Genera token a token con la misma decodificación que HFGenerator.generate (greedy, mismo prompt y
    max_new_tokens), así el texto final es el mismo; solo cambia que se muestra mientras se escribe."""
    if not hasattr(generator, "max_new_tokens"):  # EchoGenerator (ensayo sin modelo)
        yield generator.generate(messages)["text"]
        return
    import threading

    import torch
    from transformers import TextIteratorStreamer

    if generator.model is None:
        generator.load()
    tok, model = generator.tok, generator.model
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**enc, max_new_tokens=generator.max_new_tokens, do_sample=False, pad_token_id=pad,
                  streamer=streamer)
    threading.Thread(target=torch.no_grad()(model.generate), kwargs=kwargs, daemon=True).start()
    text = ""
    for piece in streamer:
        text += piece
        yield text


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
    k = gcfg["context_k"]

    import torch

    cpu = not fake_generator and not torch.cuda.is_available()
    if not fake_generator:  # carga el modelo y el índice al arrancar, no en la primera consulta
        generator.load()
    retriever.search("calentamiento", 1)

    def consultar(pregunta: str, usar: bool):
        """Mismos pasos que RAGSystem.answer (recuperar, umbral τ, generar), pero mostrando cada etapa."""
        q = (pregunta or "").strip()
        if not q:
            yield ('<div class="resultado hoja"><div class="alerta"><strong>Falta la pregunta.</strong>Escríbala en el '
                   'cuadro de la izquierda o elija un ejemplo.</div></div>')
            return
        t0 = time.perf_counter()
        hits, t = [], tau if usar else None
        if usar:
            yield render_progress("Buscando en las 7 normas…", "", [], t)
            hits = retriever.search(q, k)
            top = hits[0]["score"] if hits else None
            if tau is not None and (top is None or top < tau):
                r = {"hits": hits, "text": REFUSAL, "refused_by_threshold": True, "refused": True, "citations": []}
                yield render_result(r, True, tau, time.perf_counter() - t0)
                return
        espera = " Sin GPU tarda alrededor de un minuto." if cpu else ""
        yield render_progress("Redactando la respuesta…" + espera, "", hits, t)
        text = ""
        for text in stream_text(generator, build_messages(q, hits if usar else None)):
            yield render_progress("Redactando la respuesta…", text, hits, t)
        text = text.strip()
        r = {"hits": hits, "text": text, "refused_by_threshold": False, "refused": is_refusal(text),
             "citations": parse_citations(text)}
        yield render_result(r, usar, t, time.perf_counter() - t0)

    def responder(pregunta: str, usar: bool):
        """Endpoint de la Fase 3 (texto y tabla de fragmentos) para scripts/test_demo.py."""
        if not (pregunta or "").strip():
            return "Escriba una pregunta.", []
        r = (rag if usar else baseline).answer(pregunta)
        return r["text"], [[h["rank"], h["norm_short_title"], h["article_label"], round(h["score"], 4),
                            (h["text"] or "")[:300]] for h in r["hits"]]

    normas_html = ('<div class="normas"><h3>Normas que conoce</h3><ol>'
                   + "".join(f"<li><div><b>{e(c)}</b><span>{e(n)}</span></div></li>" for c, n in NORMAS) + "</ol></div>")

    style = {"css": CSS, "head": HEAD, "theme": gr.themes.Base()}
    gr6 = int(gr.__version__.split(".")[0]) >= 6  # Gradio 6 recibe el estilo en launch(); antes, en Blocks()
    with gr.Blocks(title="Sistema inteligente RAG de normativa peruana", **({} if gr6 else style)) as demo:
        gr.HTML(f'<header class="membrete">{GUILLOCHE}{EMBLEMA}<div class="texto"><h1>Sistema inteligente RAG de normativa peruana</h1>'
                '<p>Responde preguntas sobre educación universitaria, datos personales y procedimiento administrativo '
                'citando el artículo que lo respalda. Si la respuesta no está en sus normas, lo dice.</p>'
                f'<div class="datos"><span><b>{len(NORMAS)}</b>normas peruanas</span>'
                f'<span><b>{len(chunks)}</b>fragmentos indexados</span>'
                '<span><b>01/12/2026</b>fecha de corte</span></div></div></header>')
        with gr.Row(equal_height=False, elem_classes="fila-principal"):
            with gr.Column(scale=5, min_width=300, elem_classes="panel-pregunta"):
                pregunta = gr.Textbox(label="Su pregunta", lines=3, max_lines=6, autofocus=True,
                                      placeholder="Por ejemplo: ¿en cuántos días debe practicarse una notificación?")
                usar = gr.Checkbox(value=True, label="Buscar en las normas antes de responder",
                                   info="Desmárquelo para ver cómo responde el mismo modelo sin fuentes.")
                boton = gr.Button("Consultar", elem_id="consultar")
                if cpu:
                    gr.HTML('<p class="nota-cpu">Este servidor gratuito no tiene GPU: la búsqueda es inmediata, pero '
                            'la redacción tarda alrededor de un minuto. Las preguntas fuera de las normas se '
                            'rechazan al instante.</p>')
                gr.HTML('<p class="ejemplos-titulo">Consultas de ejemplo</p>')
                ejemplos = [(q, gr.Button(q, elem_classes="ejemplo", size="sm")) for q in EJEMPLOS]
            with gr.Column(scale=7, min_width=320):
                salida = gr.HTML(EMPTY, elem_id="salida")
        gr.HTML(normas_html)
        gr.HTML(f'<div class="aviso">{ICONO_AVISO}<p style="margin:0">{AVISO}</p></div>')

        boton.click(consultar, [pregunta, usar], salida, api_name="consultar", show_progress="hidden")
        pregunta.submit(consultar, [pregunta, usar], salida, api_name=False, show_progress="hidden")
        for q, b in ejemplos:  # el ejemplo llena la pregunta y consulta de una vez
            b.click(lambda q=q: q, None, pregunta, api_name=False).then(
                consultar, [pregunta, usar], salida, api_name=False, show_progress="hidden")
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
