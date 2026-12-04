"""Prompts con cita obligatoria y regla de rechazo, y lectura de citas en la respuesta."""
from __future__ import annotations

import re

from ..retrieval.text import normalize

REFUSAL = "No encuentro esta información en las normas indexadas."

SYSTEM_RAG = (
    "Eres un asistente que orienta sobre normativa peruana. No eres abogado y no reemplazas la asesoría legal.\n"
    "Responde en español, en máximo 4 oraciones, usando SOLO la información de los FRAGMENTOS.\n"
    "Al final de cada oración cita la fuente entre corchetes copiando el encabezado del fragmento que usaste, "
    "con el nombre real de la norma y el número del artículo. Ejemplo: si usaste el fragmento "
    "\"[2] Ley 29733, Artículo 5\", escribe [Ley 29733, Artículo 5].\n"
    "No inventes artículos, plazos ni requisitos."
)
REFUSAL_RULE = f'Si los FRAGMENTOS no contienen la respuesta, responde exactamente: "{REFUSAL}"'

SYSTEM_NO_RETRIEVAL = (
    "Eres un asistente que orienta sobre normativa peruana. No eres abogado y no reemplazas la asesoría legal.\n"
    "Responde en español, en máximo 4 oraciones.\n"
    "Si conoces la norma y el artículo que respaldan tu respuesta, cítalos entre corchetes con el nombre real "
    "de la norma y el número del artículo, por ejemplo [Ley 29733, Artículo 5]."
)


def format_fragments(hits: list[dict], max_words: int = 220) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        words = (h.get("text") or "").split()
        body = " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")
        title = f" ({h['article_title']})" if h.get("article_title") else ""
        blocks.append(f"[{i}] {h['norm_short_title']}, {h['article_label']}{title}\n{body}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[dict] | None = None, refusal_instruction: bool = True) -> list[dict]:
    """hits=None -> baseline A (sin recuperación)."""
    if hits is None:
        return [{"role": "system", "content": SYSTEM_NO_RETRIEVAL},
                {"role": "user", "content": f"PREGUNTA: {question}"}]
    system = SYSTEM_RAG + ("\n" + REFUSAL_RULE if refusal_instruction else "")
    user = (f"FRAGMENTOS:\n{format_fragments(hits)}\n\nPREGUNTA: {question}\n\n"
            "Recuerda: termina tu respuesta con la cita entre corchetes del fragmento usado, "
            "por ejemplo [Ley 29733, Artículo 5].")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*((?:Art(?:[íi]culo|\.)|Disposici[óo]n)[^\]]*)\]", re.IGNORECASE)
_ART_NUM_RE = re.compile(r"(\d+(?:-[a-z])?|[ivxlc]+)\b")


def parse_citations(text: str) -> list[tuple[str, str]]:
    """'[Ley 29733, Artículo 5]' -> [('Ley 29733', 'Artículo 5')]."""
    return [(m.group(1).strip(), m.group(2).strip()) for m in _CITATION_RE.finditer(text or "")]


def is_refusal(text: str) -> bool:
    return normalize("No encuentro esta información") in normalize(text or "")


def _article_number(label: str) -> str | None:
    m = _ART_NUM_RE.search(normalize(label).replace("articulo", " "))
    return m.group(1) if m else None


def citation_is_correct(citations: list[tuple[str, str]], norm_short_title: str, article_label: str) -> bool:
    """Exactitud de cita: alguna cita nombra la norma y el número de artículo correctos."""
    if not citations or not norm_short_title or not article_label:
        return False
    norm_tokens = set(_ART_NUM_RE.findall(normalize(norm_short_title))) or {normalize(norm_short_title)}
    target = _article_number(article_label)
    for norma, articulo in citations:
        norma_n = normalize(norma)
        if any(tok in norma_n for tok in norm_tokens) and _article_number(articulo) == target:
            return True
    return False
