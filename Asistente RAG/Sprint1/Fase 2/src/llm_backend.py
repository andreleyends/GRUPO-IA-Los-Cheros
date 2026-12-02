"""Backend LLM opcional para generar preguntas de mayor calidad (OE1).

No se ejecuta por defecto. La Fase 1 plantea generar los pares con un LLM
distinto de los generadores evaluados; este módulo deja el punto de integración
listo. Se activa con ``--qa-backend llm`` y una de estas variables de entorno:

  * ``OPENAI_API_KEY``   (+ ``OPENAI_BASE_URL`` y ``OPENAI_MODEL`` opcionales)
  * ``OLLAMA_HOST``      (por defecto ``http://localhost:11434`` + ``OLLAMA_MODEL``)

Si no hay configuración, devuelve ``None`` y el pipeline usa el backend plantilla.
Este archivo se deja intencionalmente sin dependencias externas (solo stdlib).
"""
from __future__ import annotations

import json
import os
import urllib.request

from .config import Settings
from .qa import extract_answer


def _prompt(chunk: dict) -> str:
    return (
        "Eres un generador de preguntas para un corpus de normativa peruana. "
        "A partir del siguiente fragmento, escribe una pregunta en español cuya "
        "respuesta esté contenida en el fragmento y sea verificable. Devuelve solo la pregunta.\n\n"
        f"Norma: {chunk['norm_short_title']}\n"
        f"Artículo: {chunk['article_label']} {chunk.get('article_title') or ''}\n"
        f"Fragmento:\n{chunk['text'][:1500]}\n"
    )


def _call_openai(prompt: str) -> str:
    api_key = os.environ["OPENAI_API_KEY"]
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    payload = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.4}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def _call_ollama(prompt: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/generate", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["response"].strip()


def _backend():
    if os.environ.get("OPENAI_API_KEY"):
        return _call_openai
    if os.environ.get("OLLAMA_HOST") or os.environ.get("OLLAMA_MODEL"):
        return _call_ollama
    return None


def generate_qa_llm(settings: Settings, chunks: list[dict]) -> list[dict] | None:
    backend = _backend()
    if backend is None:
        return None
    max_answer_words = int(settings.qa["max_answer_words"])
    pairs: list[dict] = []
    for c in (c for c in chunks if c["chunk_index"] == 0):
        question = backend(_prompt(c))
        if not question:
            continue
        answer = extract_answer(c["text"], max_answer_words)
        for style, q in (("literal", question),):
            pairs.append(
                {
                    "qa_id": None,
                    "question": q,
                    "answer": answer,
                    "style": style,
                    "answerable": True,
                    "norm_id": c["norm_id"],
                    "identifier": c["identifier"],
                    "norm_short_title": c["norm_short_title"],
                    "article_label": c["article_label"],
                    "article_title": c["article_title"] or None,
                    "chapter": c["chapter"] or None,
                    "source_chunk_id": c["chunk_id"],
                    "source_excerpt": c["text"][:600],
                    "generation": "llm-v1",
                    "needs_review": True,
                }
            )
    for i, p in enumerate(pairs, start=1):
        p["qa_id"] = f"QA{i:05d}"
    return pairs
