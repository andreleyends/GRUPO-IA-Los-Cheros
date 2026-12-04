"""Sistema de preguntas y respuestas en sus tres modos.

- "no_retrieval": baseline A (el generador sin recuperación).
- "extractive":   baseline B (BM25 + oración extractiva).
- "rag":          recuperador + generador, con umbral de rechazo opcional.
"""
from __future__ import annotations

import time

from ..generation.extractive import extractive_answer
from ..generation.prompts import REFUSAL, build_messages, is_refusal, parse_citations


class RAGSystem:
    def __init__(self, mode: str = "rag", retriever=None, generator=None, k: int = 3,
                 tau: float | None = None, refusal_instruction: bool = True):
        if mode not in {"rag", "no_retrieval", "extractive"}:
            raise ValueError(f"Modo desconocido: {mode}")
        if mode != "no_retrieval" and retriever is None:
            raise ValueError("Este modo necesita un recuperador.")
        if mode != "extractive" and generator is None:
            raise ValueError("Este modo necesita un generador.")
        self.mode, self.retriever, self.generator = mode, retriever, generator
        self.k, self.tau, self.refusal_instruction = k, tau, refusal_instruction

    def answer(self, question: str) -> dict:
        out = {"hits": [], "retrieval_s": 0.0, "generation_s": 0.0, "refused_by_threshold": False,
               "prompt_tokens": 0, "new_tokens": 0, "top_score": None}
        if self.mode != "no_retrieval":
            t0 = time.perf_counter()
            out["hits"] = self.retriever.search(question, self.k)
            out["retrieval_s"] = time.perf_counter() - t0
            out["top_score"] = out["hits"][0]["score"] if out["hits"] else None
            if self.tau is not None and (out["top_score"] is None or out["top_score"] < self.tau):
                out.update(text=REFUSAL, refused_by_threshold=True)
                return self._finish(out)

        t0 = time.perf_counter()
        if self.mode == "extractive":
            out["text"] = extractive_answer(question, out["hits"])
        else:
            hits = None if self.mode == "no_retrieval" else out["hits"]
            gen = self.generator.generate(build_messages(question, hits, self.refusal_instruction))
            out.update(text=gen["text"], prompt_tokens=gen["prompt_tokens"], new_tokens=gen["new_tokens"])
        out["generation_s"] = time.perf_counter() - t0
        return self._finish(out)

    @staticmethod
    def _finish(out: dict) -> dict:
        out["refused"] = is_refusal(out["text"])
        out["citations"] = parse_citations(out["text"])
        return out
