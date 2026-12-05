"""Fase 4 · Métricas de calidad de la respuesta (H1): ROUGE-L, BERTScore-F1 y fidelidad con NLI.

Por cada respuesta a una pregunta CON respuesta:
    rougeL      F1 de la subsecuencia común más larga frente a la respuesta de referencia (sin las citas).
    bertscore   BERTScore-F1 (bert-base-multilingual-cased, idioma "es") frente a la referencia.
    fidelidad   % de afirmaciones (oraciones) respaldadas por el artículo FUENTE según un modelo NLI
                multilingüe: una oración está respaldada si algún fragmento del artículo la implica (entailment).
                Se compara contra el artículo fuente, no contra lo recuperado, para que A (sin recuperación)
                y el RAG se midan con la misma vara.
Una respuesta rechazada cuenta 0 en fidelidad y "respaldada" (no aporta información verificable).

Uso:
    python scripts/quality_metrics.py                        # GPU (Colab): las tres métricas
    python scripts/quality_metrics.py --no-bertscore --no-nli --split val --out <dir>   # ensayo en CPU
Salida: results/quality_<split>.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from _common import read_jsonl, setup

from src.data import build_gold_map, load_chunks  # noqa: E402
from src.retrieval.text import normalize  # noqa: E402

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
BERT_LANG = "es"
_CITE_RE = re.compile(r"\[[^\]]*\]")
_SENT_RE = re.compile(r"(?<=[.!?;])\s+")


def strip_citations(text: str) -> str:
    return _CITE_RE.sub("", text or "").strip()


def rouge_l_f1(candidate: str, reference: str) -> float:
    c, r = re.findall(r"\w+", normalize(candidate)), re.findall(r"\w+", normalize(reference))
    if not c or not r:
        return 0.0
    prev = [0] * (len(r) + 1)  # LCS con programación dinámica, una fila a la vez
    for tc in c:
        cur = [0]
        for j, tr in enumerate(r, start=1):
            cur.append(prev[j - 1] + 1 if tc == tr else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)


def claims(text: str) -> list[str]:
    """Afirmaciones = oraciones de al menos 4 palabras, sin citas."""
    return [s.strip() for s in _SENT_RE.split(strip_citations(text)) if len(s.split()) >= 4]


class NLIJudge:
    def __init__(self, model_id: str = NLI_MODEL, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]
        self.batch_size = batch_size

    def entailed(self, premises: list[str], hypotheses: list[str]) -> list[bool]:
        out = []
        for i in range(0, len(premises), self.batch_size):
            enc = self.tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size], truncation="only_first",
                           max_length=512, padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                pred = self.model(**enc).logits.argmax(-1).tolist()
            out += [p == self.entail for p in pred]
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--input", default=None, help="jsonl de generación (por defecto results/generation_<split>.jsonl)")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--no-nli", action="store_true")
    a = ap.parse_args()

    cfg = setup(a.out)
    res = cfg["_resolved"]["results_dir"]
    rows = [r for r in read_jsonl(Path(a.input) if a.input else res / f"generation_{a.split}.jsonl")
            if r["answerable"]]
    if not rows:
        raise SystemExit("No hay respuestas: corra primero scripts/run_test.py --stage generation")
    print(f"{len(rows)} respuestas a preguntas con respuesta")
    out = [{"system": r["system"], "qa_id": r["qa_id"], "refused": r["refused"],
            "rougeL": rouge_l_f1(strip_citations(r["output"]), r["reference"])} for r in rows]

    if not a.no_bertscore:
        from bert_score import score

        _, _, f1 = score([strip_citations(r["output"]) or r["output"] for r in rows], [r["reference"] for r in rows],
                         lang=BERT_LANG, batch_size=32, verbose=True)
        for o, f in zip(out, f1.tolist()):
            o["bertscore"] = f

    if not a.no_nli:
        chunks = load_chunks(cfg)
        text_by_id = {c["chunk_id"]: c["text"] for c in chunks}
        gold_map = build_gold_map(chunks)
        judge = NLIJudge()
        pairs, owners = [], []  # (premisa, afirmación) y a qué (respuesta, afirmación) pertenece
        for i, r in enumerate(rows):
            cl = [] if r["refused"] else claims(r["output"])
            out[i]["n_afirmaciones"] = len(cl)
            gold = sorted(gold_map.get(r.get("source_chunk_id") or "", set()))
            for j, c in enumerate(cl):
                for cid in gold:
                    pairs.append((text_by_id[cid], c))
                    owners.append((i, j))
        flags = judge.entailed([p for p, _ in pairs], [h for _, h in pairs])
        supported: dict[tuple[int, int], bool] = {}
        for owner, ok in zip(owners, flags):
            supported[owner] = supported.get(owner, False) or ok
        for i, o in enumerate(out):
            n = o["n_afirmaciones"]
            n_ok = sum(supported.get((i, j), False) for j in range(n))
            o["n_respaldadas"] = n_ok
            o["fidelidad"] = n_ok / n if n else 0.0
            o["respaldada"] = bool(n) and n_ok == n

    path = res / f"quality_{a.split}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    import pandas as pd

    cols = [c for c in ("rougeL", "bertscore", "fidelidad", "respaldada") if c in out[0]]
    print(pd.DataFrame(out).groupby("system")[cols].mean().round(3).to_string())
    print(f"→ {path}")


if __name__ == "__main__":
    main()
