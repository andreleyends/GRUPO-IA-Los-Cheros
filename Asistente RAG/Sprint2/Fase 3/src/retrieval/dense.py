"""Recuperador denso: multilingual-e5 (Wang et al., 2024) + FAISS (Johnson et al., 2021).

- Los pasajes se codifican con el prefijo "passage: " y las preguntas con "query: ",
  como exige el modelo.
- Los vectores se normalizan, así el producto interno es la similitud coseno
  (IndexFlatIP = búsqueda exacta). Sin FAISS se usa numpy, con el mismo resultado.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DenseIndex:
    def __init__(self, model_name: str, batch_size: int = 32, query_prefix: str = "query: ",
                 passage_prefix: str = "passage: ", device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.device = device
        self._model = None
        self.emb: np.ndarray | None = None
        self.index = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # import diferido (torch)

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def fit(self, texts: list[str]) -> "DenseIndex":
        model = self._load_model()
        self.emb = model.encode(
            [self.passage_prefix + t for t in texts], batch_size=self.batch_size,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True,
        ).astype("float32")
        self._build_index()
        return self

    def _build_index(self) -> None:
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.emb.shape[1])
            self.index.add(self.emb)
        except ImportError:
            self.index = None

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load_model()
        return model.encode([self.query_prefix + query], normalize_embeddings=True,
                            convert_to_numpy=True).astype("float32")[0]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self.encode_query(query)
        k = min(k, len(self.emb))
        if self.index is not None:
            scores, ids = self.index.search(q[None, :], k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]
        s = self.emb @ q
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]

    # Caché del índice: evita recodificar el corpus en cada corrida.
    def save(self, directory: Path, fingerprint: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.emb)
        (directory / "meta.json").write_text(json.dumps(
            {"model": self.model_name, "n": int(len(self.emb)), "fingerprint": fingerprint}), encoding="utf-8")

    def try_load(self, directory: Path, fingerprint: str) -> bool:
        meta_p = directory / "meta.json"
        if not meta_p.exists():
            return False
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("model") != self.model_name or meta.get("fingerprint") != fingerprint:
            return False
        self.emb = np.load(directory / "embeddings.npy")
        self._build_index()
        return True
