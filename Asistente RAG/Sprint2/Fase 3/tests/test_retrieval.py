from src.retrieval.base import ChunkRetriever
from src.retrieval.bm25 import BM25Index
from src.retrieval.hybrid import HybridRRF
from src.retrieval.metrics import hit_at_k, reciprocal_rank, summarize
from src.retrieval.text import normalize, tokenize

DOCS = [
    "Ley 29733 — Artículo 5. Principio de finalidad. Los datos personales deben recopilarse para una finalidad determinada.",
    "Ley 30220 — Artículo 67. Consejo de Facultad. El Consejo de Facultad es el órgano de gobierno de la Facultad.",
    "TUO Ley 27444 — Artículo 142. Plazos máximos. El plazo para resolver un procedimiento es de treinta días hábiles.",
]


def test_normalize_and_tokenize_keep_numbers_and_drop_accents():
    assert normalize("Artículo ÚNICO") == "articulo unico"
    toks = tokenize("¿Qué dispone el Artículo 67 de la Ley 30220?")
    assert "67" in toks and "30220" in toks and "articulo" in toks
    assert "el" not in toks and "de" not in toks


def test_bm25_ranks_exact_match_first():
    idx = BM25Index().fit(DOCS)
    assert idx.search("plazo para resolver el procedimiento", 3)[0][0] == 2
    assert idx.search("consejo de facultad", 1)[0][0] == 1


def test_bm25_scores_zero_for_unknown_terms():
    idx = BM25Index().fit(DOCS)
    assert idx.search("impuesto predial municipal", 1)[0][1] == 0.0


def test_hybrid_rrf_fuses_rankings():
    class Fixed:
        def __init__(self, order):
            self.order = order

        def search(self, q, k):
            return [(i, 1.0) for i in self.order[:k]]

    h = HybridRRF([Fixed([0, 1, 2]), Fixed([1, 0, 2])], rrf_k=60, depth=3)
    top = [i for i, _ in h.search("x", 3)]
    assert top[:2] == [0, 1] and top[2] == 2  # 0 y 1 empatan en puntaje; desempate estable por id


def test_chunk_retriever_returns_metadata():
    chunks = [{"chunk_id": f"N0{i}-0000-00", "norm_id": f"N0{i}", "norm_short_title": "X",
               "article_label": "Artículo 1", "article_title": "", "text": t, "contextual_text": t}
              for i, t in enumerate(DOCS)]
    r = ChunkRetriever("bm25", BM25Index().fit(DOCS), chunks, "contextual_text")
    hit = r.search("finalidad de los datos personales", 1)[0]
    assert hit["chunk_id"] == "N00-0000-00" and hit["rank"] == 1 and hit["score"] > 0


def test_retrieval_metrics():
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0 and hit_at_k(["a", "b", "c"], {"c"}, 3) == 1
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0
    table = summarize([{"style": "literal", "ranked": ["a"], "gold": {"a"}},
                       {"style": "parafraseada", "ranked": ["b", "a"], "gold": {"a"}}], [1, 2])
    todas = table[table.subconjunto == "todas"].iloc[0]
    assert todas["recall@1"] == 0.5 and todas["recall@2"] == 1.0 and todas["MRR"] == 0.75
