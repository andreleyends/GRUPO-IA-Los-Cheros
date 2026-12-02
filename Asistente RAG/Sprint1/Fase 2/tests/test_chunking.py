from src.chunking import build_chunks, refine_group_ids
from src.config import Norm
from src.segmentation import Article

CFG = {"max_words": 300, "overlap_words": 60, "min_words": 8}


def make_norm() -> Norm:
    return Norm(
        id="N99",
        identifier="TEST-1",
        title="Norma de prueba",
        short_title="Test",
        rank="ley",
        source_tier="lpderecho",
        publication_date="2020-01-01",
        file="test.md",
    )


def make_article(text: str, order: int = 0) -> Article:
    return Article(
        norm_id="N99",
        identifier="TEST-1",
        norm_short_title="Test",
        source_tier="lpderecho",
        publication_date="2020-01-01",
        order=order,
        article_label=f"Artículo {order + 1}",
        article_number=str(order + 1),
        article_title="Objeto",
        title="",
        chapter="",
        group_label="Inicio",
        text=text,
        words=len(text.split()),
    )


def test_build_chunks_applies_overlap_and_ids():
    text = " ".join(f"palabra{i}" for i in range(700))
    chunks = build_chunks(make_article(text), make_norm(), CFG)
    assert len(chunks) == 3
    assert chunks[0]["chunk_id"] == "N99-0000-00"
    assert chunks[1]["chunk_id"] == "N99-0000-01"
    assert chunks[0]["words"] == 300
    assert chunks[0]["contextual_text"].startswith("Test — Artículo 1. Objeto")


def test_refine_group_ids_subdivides_large_groups():
    chunks = [
        {
            "chunk_id": f"N99-0000-{i:02d}",
            "group_id": "N99::inicio",
            "order": 0,
            "chunk_index": i,
        }
        for i in range(120)
    ]
    refine_group_ids(chunks, max_group_chunks=50)
    groups = {c["group_id"] for c in chunks}
    assert len(groups) == 3
    assert all(c["group_id"].startswith("N99::inicio::g") for c in chunks)
