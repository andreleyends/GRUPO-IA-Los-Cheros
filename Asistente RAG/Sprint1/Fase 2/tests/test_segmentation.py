from src.config import Norm
from src.segmentation import segment_norm


def make_norm(tier: str = "lpderecho") -> Norm:
    return Norm(
        id="N99",
        identifier="TEST-1",
        title="Norma de prueba",
        short_title="Test",
        rank="ley",
        source_tier=tier,
        publication_date="2020-01-01",
        file="test.md",
    )


BODY = """TÍTULO I
Disposiciones generales
CAPÍTULO I
Ámbito
Artículo 1.- Objeto
La presente ley regula la materia.
Artículo 2.- Definiciones
Se entiende por tratamiento toda operación sobre datos.
DISPOSICIONES COMPLEMENTARIAS FINALES
Única.- Vigencia
La presente norma entra en vigencia al día siguiente.
"""


def test_segment_ignores_titles_and_chapters():
    articles = segment_norm(BODY, make_norm(), {})
    assert [a.article_label for a in articles] == [
        "Artículo 1",
        "Artículo 2",
        "DISPOSICIONES COMPLEMENTARIAS FINALES",
    ]
    assert articles[0].article_title == "Objeto"
    assert articles[0].title == "TÍTULO I"
    assert articles[0].chapter == "CAPÍTULO I"
    assert articles[2].chapter == "DISPOSICIONES COMPLEMENTARIAS FINALES"


def test_segment_captures_inline_spij_content():
    body = (
        "TÍTULO PRELIMINAR\n"
        "Artículo I.- Disponer la publicación de la presente resolución en el diario oficial.\n"
        "Artículo II.- Ámbito\n"
        "La norma regula el procedimiento."
    )
    articles = segment_norm(body, make_norm("spij"), {})
    assert len(articles) == 2
    assert articles[0].article_label == "Artículo I"
    assert articles[0].article_title == ""
    assert "Disponer la publicación" in articles[0].text
    assert articles[1].article_number == "II"
    assert articles[1].article_title == "Ámbito"


def test_segment_falls_back_to_document_when_no_articles():
    articles = segment_norm("Texto introductorio sin artículos.", make_norm(), {})
    assert len(articles) == 1
    assert articles[0].article_label == "Documento"


def test_segment_drops_annex_document_title():
    body = (
        "DISPOSICIONES COMPLEMENTARIAS FINALES\n"
        "REGLAMENTO DEL PROCEDIMIENTO ADMINISTRATIVO SANCIONADOR A CARGO DEL SINEACE\n"
        "Artículo 1.- Objeto\n"
        "Establecer las disposiciones aplicables."
    )
    articles = segment_norm(body, make_norm(), {})
    assert [a.article_label for a in articles] == ["Artículo 1"]
