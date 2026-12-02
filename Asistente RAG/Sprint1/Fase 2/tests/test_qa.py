from dataclasses import replace

from src.chunking import build_chunks
from src.config import load_settings
from src.qa import (
    ANSWER_REFUSAL,
    extract_answer,
    generate_qa,
    literal_question,
    paraphrase_question,
)
from src.segmentation import Article


def make_article(norm, order: int, label: str, title: str, text: str, chapter: str = "") -> Article:
    return Article(
        norm_id=norm.id,
        identifier=norm.identifier,
        norm_short_title=norm.short_title,
        source_tier=norm.source_tier,
        publication_date=norm.publication_date,
        order=order,
        article_label=label,
        article_number=label.split()[-1],
        article_title=title,
        title="",
        chapter=chapter,
        group_label=chapter or "Inicio",
        text=text,
        words=len(text.split()),
    )


def test_literal_question_uses_title_and_chapter():
    q = literal_question("Ley 1", "Artículo 2", "Definiciones", "texto")
    assert q == "¿Qué términos se definen en el Artículo 2 de la Ley 1?"
    q_chapter = literal_question("Ley 1", "Artículo 3", "", "texto", chapter="CAPÍTULO I")
    assert "CAPÍTULO I" in q_chapter
    assert paraphrase_question(q, 0) != q


def test_literal_question_for_disposiciones():
    q = literal_question("Ley 1", "DISPOSICIONES COMPLEMENTARIAS FINALES", "", "texto")
    assert q == "¿Qué establecen las Disposiciones Complementarias Finales de la Ley 1?"
    assert paraphrase_question(q, 0) == "¿Qué disponen las Disposiciones Complementarias Finales de la Ley 1?"


def test_extract_answer_respects_max_words():
    text = " ".join(f"palabra{i}" for i in range(200)) + "."
    answer = extract_answer(text, max_words=10)
    assert 0 < len(answer.split()) <= 10


def test_generate_qa_is_unique_and_links_sources():
    settings = load_settings(create_dirs=False)
    qa_cfg = dict(settings.qa)
    qa_cfg["target_total"] = 0

    norm1 = settings.norm_by_id("N01")
    norm4 = settings.norm_by_id("N04")
    text = "La presente norma regula la materia y establece obligaciones para las entidades."

    articles = [
        make_article(norm1, 0, "Artículo 1", "Objeto", text),
        make_article(norm4, 5, "Artículo 3", "", "Disponer la publicación de la resolución en el diario oficial.", ""),
        make_article(norm4, 6, "Artículo 3", "", "El reglamento regula la función de supervisión de la Sunedu.", "CAPÍTULO I"),
    ]
    chunks = []
    for art in articles:
        chunks.extend(build_chunks(art, settings.norm_by_id(art.norm_id), settings.chunking))

    pairs = generate_qa(replace(settings, qa=qa_cfg), chunks)
    questions = [p["question"].strip().lower() for p in pairs]
    assert len(questions) == len(set(questions))
    assert any(p["answerable"] for p in pairs)
    chunk_ids = {c["chunk_id"] for c in chunks}
    assert all(
        p["source_chunk_id"] in chunk_ids for p in pairs if p["answerable"]
    )
    assert all(
        p["answer"] == ANSWER_REFUSAL for p in pairs if not p["answerable"]
    )
