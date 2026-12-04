import pytest

from src.data import TestSetLocked, build_gold_map, gold_for, load_split
from src.generation.extractive import extractive_answer
from src.generation.generator import EchoGenerator
from src.generation.prompts import (REFUSAL, build_messages, citation_is_correct, is_refusal,
                                    parse_citations)
from src.rag import RAGSystem, calibrate_threshold
from src.retrieval.base import ChunkRetriever
from src.retrieval.bm25 import BM25Index

CHUNKS = [
    {"chunk_id": "N07-0141-00", "norm_id": "N07", "order": 141, "norm_short_title": "TUO Ley 27444",
     "article_label": "Artículo 142", "article_title": "Plazo máximo del procedimiento",
     "text": "El plazo que transcurra desde el inicio de un procedimiento hasta que sea dictada la resolución "
             "respectiva no puede exceder de treinta días hábiles. Rige salvo disposición distinta."},
    {"chunk_id": "N07-0141-01", "norm_id": "N07", "order": 141, "norm_short_title": "TUO Ley 27444",
     "article_label": "Artículo 142", "article_title": "Plazo máximo del procedimiento", "text": "Continuación."},
    {"chunk_id": "N01-0004-00", "norm_id": "N01", "order": 4, "norm_short_title": "Ley 29733",
     "article_label": "Artículo 5", "article_title": "Principio de finalidad",
     "text": "Los datos personales deben ser recopilados para una finalidad determinada, explícita y lícita."},
]
for c in CHUNKS:
    c["contextual_text"] = f"{c['norm_short_title']} — {c['article_label']}. {c['text']}"


def retriever():
    return ChunkRetriever("bm25", BM25Index().fit([c["contextual_text"] for c in CHUNKS]), CHUNKS,
                          "contextual_text")


def test_gold_includes_every_part_of_the_article():
    gm = build_gold_map(CHUNKS)
    qa = {"answerable": True, "source_chunk_id": "N07-0141-00"}
    assert gold_for(qa, gm) == {"N07-0141-00", "N07-0141-01"}
    assert gold_for({"answerable": False, "source_chunk_id": None}, gm) == set()


def test_test_split_is_locked():
    with pytest.raises(TestSetLocked):
        load_split({"_resolved": {}}, "test")


def test_prompts_include_refusal_rule_only_when_asked():
    hits = retriever().search("plazo", 1)
    with_rule = build_messages("¿plazo?", hits, True)
    without = build_messages("¿plazo?", hits, False)
    assert REFUSAL in with_rule[0]["content"] and REFUSAL not in without[0]["content"]
    assert "FRAGMENTOS" in with_rule[1]["content"] and "TUO Ley 27444, Artículo 142" in with_rule[1]["content"]
    assert "FRAGMENTOS" not in build_messages("¿plazo?", None)[1]["content"]


def test_citation_parsing_and_correctness():
    text = "El plazo es de treinta días hábiles [TUO Ley 27444, Artículo 142]. Otra [Ley 29733, Art. 5]."
    cites = parse_citations(text)
    assert cites == [("TUO Ley 27444", "Artículo 142"), ("Ley 29733", "Art. 5")]
    assert citation_is_correct(cites, "TUO Ley 27444", "Artículo 142")
    assert not citation_is_correct(cites, "TUO Ley 27444", "Artículo 14")
    assert not citation_is_correct([], "Ley 29733", "Artículo 5")


def test_refusal_detection():
    assert is_refusal(REFUSAL) and is_refusal("no encuentro esta informacion en las normas")
    assert not is_refusal("El plazo es de 30 días.")


def test_rag_threshold_refuses_low_scores():
    rag = RAGSystem("rag", retriever(), EchoGenerator(), k=2, tau=0.5)
    out = rag.answer("¿Cuánto cuesta el impuesto vehicular municipal?")
    assert out["refused"] and out["refused_by_threshold"] and out["text"] == REFUSAL
    ok = rag.answer("¿Cuál es el plazo máximo del procedimiento administrativo?")
    assert not ok["refused"] and ok["citations"][0] == ("TUO Ley 27444", "Artículo 142")


def test_no_retrieval_and_extractive_modes():
    a = RAGSystem("no_retrieval", generator=EchoGenerator()).answer("¿plazo?")
    assert a["hits"] == [] and a["text"] == "Respuesta sin fuentes."
    b = RAGSystem("extractive", retriever(), k=1).answer("¿cuántos días hábiles es el plazo del procedimiento?")
    assert "treinta días hábiles" in b["text"] and b["citations"] == [("TUO Ley 27444", "Artículo 142")]
    assert "plazo" in extractive_answer("plazo", retriever().search("plazo", 1))


def test_threshold_calibration_separates_classes():
    r = calibrate_threshold([5.0, 6.0, 7.0, 1.0, 2.0], [True, True, True, False, False])
    assert r["rechazo_correcto"] == 1.0 and r["rechazo_indebido"] == 0.0
    assert 2.0 < r["tau"] <= 5.0
    with pytest.raises(ValueError):
        calibrate_threshold([1.0, 2.0], [True, True])
