from monitoring.config import load_config
from monitoring.metrics import (
    evaluate_thresholds,
    generation_metrics,
    quantile,
    retrieval_metrics,
)


def _row(**overrides):
    base = {
        "system": "rag_qwen",
        "answerable": True,
        "refused": False,
        "refused_by_threshold": False,
        "cita_correcta": True,
        "top_score": 0.9,
        "question": "una pregunta de prueba",
        "output": "una respuesta de prueba",
        "retrieval_s": 0.01,
        "generation_s": 0.02,
        "norm_id": "N01",
        "style": "literal",
        "qa_id": "Q1",
    }
    base.update(overrides)
    return base


def test_generation_metrics_calcula_tasas_y_cita_global():
    rows = [
        _row(qa_id="Q1"),
        _row(qa_id="Q2", cita_correcta=False),
        _row(qa_id="Q3", refused=True),
        _row(qa_id="Q4", answerable=False, refused=True, cita_correcta=None),
        _row(qa_id="Q5", answerable=False, refused=False, cita_correcta=None),
    ]
    m = generation_metrics(rows)
    assert m["n_con_respuesta"] == 3
    assert m["n_sin_respuesta"] == 2
    assert m["rechazo_correcto"] == 0.5
    assert abs(m["rechazo_indebido"] - 1 / 3) < 1e-9
    assert m["alucinacion"] == 0.5
    assert m["cita_correcta_respondidas"] == 0.5
    assert abs(m["cita_correcta_global"] - 1 / 3) < 1e-9


def test_generation_metrics_une_calidad_por_qa_id():
    rows = [_row(qa_id="Q1"), _row(qa_id="Q2")]
    quality = [
        {"system": "rag_qwen", "qa_id": "Q1", "rougeL": 0.5, "bertscore": 0.8, "fidelidad": 1.0, "respaldada": True},
        {"system": "rag_qwen", "qa_id": "Q2", "rougeL": 0.7, "bertscore": 0.9, "fidelidad": 0.0, "respaldada": False},
    ]
    m = generation_metrics(rows, quality_rows=quality)
    assert m["n_calidad"] == 2
    assert m["rougeL"] == 0.6
    assert m["fidelidad"] == 0.5
    assert m["respaldada"] == 0.5


def test_retrieval_metrics_por_estilo():
    rows = [
        {"retriever": "dense", "style": "literal", "hit@1": True, "hit@3": True, "hit@5": True, "hit@10": True, "rr": 1.0},
        {"retriever": "dense", "style": "literal", "hit@1": False, "hit@3": True, "hit@5": True, "hit@10": True, "rr": 0.5},
        {"retriever": "dense", "style": "parafraseada", "hit@1": False, "hit@3": False, "hit@5": True, "hit@10": True, "rr": 0.25},
    ]
    m = retrieval_metrics(rows, "dense")
    assert m["n"] == 3
    assert abs(m["recall@1"] - 1 / 3) < 1e-9
    assert m["recall@5"] == 1.0
    assert abs(m["MRR"] - 1.75 / 3) < 1e-9
    assert m["por_estilo"]["literal"]["n"] == 2


def test_retrieval_metrics_excluye_preguntas_sin_respuesta():
    rows = [
        {"retriever": "dense", "answerable": True, "style": "literal", "hit@1": True, "hit@3": True, "hit@5": True, "hit@10": True, "rr": 1.0},
        {"retriever": "dense", "answerable": False, "style": "literal", "hit@1": False, "hit@3": False, "hit@5": False, "hit@10": False, "rr": 0.0},
    ]
    m = retrieval_metrics(rows, "dense")
    assert m["n"] == 1
    assert m["recall@5"] == 1.0


def test_quantile_interpola():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile([], 0.5) is None


def test_evaluate_thresholds_marca_fuera_de_rango():
    cfg = load_config()
    metrics = {
        "recall@5": 0.10,
        "MRR": 0.90,
        "rechazo_correcto": 0.10,
        "rechazo_indebido": 0.50,
        "cita_correcta_global": 0.90,
        "fidelidad": 0.90,
        "latencia_total_p95_ms": 1000,
        "vram_pico_mb": 1000,
        "alucinacion": 0.50,
    }
    rows = {r["metrica"]: r for r in evaluate_thresholds(metrics, cfg)}
    assert rows["recall@5"]["estado"] == "fail"
    assert rows["rechazo_indebido"]["estado"] == "fail"
    assert rows["alucinacion"]["estado"] == "fail"
    assert rows["MRR"]["estado"] == "ok"
