from monitoring.drift import distribution_drift, level, performance_drift, psi, tvd


def test_psi_estable_y_desplazado():
    ref = list(range(100))
    assert abs(psi(ref, ref, bins=10)) < 1e-9
    shifted = [x + 100 for x in range(100)]
    assert psi(ref, shifted, bins=10) > 0.25


def test_tvd_identico_y_disjunto():
    assert tvd(["a", "b"], ["a", "b"]) == 0.0
    assert tvd(["a"] * 10, ["b"] * 10) == 1.0


def test_level_interpreta_umbrales():
    assert level(None, 0.1, 0.25) == "no_calculable"
    assert level(0.05, 0.1, 0.25) == "estable"
    assert level(0.15, 0.1, 0.25) == "revisar"
    assert level(0.30, 0.1, 0.25) == "accion"


def _rows(scores, style="literal"):
    return [
        {
            "answerable": True,
            "refused": False,
            "refused_by_threshold": False,
            "top_score": score,
            "question": "pregunta de prueba",
            "output": "respuesta de prueba",
            "norm_id": "N01",
            "style": style,
        }
        for score in scores
    ]


def test_distribution_drift_incluye_rechazo():
    ref = _rows([0.5, 0.6, 0.7, 0.8, 0.9])
    cur = _rows([0.1, 0.2, 0.3, 0.4, 0.5])
    cfg = {
        "deriva": {
            "bins": 5,
            "psi_medio": 0.1,
            "psi_alto": 0.25,
            "tvd_medio": 0.05,
            "tvd_alto": 0.15,
            "diferencia_rechazo_pp": 2.0,
            "minimo_n": 3,
            "caracteristicas": ["top_score", "estilo"],
        }
    }
    rows = {r["caracteristica"]: r for r in distribution_drift(ref, cur, cfg)}
    assert rows["top_score"]["nivel"] in {"revisar", "accion"}
    assert rows["estilo"]["nivel"] == "estable"
    assert rows["tasa_rechazo"]["nivel"] == "estable"


def test_performance_drift_detecta_caida():
    cfg = {
        "deriva": {},
        "umbrales": {"caida_max_pp": 5.0, "aumento_rechazo_indebido_max_pp": 3.0},
    }
    ref = {"cita_correcta_global": 0.80, "recall@5": 0.90, "MRR": 0.80, "rechazo_correcto": 1.0, "rechazo_indebido": 0.02}
    cur = {"cita_correcta_global": 0.50, "recall@5": 0.90, "MRR": 0.80, "rechazo_correcto": 1.0, "rechazo_indebido": 0.08}
    rows = {r["metrica"]: r for r in performance_drift(ref, cur, cfg)}
    assert rows["cita_correcta_global"]["nivel"] == "accion"
    assert rows["rechazo_indebido"]["nivel"] == "accion"
    assert rows["recall@5"]["nivel"] == "estable"
