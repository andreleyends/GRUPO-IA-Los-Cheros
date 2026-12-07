from monitoring.alerts import build_alerts, status_from_alerts
from monitoring.report import render_markdown


def test_alertas_priorizan_criticas_y_ordenan():
    threshold = [
        {"metrica": "cita_correcta_global", "categoria": "calidad", "valor": 0.50, "umbral": 0.65, "direccion": "min", "estado": "fail"},
        {"metrica": "MRR", "categoria": "recuperacion", "valor": 0.719, "umbral": 0.72, "direccion": "min", "estado": "warn"},
    ]
    drift = [
        {"caracteristica": "top_score", "metrica": "PSI", "valor": 0.40, "nivel": "accion"},
    ]
    performance = [
        {"metrica": "rechazo_indebido", "categoria": "seguridad", "delta_pp": 10.0, "nivel": "accion"},
    ]
    freshness = {"estado_antiguedad": "ok", "estado_integridad": "ok", "dias_desde_corte": 5, "fecha_corte": "2026-12-01"}
    alerts = build_alerts(threshold, drift, performance, freshness, [])
    assert alerts[0]["severidad"] == "critical"
    assert any(a["codigo"] == "UMBRAL_CITA_CORRECTA_GLOBAL" for a in alerts)
    assert status_from_alerts(threshold, alerts) == "critico"


def test_sin_alertas_es_ok():
    assert status_from_alerts([], []) == "ok"
    assert render_markdown(
        {
            "meta": {
                "fecha_ejecucion": "2026-12-06",
                "sistema": "rag_qwen",
                "recuperador": "dense",
                "umbral_rechazo": 0.849,
                "referencia": "validacion",
                "actual": "prueba",
                "n_referencia": 1,
                "n_actual": 1,
            },
            "estado_global": "ok",
            "resumen": {"alertas": 0, "criticas": 0, "advertencias": 0, "metricas_fuera_de_umbral": 0, "metricas_en_aviso": 0},
            "metricas": {
                "referencia": {},
                "actual": {},
                "umbrales": [],
                "desempeno": [],
            },
            "deriva": [],
            "frescura": {"estado_global": "ok", "hashes_locales_ok": True},
            "alertas": [],
            "subgrupos": [],
            "limitaciones": [],
        }
    ).startswith("# Fase 6")
