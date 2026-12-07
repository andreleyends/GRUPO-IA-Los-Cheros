import pytest

from monitoring.usage import aggregate_usage, read_usage_csv, render_markdown, validate_columns


def _rows():
    return [
        {
            "fecha": "2026-12-01",
            "total_consultas": "100",
            "rechazos": "10",
            "respondidas": "90",
            "latencia_p50_ms": "100",
            "latencia_p95_ms": "200",
            "top_score_p50": "0.88",
            "norma_mas_consultada": "N07",
        },
        {
            "fecha": "2026-12-02",
            "total_consultas": "100",
            "rechazos": "20",
            "respondidas": "80",
            "latencia_p50_ms": "120",
            "latencia_p95_ms": "300",
            "top_score_p50": "0.90",
            "norma_mas_consultada": "N07",
        },
    ]


def test_agrega_contadores_y_compara_rechazo():
    report = aggregate_usage(_rows(), window_days=7, baseline_refusal=0.08, max_delta_pp=5.0)
    assert report["estado"] == "advertencia"
    assert report["total_consultas"] == 200
    assert report["rechazos"] == 30
    assert report["tasa_rechazo"] == 0.15
    assert report["delta_pp"] == pytest.approx(7.0)
    assert report["norma_mas_frecuente"] == "N07"
    assert report["latencia_p95_max_ms"] == 300


def test_agregacion_sin_datos():
    report = aggregate_usage([], window_days=7)
    assert report["estado"] == "sin_datos"
    assert "No hay" in report["mensaje"]


def test_columnas_prohiben_texto_de_consultas():
    with pytest.raises(ValueError):
        validate_columns(["fecha", "total_consultas", "pregunta"])
    validate_columns(
        [
            "fecha",
            "total_consultas",
            "rechazos",
            "respondidas",
            "latencia_p50_ms",
            "latencia_p95_ms",
            "top_score_p50",
            "norma_mas_consultada",
        ]
    )


def test_markdown_sin_datos_no_falla():
    text = render_markdown({"estado": "sin_datos", "mensaje": "sin archivo"})
    assert "sin_datos" in text
    assert "Ley N.o 29733" in text


def test_lee_csv_con_bom(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text(
        "fecha,total_consultas,rechazos,respondidas,latencia_p50_ms,"
        "latencia_p95_ms,top_score_p50,norma_mas_consultada\n"
        "2026-12-06,10,1,9,900,1800,0.88,N07\n",
        encoding="utf-8-sig",
    )
    rows, headers = read_usage_csv(path)
    assert headers[0] == "fecha"
    assert rows[0]["rechazos"] == "1"
