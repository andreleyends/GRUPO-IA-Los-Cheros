from datetime import date
from pathlib import Path

from monitoring.freshness import freshness_report
from monitoring.io_utils import sha256_file


def _cfg(tmp_path: Path, cutoff="2026-12-01"):
    return {
        "corte_corpus": cutoff,
        "_paths": {
            "manifiesto": tmp_path / "manifest.json",
            "raw_dir": tmp_path / "raw",
        },
        "frescura": {"max_dias": 180, "aviso_dias": 90, "verificar_remoto": False, "timeout_s": 1},
    }


def _preparar(tmp_path: Path, contenido: bytes = b"norma"):
    raw = tmp_path / "raw"
    raw.mkdir()
    archivo = raw / "LEY.md"
    archivo.write_bytes(contenido)
    manifest = {
        "source": {"repo": "https://example.test/legalize", "cutoff_date": "2026-12-01"},
        "totals": {"norms": 1, "articles": 2, "chunks": 3},
        "norms": [
            {
                "id": "N01",
                "raw_file": "data\\raw\\LEY.md",
                "raw_url": None,
                "raw_sha256": sha256_file(archivo),
            }
        ],
    }
    import json

    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_frescura_ok_con_hash_y_corte_reciente(tmp_path):
    _preparar(tmp_path)
    report = freshness_report(_cfg(tmp_path), today=date(2026, 12, 6))
    assert report["dias_desde_corte"] == 5
    assert report["estado_antiguedad"] == "ok"
    assert report["hashes_locales_ok"] is True
    assert report["estado_global"] == "ok"


def test_frescura_detecta_hash_distinto(tmp_path):
    _preparar(tmp_path)
    (tmp_path / "raw" / "LEY.md").write_bytes(b"otra version")
    report = freshness_report(_cfg(tmp_path), today=date(2026, 12, 6))
    assert report["hashes_locales_ok"] is False
    assert report["estado_integridad"] == "critico"
    assert report["estado_global"] == "critico"


def test_frescura_avisa_por_antiguedad(tmp_path):
    _preparar(tmp_path)
    report = freshness_report(_cfg(tmp_path, cutoff="2026-01-01"), today=date(2026, 12, 6))
    assert report["estado_antiguedad"] == "critico"


def test_frescura_normaliza_crlf(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    archivo = raw / "LEY.md"
    archivo.write_bytes(b"linea 1\r\nlinea 2\r\n")
    import hashlib
    import json

    manifest = {
        "source": {"repo": "https://example.test/legalize", "cutoff_date": "2026-12-01"},
        "totals": {"norms": 1, "articles": 2, "chunks": 3},
        "norms": [
            {
                "id": "N01",
                "raw_file": "data\\raw\\LEY.md",
                "raw_url": None,
                "raw_sha256": hashlib.sha256(b"linea 1\nlinea 2\n").hexdigest(),
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = freshness_report(_cfg(tmp_path), today=date(2026, 12, 6))
    assert report["hashes_locales_ok"] is True
    assert report["estado_integridad"] == "ok"
