"""Frescura e integridad del corpus: antiguedad del corte y hashes."""
from __future__ import annotations

import hashlib
import urllib.request
from datetime import date
from pathlib import Path

from .io_utils import read_json


def _sha256_text(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value[:10])


def local_hash_check(manifest: dict, raw_dir: Path) -> list[dict]:
    rows = []
    for norm in manifest.get("norms", []):
        name = Path(norm.get("raw_file", "")).name
        path = raw_dir / name
        expected = norm.get("raw_sha256")
        if not path.exists():
            rows.append(
                {
                    "id": norm.get("id"),
                    "archivo": name,
                    "hash_manifiesto": expected,
                    "hash_local": None,
                    "coincide": False,
                    "detalle": "archivo_no_encontrado",
                }
            )
            continue
        actual = _sha256_text(path.read_bytes())
        rows.append(
            {
                "id": norm.get("id"),
                "archivo": name,
                "hash_manifiesto": expected,
                "hash_local": actual,
                "coincide": actual == expected,
                "detalle": "ok" if actual == expected else "hash_distinto",
            }
        )
    return rows


def remote_hash_check(manifest: dict, timeout: int = 20) -> list[dict]:
    rows = []
    for norm in manifest.get("norms", []):
        url = norm.get("raw_url")
        expected = norm.get("raw_sha256")
        if not url:
            continue
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                content = response.read()
            actual = _sha256_text(content)
            rows.append(
                {
                    "id": norm.get("id"),
                    "url": url,
                    "hash_manifiesto": expected,
                    "hash_remoto": actual,
                    "coincide": actual == expected,
                    "detalle": "ok" if actual == expected else "version_nueva",
                }
            )
        except Exception as exc:  # pragma: no cover - depende de la red
            rows.append(
                {
                    "id": norm.get("id"),
                    "url": url,
                    "hash_manifiesto": expected,
                    "hash_remoto": None,
                    "coincide": None,
                    "detalle": f"error_red: {exc}",
                }
            )
    return rows


def freshness_report(
    cfg: dict,
    today: date | None = None,
    check_remote: bool | None = None,
    manifest_path: Path | None = None,
    raw_dir: Path | None = None,
) -> dict:
    today = today or date.today()
    paths = cfg["_paths"]
    manifest_path = manifest_path or paths["manifiesto"]
    raw_dir = raw_dir or paths["raw_dir"]
    manifest = read_json(manifest_path)
    cutoff = _parse_date(cfg.get("corte_corpus")) or _parse_date(manifest.get("source", {}).get("cutoff_date"))
    age_days = (today - cutoff).days if cutoff else None
    f = cfg.get("frescura", {})
    if age_days is None:
        age_status = "sin_dato"
    elif age_days >= f.get("max_dias", 180):
        age_status = "critico"
    elif age_days >= f.get("aviso_dias", 90):
        age_status = "advertencia"
    else:
        age_status = "ok"

    local = local_hash_check(manifest, raw_dir)
    if check_remote is None:
        check_remote = bool(f.get("verificar_remoto", False))
    remote = remote_hash_check(manifest, f.get("timeout_s", 20)) if check_remote else []
    local_ok = all(row["coincide"] for row in local) if local else False
    remote_ok = all(row["coincide"] for row in remote) if remote else None

    if not local_ok:
        integrity_status = "critico"
    elif remote is not None and remote and not remote_ok:
        integrity_status = "advertencia"
    else:
        integrity_status = "ok"

    overall = "ok"
    if "critico" in {age_status, integrity_status}:
        overall = "critico"
    elif "advertencia" in {age_status, integrity_status}:
        overall = "advertencia"

    return {
        "fecha_corte": cutoff.isoformat() if cutoff else None,
        "fecha_evaluacion": today.isoformat(),
        "dias_desde_corte": age_days,
        "estado_antiguedad": age_status,
        "fuente": manifest.get("source", {}).get("repo"),
        "normas_en_manifiesto": len(manifest.get("norms", [])),
        "total_normas": manifest.get("totals", {}).get("norms"),
        "articulos": manifest.get("totals", {}).get("articles"),
        "chunks": manifest.get("totals", {}).get("chunks"),
        "hashes_locales_ok": local_ok,
        "hashes_remotos_ok": remote_ok,
        "verificacion_remota": check_remote,
        "estado_integridad": integrity_status,
        "estado_global": overall,
        "hashes": local,
        "remoto": remote,
        "nota": (
            "La comprobacion remota esta desactivada por defecto para que el monitoreo sea "
            "reproducible sin red. Activar con --remote antes de actualizar el corpus."
        ),
    }
