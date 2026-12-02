"""Adquisición del corpus (normas N01-N07) desde Legalize.pe.

Descarga los Markdown crudos del repositorio público ``crafter-research/legalize-pe``
y calcula el hash SHA-256 de cada archivo para trazabilidad (Fase 1, sección 3.7).
"""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import Settings

USER_AGENT = "AsistenteRAG-Fase2/1.0 (UAndina; data engineering)"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise urllib.error.HTTPError(url, resp.status, "HTTP error", resp.headers, None)
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - reintento deliberado
            last_err = exc
            time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"No se pudo descargar {url}: {last_err}")


def acquire_corpus(settings: Settings, force: bool = False) -> list[dict]:
    """Descarga (o reutiliza) las 7 normas y devuelve su registro de procedencia."""
    records: list[dict] = []
    for norm in settings.norms:
        dest = settings.raw_dir / norm.file
        url = f"{settings.raw_base_url}/{norm.file}"
        cached = dest.exists() and dest.stat().st_size > 0 and not force
        if cached:
            data = dest.read_bytes()
        else:
            data = _download(url)
            dest.write_bytes(data)
        records.append(
            {
                "norm_id": norm.id,
                "identifier": norm.identifier,
                "file": norm.file,
                "raw_path": str(dest.relative_to(settings.base_dir)),
                "raw_url": url,
                "size_bytes": len(data),
                "sha256": sha256_bytes(data),
                "from_cache": cached,
            }
        )
    return records
