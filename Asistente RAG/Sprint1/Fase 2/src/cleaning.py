"""Limpieza del texto normativo (Fase 1, sección 3.5 → acciones de calidad).

Problemas tratados:
  * residuos de la web lpderecho (menús, autor, titulares de noticias al final);
  * notas de SPIJ ``(*)`` y bloques de concordancias (se separan como metadato);
  * entidades HTML (``&oacute;``) en títulos y cuerpo;
  * formato Markdown (encabezados, negritas, enlaces) que no aporta al texto legal;
  * ruido tipográfico (``\\xa0``, caracteres de ancho cero, espacios repetidos).
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

from .config import Norm
from .patterns import (
    CONCORDANCE_LINE,
    END_MARKERS,
    ERRATA_MARKER,
    LINK_ONLY_LINE,
    SPIJ_NOTE_MARK,
    is_article_line,
    is_blankish,
    is_structural_heading,
)

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u2060"), None)


@dataclass
class CleanResult:
    meta: dict[str, str]
    body: str
    notes: list[str] = field(default_factory=list)
    stats: dict[str, float | int | bool | str] = field(default_factory=dict)


def split_frontmatter(text: str) -> tuple[str, str]:
    """Separa el bloque YAML inicial (--- ... ---) del cuerpo."""
    text = text.lstrip("\ufeff")
    if not text.startswith("---"):
        return "", text
    parts = text.split("\n")
    end = None
    for i in range(1, len(parts)):
        if parts[i].strip() == "---":
            end = i
            break
    if end is None:
        return "", text
    return "\n".join(parts[1:end]), "\n".join(parts[end + 1 :])


def parse_frontmatter(frontmatter: str) -> dict[str, str]:
    import yaml  # import local para no penalizar la carga del paquete

    try:
        data = yaml.safe_load(frontmatter) or {}
    except yaml.YAMLError:
        data = {}
    out: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)):
            out[str(key)] = html.unescape(str(value)).strip()
        elif hasattr(value, "isoformat"):
            out[str(key)] = value.isoformat()
        else:
            out[str(key)] = html.unescape(str(value)).strip()
    return out


def cut_web_tail(body: str) -> tuple[str, bool]:
    """Corta el bloque de noticias/navegación que lpderecho agrega al final."""
    matches = list(END_MARKERS.finditer(body))
    if not matches:
        return body, False
    return body[: matches[0].start()], True


def cut_errata(body: str) -> tuple[str, bool]:
    """Recorta desde la primera fe de erratas: repite artículos y no es norma vigente."""
    match = ERRATA_MARKER.search(body)
    if not match:
        return body, False
    return body[: match.start()], True


def extract_spij_notes(body: str) -> tuple[str, list[str]]:
    """Extrae las notas ``(*)`` de SPIJ y las quita del cuerpo normativo."""
    notes: list[str] = []
    kept: list[str] = []
    for line in body.split("\n"):
        stripped = line.strip()
        if stripped.startswith("(*)") or stripped.startswith("(\\*)"):
            note = SPIJ_NOTE_MARK.sub("", stripped).strip()
            if note:
                notes.append(note)
            continue
        kept.append(line)
    # Quita marcadores (*) embebidos dentro del texto de un artículo.
    cleaned = [SPIJ_NOTE_MARK.sub("", line) for line in kept]
    return "\n".join(cleaned), notes


def remove_concordance_lines(body: str) -> str:
    """Quita líneas de concordancia/referencia de SPIJ y bloques finales de enlaces."""
    lines = body.split("\n")
    kept = [line for line in lines if not CONCORDANCE_LINE.match(line)]

    # Recorta desde el final los bloques compuestos solo por enlaces/viñetas.
    end = len(kept)
    while end > 0:
        line = kept[end - 1]
        if is_blankish(line) or LINK_ONLY_LINE.match(line.strip()):
            end -= 1
            continue
        if re.match(r"^[^\S\n]*\*{0,2}[^\S\n]*(otras[^\S\n]+concordancias|concordancias[:]?)",
                    line, re.IGNORECASE):
            end -= 1
            continue
        break
    return "\n".join(kept[:end])


def trim_to_law_body(body: str) -> tuple[str, bool]:
    """Inicia el cuerpo en el primer artículo (incluyendo el encabezado inmediato).

    Para lpderecho elimina el índice de títulos y la introducción del blog; para SPIJ
    elimina los considerandos ("Que, ...") previos a la parte resolutiva.
    """
    lines = body.split("\n")
    first_article = None
    for i, line in enumerate(lines):
        if is_article_line(line):
            first_article = i
            break
    if first_article is None:
        return body, False

    start = first_article
    for j in range(first_article - 1, -1, -1):
        if is_structural_heading(lines[j]):
            start = j
            break
    return "\n".join(lines[start:]), True


def normalize_text(body: str) -> str:
    """Normaliza unicode, enlaces y marcas de Markdown; compacta espacios."""
    body = body.translate(ZERO_WIDTH)
    body = unicodedata.normalize("NFC", body)
    body = html.unescape(body)
    body = body.replace("\xa0", " ").replace("\r", "")

    out_lines: list[str] = []
    for line in body.split("\n"):
        # Enlaces Markdown: conserva el texto, descarta la URL.
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"^[^\S\n]*#{1,6}[^\S\n]*", "", line)  # encabezados
        line = line.replace("*", "")  # negritas/itáticas/marcas de nota
        line = re.sub(r"[ \t]+", " ", line).rstrip()
        if line.strip() in {"-", "•", "|"}:
            line = ""
        out_lines.append(line)

    text = "\n".join(out_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_markdown_line(line: str) -> str:
    return re.sub(r"^[^\S\n]*#{1,6}[^\S\n]*", "", line).replace("*", "").strip()


def clean_norm(raw_text: str, norm: Norm, cutoff_date: str) -> CleanResult:
    """Aplica la cadena completa de limpieza a una norma."""
    frontmatter, body = split_frontmatter(raw_text)
    meta = parse_frontmatter(frontmatter)
    meta.setdefault("identifier", norm.identifier)
    meta["cutoff_date"] = cutoff_date

    original_len = len(body)
    notes: list[str] = []
    end_marker_found = False

    body, errata_removed = cut_errata(body)

    if norm.source_tier == "lpderecho":
        body, end_marker_found = cut_web_tail(body)
    else:  # spij
        body, notes = extract_spij_notes(body)
        body = remove_concordance_lines(body)

    body, trimmed = trim_to_law_body(body)
    body = normalize_text(body)

    stats = {
        "source_tier": norm.source_tier,
        "chars_original": original_len,
        "chars_clean": len(body),
        "chars_removed": original_len - len(body),
        "pct_removed": round(100 * (original_len - len(body)) / max(original_len, 1), 2),
        "notes_extracted": len(notes),
        "web_tail_removed": end_marker_found,
        "errata_removed": errata_removed,
        "trimmed_to_law_body": trimmed,
    }
    return CleanResult(meta=meta, body=body, notes=notes, stats=stats)
