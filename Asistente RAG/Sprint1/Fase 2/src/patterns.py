"""Patrones y detectores compartidos para limpiar y segmentar las normas.

Se trabaja con los dos formatos presentes en Legalize.pe:
  * ``lpderecho`` (blog jurídico): encabezados tipo ``#### **Artículo 1. ...**``
    con residuos de menú y bloques de noticias.
  * ``spij`` (MINJUSDH): artículos ``**Artículo 1.- ...**`` con notas ``(*)`` y
    concordancias que hay que separar del cuerpo normativo.
"""
from __future__ import annotations

import re

# Espacio horizontal (incluye \xa0 de SPIJ) sin consumir saltos de línea.
_H = r"[^\S\n]"

MARKDOWN_HEADING = re.compile(rf"^{_H}*#{{1,6}}{_H}*")

# "Artículo 12", "Artículo I", "Artículo 1.-", "**Artículo 3.**", etc.
ARTICLE_START = re.compile(
    rf"^{_H}*(?:#{{1,6}}{_H}*)?\*{{0,2}}{_H}*art[ií]culo{_H}+"
    rf"(?P<num>[0-9]{{1,4}}|[IVXLCDM]{{1,8}})"
    rf"(?={_H}*(?:[\.\-–—°º:\)]|$))",
    re.IGNORECASE | re.MULTILINE,
)

# Partes estructurales: Título, Capítulo, Subcapítulo, Disposición(es).
# Para "Disposición" se exige un calificador (Complementaria, Transitoria, ...),
# de modo que una nota como "Disposición derogada por el artículo 3..." no se
# confunda con un encabezado.
STRUCT_HEADING = re.compile(
    rf"^{_H}*(?:#{{1,6}}{_H}*)?\*{{0,2}}{_H}*"
    rf"(?P<kind>t[ií]tulo|cap[ií]tulo|subcap[ií]tulo|"
    rf"disposici[oó]n(?:es)?{_H}+(?:complementari[ao]s?|transitori[ao]s?|"
    rf"final(?:es)?|derogatori[ao]s?|modificatori[ao]s?|adicional(?:es)?|"
    rf"[uú]nic[ao]s?|especial(?:es)?|general(?:es)?))\b",
    re.IGNORECASE | re.MULTILINE,
)

# Marca de nota de SPIJ: (*)  /  (\*)
SPIJ_NOTE_MARK = re.compile(r"\(\s*\\?\*\s*\)")

# Concordancia / referencia de SPIJ al inicio de línea.
CONCORDANCE_LINE = re.compile(
    r"^[^\S\n]*\*{0,2}[^\S\n]*(concordancias?:|otras[^\S\n]+concordancias)\b",
    re.IGNORECASE,
)

# Bloques de noticias / navegación de lpderecho que marcan el fin del texto legal.
END_MARKERS = re.compile(
    r"^[^\S\n]*\*{0,2}[^\S\n]*("
    r"noticias(?:\s+relacionadas)?|"
    r"te\s+puede\s+interesar|"
    r"art[ií]culos\s+relacionados|"
    r"m[áa]s\s+le[ií]das|"
    r"entradas\s+relacionadas|"
    r"comentarios"
    r")\*{0,2}[^\S\n]*$",
    re.IGNORECASE | re.MULTILINE,
)

# Línea que solo contiene enlaces a normas de SPIJ (bloque de concordancias final).
LINK_ONLY_LINE = re.compile(r"^[^\S\n]*(?:[-•]\s*)?(?:\[[^\]]*\]\([^)]*\)[^\S\n]*)+$")

# Bloques de fe de erratas ("DICE / DEBE DECIR") que repiten artículos y no son
# parte del texto normativo (p. ej. al final de la Res. 006-2017-SUNEDU/CD).
ERRATA_MARKER = re.compile(
    r"^[^\S\n]*\*{0,2}[^\S\n]*(?:fe[^\S\n]+de[^\S\n]+erratas|debe[^\S\n]+decir)\b",
    re.IGNORECASE | re.MULTILINE,
)


def strip_markdown_line(line: str) -> str:
    """Quita marcas de markdown de una línea conservando el texto."""
    line = MARKDOWN_HEADING.sub("", line)
    line = line.replace("**", "")
    line = re.sub(r"(?<!\w)__(?=\S)|(?<=\S)__(?!\w)", "", line)
    line = line.replace("\\*", "*")
    return line


def _body_after_number(line: str) -> str:
    """Devuelve el texto que sigue al número de artículo, sin delimitadores."""
    m = ARTICLE_START.match(line)
    if not m:
        return ""
    rest = line[m.end():]
    rest = strip_markdown_line(rest).strip()
    return rest.lstrip(".-–—°º:) ").strip()


def is_article_line(line: str) -> bool:
    """Heurística para distinguir un encabezado de artículo de una mera referencia.

    Se exige delimitador tras el número (ya en la regex) y que el texto restante
    empiece con mayúscula o esté vacío, evitando falsos positivos como
    "Artículo 5 de la Ley ...". Las líneas de encabezado markdown siempre valen.
    """
    if not ARTICLE_START.match(line):
        return False
    if line.lstrip().startswith("#"):
        return True
    rest = _body_after_number(line)
    if rest == "":
        return True
    first = rest[0]
    return first.isupper() or first in "ÁÉÍÓÚÑ¿¡«\"'("


def is_structural_heading(line: str) -> bool:
    return bool(STRUCT_HEADING.match(line))


def is_blankish(line: str) -> bool:
    """Línea vacía o que solo tiene marcas de énfasis markdown."""
    return re.fullmatch(r"[^\S\n]*\*{0,2}[^\S\n]*", line) is not None


def heading_label(line: str) -> str:
    """Etiqueta legible de un encabezado estructural (sin markdown)."""
    return strip_markdown_line(line).strip().rstrip(":").strip()
