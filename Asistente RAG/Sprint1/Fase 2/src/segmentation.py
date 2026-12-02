"""Segmentación del texto normativo por artículo.

Maneja los dos formatos de Legalize.pe y captura el contexto estructural
(Título / Capítulo / Disposición) que se usa como grupo para la partición libre
de fuga. Los artículos del Título Preliminar con numeración romana se detectan
también (problema señalado en la auditoría de la Fase 1).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .config import Norm
from .patterns import (
    ARTICLE_START,
    STRUCT_HEADING,
    heading_label,
    is_article_line,
    is_structural_heading,
)
from .utils import count_words, slugify


@dataclass
class Article:
    norm_id: str
    identifier: str
    norm_short_title: str
    source_tier: str
    publication_date: str
    order: int
    article_label: str
    article_number: str | None
    article_title: str
    title: str
    chapter: str
    group_label: str
    text: str
    words: int

    def to_dict(self) -> dict:
        return asdict(self)


def _article_title_and_number(line: str) -> tuple[str | None, str]:
    m = ARTICLE_START.match(line)
    if not m:
        return None, ""
    number = m.group("num").upper() if m.group("num").isalpha() else m.group("num")
    rest = line[m.end():].strip().lstrip(".-–—°º:) ").strip()
    return number, rest


def _is_inline_content(remainder: str) -> bool:
    """True si el texto tras el número es contenido y no solo el título del artículo.

    En los textos de SPIJ el cuerpo del artículo suele ir en la misma línea
    ("Artículo 1.- Disponer la publicación..."); en lpderecho suele ser el título.
    """
    if not remainder:
        return False
    if remainder.rstrip().endswith((".", ")", ";", ":")):
        return True
    return count_words(remainder) >= 10


_DOC_TITLE = re.compile(
    r"^(?:reglamento|resoluci[oó]n|decreto|ley|directiva)\b", re.IGNORECASE
)


def _looks_like_document_title(text: str) -> bool:
    """Detecta títulos de anexo (``REGLAMENTO ...``) que no son contenido normativo."""
    first = text.strip().split("\n", 1)[0].strip()
    if not _DOC_TITLE.match(first):
        return False
    letters = [c for c in first if c.isalpha()]
    if len(letters) < 20:
        return False
    uppercase = sum(1 for c in letters if c.isupper()) / len(letters)
    return uppercase > 0.8


def _new_article(norm, meta, articles, info, text, title_ctx, chapter_ctx) -> None:
    group_parts = [p for p in (title_ctx, chapter_ctx) if p]
    group_label = " / ".join(group_parts) if group_parts else "Inicio"
    articles.append(
        Article(
            norm_id=norm.id,
            identifier=norm.identifier,
            norm_short_title=norm.short_title,
            source_tier=norm.source_tier,
            publication_date=meta.get("publication_date", norm.publication_date),
            order=len(articles),
            article_label=info["label"],
            article_number=info["number"],
            article_title=info["article_title"],
            title=title_ctx,
            chapter=chapter_ctx,
            group_label=group_label,
            text=text,
            words=count_words(text),
        )
    )


def segment_norm(body: str, norm: Norm, meta: dict[str, str]) -> list[Article]:
    lines = body.split("\n")
    articles: list[Article] = []

    cur: dict | None = None
    cur_info: dict = {}
    cur_title = ""
    cur_chapter = ""

    def flush() -> None:
        nonlocal cur, cur_info
        if cur is None:
            return
        info = cur_info
        text = "\n".join(cur["lines"]).strip()
        cur = None
        if count_words(text) == 0:
            return
        if info["label"].lower().startswith("disposici") and _looks_like_document_title(text):
            return
        _new_article(norm, meta, articles, info, text, cur_title, cur_chapter)

    for line in lines:
        if is_structural_heading(line):
            flush()
            label = heading_label(line)
            kind = STRUCT_HEADING.match(line).group("kind").lower()  # type: ignore[union-attr]
            if kind.startswith("t"):
                cur_title = label
                cur_chapter = ""
            else:
                cur_chapter = label
            # Solo las Disposiciones contienen texto propio; los Título/Capítulo
            # son contexto y su subtítulo no debe convertirse en un "artículo".
            if kind.startswith("d"):
                cur = {"lines": [], "label": label, "number": None, "article_title": ""}
                cur_info = cur
            else:
                cur = None
        elif is_article_line(line):
            flush()
            number, remainder = _article_title_and_number(line)
            label = f"Artículo {number}" if number else "Artículo"
            inline = _is_inline_content(remainder)
            title = "" if inline else remainder[:160]
            init_lines = [remainder] if remainder else []
            cur = {"lines": init_lines, "label": label, "number": number, "article_title": title}
            cur_info = cur
        else:
            if cur is not None:
                cur["lines"].append(line)

    flush()

    if not articles and body.strip():
        info = {"label": "Documento", "number": None, "article_title": ""}
        _new_article(norm, meta, articles, info, body.strip(), "", "")
    return articles


def group_slug(article: Article) -> str:
    """Identificador estable del grupo norma+capítulo usado en la partición."""
    return f"{article.norm_id}::{slugify(article.group_label)}"
