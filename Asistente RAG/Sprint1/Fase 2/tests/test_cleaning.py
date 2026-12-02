from src.cleaning import clean_norm, cut_errata, normalize_text, split_frontmatter
from src.config import Norm


def make_norm(**overrides) -> Norm:
    base = dict(
        id="N99",
        identifier="TEST-1",
        title="Norma de prueba",
        short_title="Test",
        rank="ley",
        source_tier="spij",
        publication_date="2020-01-01",
        file="test.md",
    )
    base.update(overrides)
    return Norm(**base)


def test_split_frontmatter_separates_yaml_and_body():
    frontmatter, body = split_frontmatter("---\nid: N01\nstatus: in_force\n---\nCuerpo")
    assert "id: N01" in frontmatter
    assert body.strip() == "Cuerpo"


def test_cut_errata_removes_repeated_tail():
    body = "Artículo 1.- Texto válido.\nFE DE ERRATAS\nArtículo 1.- Texto repetido."
    cleaned, cut = cut_errata(body)
    assert cut is True
    assert "válido" in cleaned
    assert "repetido" not in cleaned


def test_cut_errata_keeps_body_without_errata():
    body = "Artículo 1.- Texto válido."
    cleaned, cut = cut_errata(body)
    assert cut is False
    assert cleaned == body


def test_normalize_text_strips_markdown_and_entities():
    out = normalize_text("## Título\n**Artículo 1** &oacute; [texto](http://x)\xa0 fin")
    assert "#" not in out
    assert "*" not in out
    assert "ó" in out
    assert "texto" in out
    assert "http" not in out


def test_clean_norm_cuts_errata_and_keeps_article():
    raw = (
        "---\npublication_date: 2020-01-01\n---\n"
        "Artículo 1.- Contenido real.\n"
        "FE DE ERRATAS\n"
        "Artículo 1.- Contenido repetido."
    )
    result = clean_norm(raw, make_norm(), "2026-12-01")
    assert "Contenido real" in result.body
    assert "repetido" not in result.body
    assert result.stats["errata_removed"] is True
