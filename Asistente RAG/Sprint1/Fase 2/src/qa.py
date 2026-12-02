"""Construcción del conjunto pregunta-respuesta (OE1).

El backend por defecto es determinista (plantillas + parafraseo léxico), de modo
que el pipeline corre sin claves externas. Cada par queda marcado con
``generation`` y ``needs_review`` para la revisión manual exigida en la Fase 1.
Un backend LLM opcional (``llm_backend.py``) puede activarse con ``--qa-backend llm``
para producir preguntas de mayor calidad, tal como pide el diseño metodológico.
"""
from __future__ import annotations

from .config import Settings
from .utils import count_words, split_sentences

ANSWER_REFUSAL = "No encuentro esta información en las normas indexadas."

# Temas ajenos a las 7 normas del corpus: sirven para probar el rechazo (H3).
UNANSWERABLE_TOPICS = [
    "el pasaporte electrónico", "la licencia de conducir", "el impuesto predial",
    "el matrimonio civil", "el divorcio por mutuo acuerdo", "la pensión de alimentos",
    "el contrato de alquiler de vivienda", "el despido arbitrario en una empresa privada",
    "la afiliación al SIS", "el retiro de la AFP", "el pago de la CTS",
    "la gratificación de diciembre", "la declaración anual de impuesto a la renta",
    "la emisión de facturas electrónicas", "la legalización de un libro contable",
    "la partida de nacimiento", "la renovación del DNI", "los antecedentes penales",
    "la visa de turista", "la nacionalidad por naturalización", "el trámite migratorio",
    "la importación de mercancías", "el despacho aduanero", "la patente municipal",
    "la licencia de funcionamiento de un local", "la garantía de un producto defectuoso",
    "la devolución por una compra online", "el SOAT", "la revisión técnica vehicular",
    "las multas de tránsito", "la propiedad horizontal en un condominio",
    "la hipoteca de un inmueble", "la prescripción adquisitiva de un terreno",
    "el testamento por escritura pública", "la sucesión intestada", "la adopción de un menor",
    "la tenencia compartida de hijos", "la denuncia por violencia familiar",
    "el acoso laboral en el sector privado", "la inscripción de un sindicato",
    "la declaración de huelga", "la negociación colectiva", "el teletrabajo",
    "la jubilación en la ONP", "el bono de reconocimiento", "el subsidio por desempleo",
    "el crédito hipotecario de un banco", "el bloqueo de una tarjeta de crédito",
    "la reclamación ante un seguro vehicular", "la licencia de edificación",
    "el certificado de zonificación", "el estudio de impacto ambiental",
    "la concesión minera", "el permiso de pesca artesanal", "el saneamiento de un predio rural",
    "la exportación de productos agrícolas", "el registro de una marca comercial",
    "la constitución de una empresa SAC", "la junta general de accionistas",
    "el contrato de trabajo a plazo fijo", "las vacaciones laborales", "el pago de horas extra",
    "la seguridad y salud en el trabajo", "el examen médico ocupacional",
    "la pensión de viudez", "la repatriación de un ciudadano", "el turismo interno",
    "la reserva de un hotel", "la apertura de un restaurante", "la venta de alcohol",
    "el transporte interprovincial", "el peaje de una carretera", "el servicio de taxi",
]
UNANSWERABLE_TEMPLATES = [
    "¿Cuál es el procedimiento para tramitar {t}?",
    "¿Qué requisitos se exigen para obtener {t}?",
    "¿Dónde se puede tramitar {t}?",
]


def _clean_title(title: str) -> str:
    return title.strip().rstrip(".").strip()


def _topic(title: str) -> str:
    t = _clean_title(title)
    if not t:
        return ""
    return t[0].lower() + t[1:]


def _section_context(chapter: str) -> str:
    """Contexto de sección para desambiguar artículos con numeración repetida."""
    ctx = (chapter or "").strip()
    if not ctx or ctx.lower() in {"inicio", "documento"}:
        return ""
    return ctx


def literal_question(norm_ref: str, label: str, title: str, text: str, chapter: str = "") -> str:
    tl = _clean_title(title).lower()
    topic = _topic(title)
    if "objeto" in tl:
        return f"¿Cuál es el objeto de la {norm_ref} según su {label.lower()}?"
    if "definici" in tl:
        return f"¿Qué términos se definen en el {label} de la {norm_ref}?"
    if "plazo" in tl or "plazos" in tl:
        return f"¿Qué plazos establece el {label} de la {norm_ref}?"
    if "procedimiento" in tl:
        return f"¿Cómo se regula {topic} en la {norm_ref} ({label})?"
    if "requisito" in tl:
        return f"¿Qué requisitos exige el {label} de la {norm_ref}?"
    if "sanci" in tl or "infracci" in tl or "infraccion" in tl:
        return f"¿Qué infracciones o sanciones regula el {label} de la {norm_ref}?"
    if "competencia" in tl or "funci" in tl:
        return f"¿Qué competencias o funciones establece el {label} de la {norm_ref}?"
    if topic:
        return f"¿Qué establece el {label} de la {norm_ref} sobre {topic}?"
    if label.lower().startswith("disposici"):
        disp = label.title()
        plural = disp.lower().startswith("disposiciones")
        verb = "establecen" if plural else "establece"
        article = "las" if plural else "la"
        return f"¿Qué {verb} {article} {disp} de la {norm_ref}?"
    ctx = _section_context(chapter)
    if ctx:
        return f"¿Qué establece el {label} de la {norm_ref} ({ctx})?"
    return f"¿Qué establece el {label} de la {norm_ref}?"


_PARAPHRASE_RULES = [
    ("¿Cuál es el objeto de la", "¿Qué finalidad persigue la"),
    ("¿Qué establece el", "¿Qué dispone el"),
    ("¿Qué establece", "¿Qué dispone"),
    ("¿Cómo se define", "¿De qué manera se define"),
    ("¿Cómo se regula", "¿De qué manera se regula"),
    ("¿Qué requisitos exige", "¿Cuáles son los requisitos que exige"),
    ("¿Qué plazos establece", "¿Cuáles son los plazos que fija"),
    ("según su", "conforme a su"),
    ("sobre", "respecto de"),
    ("en la", "de la"),
]


def paraphrase_question(question: str, variant: int) -> str:
    """Parafraseo determinista por reglas léxicas (no usa LLM)."""
    rules = _PARAPHRASE_RULES[variant % len(_PARAPHRASE_RULES):] + _PARAPHRASE_RULES[: variant % len(_PARAPHRASE_RULES)]
    for old, new in rules:
        if old in question:
            candidate = question.replace(old, new, 1)
            if candidate != question:
                return candidate
    return f"Según la normativa peruana, {question[0].lower() + question[1:]}" if question else question


def extract_answer(text: str, max_words: int) -> str:
    """Respuesta extractiva: primeras frases del fragmento hasta ``max_words``."""
    sentences = split_sentences(text)
    chosen: list[str] = []
    used = 0
    for s in sentences:
        n = count_words(s)
        if used + n <= max_words:
            chosen.append(s)
            used += n
        elif not chosen:
            chosen.append(" ".join(s.split()[:max_words]))
            used = max_words
        if used >= max_words:
            break
    answer = " ".join(chosen).strip()
    if count_words(answer) < 5:
        answer = " ".join(text.split()[:max_words]).strip()
    return answer


def _build_unanswerable(pool_size: int, settings_seed: int) -> list[dict]:
    pairs: list[dict] = []
    count = 0
    for t in UNANSWERABLE_TOPICS:
        for tpl in UNANSWERABLE_TEMPLATES:
            if count >= pool_size:
                break
            q = tpl.format(t=t)
            style = "literal" if count % 2 == 0 else "paraphrased"
            pairs.append(
                {
                    "qa_id": None,  # se asigna al final
                    "question": q,
                    "answer": ANSWER_REFUSAL,
                    "style": style,
                    "answerable": False,
                    "norm_id": None,
                    "identifier": None,
                    "norm_short_title": None,
                    "article_label": None,
                    "article_title": None,
                    "chapter": None,
                    "source_chunk_id": None,
                    "source_excerpt": None,
                    "generation": "template-v1",
                    "needs_review": True,
                }
            )
            count += 1
        if count >= pool_size:
            break
    return pairs


def generate_qa(settings: Settings, chunks: list[dict]) -> list[dict]:
    """Genera pares a partir del primer fragmento de cada artículo + rechazos."""
    max_answer_words = int(settings.qa["max_answer_words"])
    ratio = float(settings.qa["unanswerable_ratio"])
    target = int(settings.qa["target_total"])

    first_chunks = [c for c in chunks if c["chunk_index"] == 0]
    first_chunks.sort(key=lambda c: (c["norm_id"], c["order"]))

    pairs: list[dict] = []
    for c in first_chunks:
        norm_ref = c["norm_short_title"]
        label = c["article_label"]
        title = c["article_title"] or ""
        answer = extract_answer(c["text"], max_answer_words)
        if count_words(answer) < 4:
            continue
        q_lit = literal_question(norm_ref, label, title, c["text"], c["chapter"] or "")
        q_par = paraphrase_question(q_lit, variant=c["order"])
        for style, question in (("literal", q_lit), ("paraphrased", q_par)):
            if question == q_lit and style == "paraphrased":
                question = q_par
            pairs.append(
                {
                    "qa_id": None,
                    "question": question,
                    "answer": answer,
                    "style": style,
                    "answerable": True,
                    "norm_id": c["norm_id"],
                    "identifier": c["identifier"],
                    "norm_short_title": norm_ref,
                    "article_label": label,
                    "article_title": title or None,
                    "chapter": c["chapter"] or None,
                    "source_chunk_id": c["chunk_id"],
                    "source_excerpt": c["text"][:600],
                    "generation": "template-v1",
                    "needs_review": True,
                }
            )

    n_answerable = len(pairs)
    if ratio >= 1:
        n_unanswerable = n_answerable
    else:
        n_unanswerable = round(n_answerable * ratio / (1 - ratio))
    total_after = n_answerable + n_unanswerable
    if total_after < target:
        n_unanswerable = max(n_unanswerable, target - n_answerable)

    pool = len(UNANSWERABLE_TOPICS) * len(UNANSWERABLE_TEMPLATES)
    n_unanswerable = min(n_unanswerable, pool)
    pairs.extend(_build_unanswerable(n_unanswerable, settings.seed))

    for i, p in enumerate(pairs, start=1):
        p["qa_id"] = f"QA{i:05d}"
    return pairs
