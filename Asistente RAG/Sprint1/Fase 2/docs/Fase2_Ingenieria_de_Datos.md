# Fase 2 · Ingeniería de Datos (CRISP-ML(Q))

Este documento describe cómo se ejecutó la Fase 2 del proyecto **Asistente RAG
sobre normativa peruana** y mapea cada actividad de ingeniería de datos con su
implementación y sus productos. Complementa el README con el detalle metodológico.

## 1. Entrada de la fase

La Fase 1 dejó fijados:

- el corpus N01-N07 y la fuente única (Legalize.pe), con fecha de corte 2026-12-01;
- los hallazgos de calidad por norma (formatos `lpderecho` y `spij`, notas `(*)`,
  residuos web, Título Preliminar con numeración romana, etc.);
- los requisitos de calidad de datos de la sección 3.7.

La Fase 2 convierte ese insumo en artefactos listos para el recuperador y para el
conjunto de evaluación.

## 2. Flujo de datos

```
Legalize.pe (Markdown)
   │  acquire.py  (descarga + SHA-256)
   ▼
data/raw/*.md
   │  cleaning.py (frontmatter, notas SPIJ, fe de erratas, normalización)
   ▼
data/interim/*_clean.txt + *_notes.json
   │  segmentation.py (artículos, Título Preliminar romano, disposiciones)
   ▼
data/processed/corpus_articles.jsonl
   │  chunking.py (ventanas de 300 palabras, solape 60, grupos por capítulo)
   ▼
data/processed/chunks.jsonl
   │  qa.py (plantilla determinista + parafraseo) o llm_backend.py
   ▼
data/processed/qa_dataset.jsonl
   │  dataset_split.py (70/15/15 por grupo norma+capítulo)
   ▼
data/processed/splits/{train,val,test}.jsonl
data/processed/chunks_by_split/{train,val,test}.jsonl
```

En paralelo se generan el manifiesto (`manifest.py`), el EDA (`eda.py`) y la
validación (`validation.py`).

## 3. Mapeo actividad → implementación → producto

| Actividad de ingeniería de datos | Implementación | Producto |
|---|---|---|
| Definir corpus y parámetros | `config/norms.yaml`, `src/config.py` | Configuración versionada |
| Adquirir y versionar la fuente | `src/acquire.py` | `data/raw/*.md` |
| Asegurar procedencia | `src/acquire.py`, `src/manifest.py` | `manifest.json`, `manifest.csv` (URL, fecha, SHA-256 crudo y limpio) |
| Limpiar el texto | `src/cleaning.py`, `src/patterns.py` | `data/interim/*_clean.txt`, `*_notes.json` |
| Segmentar por artículo | `src/segmentation.py` | `corpus_articles.jsonl` |
| Fragmentar para RAG | `src/chunking.py` | `chunks.jsonl` (300 palabras, solape 60, `contextual_text`) |
| Construir metadatos | `src/chunking.py`, `src/manifest.py` | Campos norma/artículo/fecha/capítulo/grupo en cada chunk |
| Generar el conjunto QA | `src/qa.py`, `src/llm_backend.py` | `qa_dataset.jsonl`, `qa_dataset.csv` |
| Particionar sin fuga | `src/dataset_split.py` | `splits/*.jsonl`, `chunks_by_split/*.jsonl`, `split_manifest.json` |
| Analizar los datos (EDA) | `src/eda.py` | `eda_norms.csv`, `eda_summary.json/md`, `figures/*.png` |
| Validar la calidad | `src/validation.py` | `validation_report.json/md`, plantillas M1/M2 |
| Orquestar y reproducir | `src/pipeline.py`, `scripts/run_pipeline.py` | `run_summary.json` |
| Documentar y entregar | `README.md`, este documento | Repositorio y artefactos |

## 4. Decisiones de ingeniería

### 4.1 Dos formatos de origen

`lpderecho` trae encabezados Markdown, índices y bloques de noticias al final;
`spij` trae artículos con notas `(*)`, concordancias y, en algunos casos, un
bloque de **fe de erratas**. La limpieza trata ambos de forma diferenciada:

- `lpderecho`: se corta el bloque de noticias mediante `END_MARKERS`.
- `spij`: se separan notas `(*)`, se eliminan líneas de concordancias y enlaces
  finales; además se recorta desde la primera **fe de erratas** (`ERRATA_MARKER`),
  porque repite artículos y no es texto vigente. Esto eliminó, por ejemplo, los
  artículos 8 y 9 duplicados al final de la Res. 006-2017-SUNEDU/CD.

### 4.2 Segmentación

- Los encabezados `Título`, `Capítulo` y `Subcapítulo` actualizan el contexto pero
  **no** generan un segmento (evita contar títulos como artículos).
- Las `Disposiciones` (complementarias, transitorias, finales, derogatorias, etc.)
  sí generan un segmento propio; así su texto no contamina el último artículo.
- Los artículos del **Título Preliminar** con numeración romana (I, II, III…) se
  detectan igual que los arábigos.
- En `spij`, el cuerpo puede venir en la misma línea del encabezado
  (`Artículo 1.- Disponer la publicación...`); se captura completo y se distingue
  del título del artículo.
- Si un encabezado de Disposición precede al título de un anexo
  (`REGLAMENTO ...` en mayúsculas), ese título se descarta para no crear un
  segmento vacío.

### 4.3 Numeración repetida (resolución + reglamento anexo)

La Res. 006-2017-SUNEDU/CD incluye la resolución aprobatoria y el reglamento
anexo, por lo que hay números de artículo repetidos (p. ej. Artículo 3 y
Artículo 8 en dos secciones). El corpus conserva ambos porque son textos
distintos; en el QA se desambigua con el capítulo cuando el artículo no tiene
título. La trazabilidad fina queda en `chunk_id` y `group_id`.

### 4.4 Fragmentación

- `max_words=300` deja holgura bajo el límite de 512 tokens de `multilingual-e5`.
- `overlap_words=60` mantiene continuidad entre fragmentos de un mismo artículo.
- Cada chunk guarda `contextual_text` con el encabezado
  `Norma — Artículo. Título` para mejorar la recuperación.
- Los grupos que superan `max_group_chunks=50` se subdividen en grupos disjuntos;
  nunca se mezclan particiones.

### 4.5 Conjunto pregunta-respuesta

- Backend por defecto `template-v1`: preguntas literales y parafraseadas por
  reglas léxicas, sin dependencias externas ni claves.
- Cada par lleva `generation`, `style`, `answerable` y `needs_review=true` para la
  revisión manual exigida por la Fase 1.
- Se añaden preguntas sin respuesta (rechazo) con temas ajenos al corpus, para
  evaluar la abstención (H3). Proporción actual: 11.98 % (meta 10-15 %).
- Las preguntas se validan como únicas (C5). Las colisiones por numeración
  repetida se evitan incorporando el capítulo o la etiqueta de la disposición.
- Backend LLM opcional: `--qa-backend llm` usa `src/llm_backend.py` y cae al
  backend plantilla si no hay `OPENAI_API_KEY`/`OLLAMA_HOST` disponible.

### 4.6 Partición sin fuga

- La unidad de agrupación es **norma + capítulo** (`group_id`), con subdivisión de
  grupos grandes.
- Un grupo completo cae en una sola partición. Verificación automática:
  `shared_groups=0`, `shared_chunks=0`.
- Reparto 70/15/15 estratificado por norma mediante asignación voraz que reduce el
  desbalance; las preguntas sin respuesta se reparten con semilla fija.

## 5. Requisitos de calidad (Fase 1, §3.7)

| Requisito | Meta | Resultado actual | Estado |
|---|---|---|---|
| Normas con fecha de corte y vigencia | 100 % | 7/7 | Cumple |
| URL, fecha y SHA-256 en manifiesto | 100 % | 7/7 | Cumple |
| Fragmentos con metadatos completos | 100 % | 100 % | Cumple |
| Artículos bien segmentados (10/norma) | >= 95 % | 70 ítems en plantilla | **Pendiente (M1)** |
| Fuga entre particiones | 0 grupos / 0 chunks | 0 / 0 | Cumple |
| Pares válidos tras revisión | >= 1000 | 1620 generados | Cumple en bruto; revisión M2 |
| Kappa entre revisores (50 ítems) | >= 0.6 | 50 ítems en plantilla | **Pendiente (M2)** |

El detalle automático está en `data/reports/validation_report.md`: **9 checks en
`pass`, 0 `warn`, 0 `fail` y 2 `pending` manuales**.

## 6. Resultados por norma

| ID | Norma | Fuente | Artículos | Chunks | QA |
|----|-------|--------|-----------|--------|----|
| N01 | Ley 29733 | lpderecho | 41 | 54 | 82 |
| N02 | D.S. 016-2024-JUS | lpderecho | 151 | 166 | 302 |
| N03 | Ley 30220 | lpderecho | 145 | 167 | 290 |
| N04 | Res. 006-2017-SUNEDU/CD | spij | 29 | 31 | 58 |
| N05 | Ley 28740 | spij | 34 | 38 | 68 |
| N06 | Res. 000030-2021-SINEACE/CDAH | spij | 38 | 46 | 76 |
| N07 | TUO Ley 27444 | lpderecho | 275 | 322 | 550 |
| — | Sin respuesta | — | — | — | 194 |
| **Total** | | | **713** | **824** | **1620** |

Datos: `data/reports/eda_norms.csv` y `data/reports/eda_summary.json`.

## 7. Inventario de artefactos

| Ruta | Contenido |
|---|---|
| `data/raw/*.md` | Markdown original descargado |
| `data/interim/*_clean.txt` | Texto limpio por norma |
| `data/interim/*_notes.json` | Notas SPIJ separadas |
| `data/processed/corpus_articles.jsonl` | Artículos segmentados con metadatos |
| `data/processed/chunks.jsonl` | Fragmentos para el recuperador |
| `data/processed/manifest.json` / `.csv` | Procedencia, hashes y conteos |
| `data/processed/qa_dataset.jsonl` / `.csv` | Conjunto pregunta-respuesta |
| `data/processed/splits/*.jsonl` | Pares por partición |
| `data/processed/chunks_by_split/*.jsonl` | Fragmentos por partición |
| `data/processed/splits/split_manifest.json` | Balance, grupos y verificación de fuga |
| `data/reports/eda_norms.csv` | Conteos reales por norma |
| `data/reports/eda_summary.json` / `.md` | Resumen EDA |
| `data/reports/figures/*.png` | Figuras para el informe |
| `data/reports/validation_report.json` / `.md` | Checks C1-C9 y estado de M1/M2 |
| `data/reports/segmentation_review_sample.csv` | Plantilla M1 (10/norma) |
| `data/reports/kappa_review_50.csv` | Plantilla M2 (50 ítems) |
| `data/reports/run_summary.json` | Resumen de la ejecución |

## 8. Reproducibilidad

- Semilla única: `split.seed = 42` (`config/norms.yaml`).
- Fecha de corte: `corpus.cutoff_date = 2026-12-01`.
- Descarga con reintentos y caché; `--force-download` regenera desde la fuente.
- CLI: `--only` para subconjuntos y `--qa-backend` para elegir plantilla o LLM.
- Pruebas: `python -m pytest -q` (19 pruebas).
- Comando completo:

```powershell
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
.\.venv\Scripts\python.exe scripts\run_pipeline.py
```

## 9. Limitaciones y trabajo pendiente

1. **Revisiones manuales M1 y M2**: el pipeline genera las plantillas, pero la
   aprobación de segmentación y el kappa requieren anotación humana.
2. **QA con plantilla**: las preguntas son deterministas y pueden sonar repetitivas;
   el backend LLM queda disponible para una segunda iteración. Todos los pares
   están marcados `needs_review=true`.
3. **Secciones de disposiciones extensas**: se segmentan como una sola unidad; en
   el QA la respuesta cubre el inicio de la sección. Conviene revisar estos ítems
   durante M2 y, si se requiere, dividir por disposición (Primera, Segunda, …).
4. **Numeración repetida en normas con anexo**: se conserva el texto de ambas
   partes; la desambiguación en preguntas usa el capítulo, no un identificador
   único de sección.
