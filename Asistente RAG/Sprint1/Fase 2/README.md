# Fase 2 · Ingeniería de Datos (CRISP-ML(Q))

Pipeline reproducible que convierte las 7 normas seleccionadas en la Fase 1 en:

- un **corpus segmentado por artículo** (`data/processed/corpus_articles.jsonl`);
- un **corpus fragmentado** para RAG (`data/processed/chunks.jsonl`);
- un **dataset pregunta-respuesta** (`data/processed/qa_dataset.jsonl`);
- **particiones train/val/test** sin fuga (`data/processed/splits/`);
- **manifiesto de procedencia**, **EDA** y **reporte de validación**.

## Resultado de la última ejecución

| Métrica | Valor |
|---------|-------|
| Normas | 7 |
| Artículos | 713 |
| Fragmentos (chunks) | 824 |
| Pares QA | 1620 (1426 respondibles + 194 sin respuesta) |
| Particiones | train 1132 · val 245 · test 243 |
| Fuga entre particiones | 0 grupos · 0 chunks |
| Validación automática | 9 pass · 0 warn · 0 fail |
| Revisiones manuales | 2 pendientes (M1 y M2) |

Los conteos reales por norma están en `data/reports/eda_norms.csv`. Las cifras
aproximadas de la auditoría de la Fase 1 se sustituyen por estos valores.

## Requisitos

- Python 3.12 (probado con 3.12.10).
- Dependencias: `pyyaml`, `pandas`, `matplotlib`, `tqdm`, `pytest` (`requirements.txt`).

## Puesta en marcha

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Ejecutar todo el pipeline (descarga desde Legalize.pe si no hay caché)
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
.\.venv\Scripts\python.exe scripts\run_pipeline.py

# Forzar nueva descarga de las normas
.\.venv\Scripts\python.exe scripts\run_pipeline.py --force-download

# Procesar solo algunas normas y/o usar el backend LLM opcional
.\.venv\Scripts\python.exe scripts\run_pipeline.py --only N01,N07 --qa-backend llm
```

```bash
# Equivalente en Linux/macOS
python -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 ./.venv/bin/python scripts/run_pipeline.py
```

## Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Cubren limpieza, segmentación (incluido el Título Preliminar romano y el texto
inline de SPIJ), chunking con solapamiento, generación QA sin duplicados,
partición sin fuga y kappa de Cohen.

## Estructura

```
Fase 2/
├── config/norms.yaml          # normas N01-N07 y parámetros de chunking/QA/split
├── src/
│   ├── acquire.py             # descarga + SHA-256
│   ├── cleaning.py            # limpieza, notas SPIJ, fe de erratas
│   ├── patterns.py            # patrones de artículos/encabezados
│   ├── segmentation.py        # segmentación por artículo/disposición
│   ├── chunking.py            # ventanas con solapamiento y grupos
│   ├── manifest.py            # manifiesto de procedencia
│   ├── qa.py                  # QA plantilla + parafraseo + rechazos
│   ├── llm_backend.py         # backend LLM opcional
│   ├── dataset_split.py       # partición 70/15/15 sin fuga
│   ├── eda.py                 # tablas y figuras
│   ├── validation.py          # checks C1-C9 y plantillas M1/M2
│   └── pipeline.py            # orquestador end-to-end
├── scripts/run_pipeline.py    # CLI
├── tests/                     # pytest
├── data/raw/                  # Markdown original + hashes
├── data/interim/              # texto limpio y notas
├── data/processed/            # artículos, chunks, QA, particiones, manifiesto
└── data/reports/              # EDA, validación y figuras
```

## Fuente y trazabilidad

- Fuente única: [Legalize.pe](https://github.com/crafter-research/legalize-pe).
- Fecha de corte declarada: **2026-12-01** (el texto se toma como vigente a esa fecha).
- Licencia del texto: dominio público (D.Leg. 822, Art. 9); código MIT.
- Cada norma conserva URL de origen, fecha de publicación, SHA-256 del archivo
  crudo y SHA-256 del texto limpio en `data/processed/manifest.json`.

## Revisiones manuales pendientes (Fase 1, §3.7)

- **M1 · Segmentación (>= 95 %)**: completar `data/reports/segmentation_review_sample.csv`
  (10 artículos al azar por norma: marcar `correcto (si/no)`).
- **M2 · Kappa (>= 0.6)**: dos revisores completan `data/reports/kappa_review_50.csv`
  (50 ítems, etiquetas 1/0). El cálculo se hace con `cohen_kappa` de `src/validation.py`.

Estas dos verificaciones son las únicas que el pipeline deja en estado `pending`.

## Notas de calidad aplicadas

- Se separan las notas `(*)` de SPIJ como metadato (`data/interim/*_notes.json`).
- Se recorta la **fe de erratas** final (p. ej. Res. 006-2017-SUNEDU/CD), que repite
  artículos y no es texto vigente.
- Se detectan artículos del **Título Preliminar** con numeración romana (I, II, …).
- Se captura el **contenido inline** de SPIJ (`Artículo 1.- Disponer ...`) y se
  distingue del título del artículo.
- Las **Disposiciones** se segmentan como secciones propias; los encabezados de
  Título/Capítulo solo aportan contexto y no generan segmentos.
- La partición agrupa por **norma + capítulo** y subdivide grupos grandes, de modo
  que un grupo nunca se reparte entre particiones.
