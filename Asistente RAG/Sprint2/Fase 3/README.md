# Fase 3 · Ingeniería del Modelo (CRISP-ML(Q)) — Sprint 2

Construye el sistema RAG sobre los productos de la Fase 2 (`../../Sprint1/Fase 2/data/processed`):
recuperadores, generadores, umbral de rechazo, medición de costo y el esqueleto de la demo.
Todas las decisiones se toman con **validación**; el conjunto de **prueba está bloqueado** en el código
hasta la Fase 4.

## Componentes

| Componente | Archivo | Rol en el diseño experimental |
|---|---|---|
| BM25 (sin dependencias) | `src/retrieval/bm25.py` | Recuperador léxico (H2) y baseline B |
| Denso multilingual-e5 + FAISS | `src/retrieval/dense.py` | Recuperador principal (H2) |
| Híbrido RRF | `src/retrieval/hybrid.py` | Variante |
| Métricas recall@k y MRR | `src/retrieval/metrics.py` | Acierto = cualquier parte del artículo fuente |
| Prompts con cita y rechazo | `src/generation/prompts.py` | Formato `[Norma, Artículo N]`, exactitud de cita |
| Generadores 4 bits | `src/generation/generator.py` | Qwen2.5-1.5B (principal) y Llama 3.2 1B (alternativo) |
| Respuesta extractiva | `src/generation/extractive.py` | Baseline B |
| Pipeline | `src/rag/pipeline.py` | Modos: sin recuperación (A), extractivo (B), RAG |
| Umbral τ | `src/rag/threshold.py` | H3: calibrado en validación |
| Costo | `src/cost.py` | VRAM pico, latencia p50/p95, tiempo de indexación |
| Registro | `src/tracking.py` | `results/runs.jsonl` (+ MLflow opcional) |
| QLoRA | `scripts/train_lora.py` | Curvas de aprendizaje, 3 semillas |
| Demo | `app/app.py` | Esqueleto Gradio con aviso legal |

## Cómo ejecutar

```powershell
# Sin GPU (BM25, umbral y pruebas): basta numpy, pandas, pyyaml, pytest
python -m pytest -q
python scripts/run_retrieval.py --retrievers bm25

# Con GPU (Colab: notebooks/Fase3_Colab.ipynb)
pip install -r requirements.txt
python scripts/run_retrieval.py                       # bm25, dense, hybrid + τ
python scripts/run_generation.py --limit 120          # A, B, RAG, RAG sin rechazo, Llama
python scripts/train_lora.py                          # opcional: curvas QLoRA
python app/app.py                                     # demo
```

## Estado (02/12/2026)

| Parte | Estado |
|---|---|
| Código de la fase + 14 pruebas automáticas | Hecho, pruebas pasan |
| BM25 en validación + umbral | Hecho con datos reales (ver `results/`) |
| Recuperador denso e híbrido | Hecho en validación (RTX 3060 local) |
| Generadores y baselines | Hecho con Qwen (A, B, RAG, RAG sin rechazo); Llama 3.2 recortado (falta `HF_TOKEN`) |
| Adaptador LoRA medido | Hecho: deja la cita en 0 %, no se usa |
| Demo Gradio | Funciona en local (`python app/app.py`) |
| Configuración final | Congelada el 04/12: `config/final_sprint2.yaml` (denso, k=3, τ=0.849, Qwen sin LoRA) |
| QLoRA y curvas | Hecho con 3 semillas (val final 0.515 ± 0.103). Gráfica: `python scripts/train_lora.py --plot-only` |

Detalle metodológico, resultados y aseguramiento de calidad: `docs/Fase3_Ingenieria_del_Modelo.md`.
