# Fase 4 · Evaluación (CRISP-ML(Q)) — Sprint 3 (07/12 – 11/12/2026)

> **Objetivo del sprint:** resultados en el conjunto de **prueba**, hipótesis H1–H3 contrastadas y demo desplegada.
> **Regla:** aquí no se ajusta nada. Se evalúa la configuración **congelada** el 04/12
> (`Sprint2/Fase 3/config/final_sprint2.yaml`) con el umbral τ calibrado en **validación**.
> Criterios de la rúbrica: **3, 5, 7, 8, 9 y 10**.

## 1. Qué se evalúa

| Sistema | Recuperador | Generador | Rechazo | Papel |
|---|---|---|---|---|
| A_qwen | — | Qwen2.5-1.5B (4 bits) | — | Baseline A: el mismo modelo sin recuperación (H1) |
| B_bm25_extractivo | BM25 | — (devuelve la oración) | τ BM25 | Baseline B: lo más simple posible |
| **rag_qwen** | e5-base + FAISS, k = 3 | Qwen2.5-1.5B (4 bits) | τ = 0.849 + instrucción | **Sistema final** |
| rag_qwen_sin_rechazo | e5-base + FAISS, k = 3 | Qwen2.5-1.5B (4 bits) | ninguno | Contraste de H3 |
| BM25 / denso / híbrido | — | — | τ de cada uno | Recuperación (H2) |

Conjunto de prueba: **243 preguntas** (214 con respuesta: 107 literales y 107 "parafraseadas"; 29 sin respuesta).
Se evalúan **todas**, no una muestra.

**Garantías de que la prueba no contamina el diseño**

- El código de la Fase 3 bloquea la prueba (`TestSetLocked`). La Fase 4 la abre de forma explícita en un solo lugar:
  `scripts/_common.py`, función `load_eval_split`.
- `scripts/_common.py`, función `setup` comprueba con `assert` que el recuperador, k, el modelo y τ son los de
  `final_sprint2.yaml` antes de correr.
- τ **no se recalibra** en prueba: se lee de `Sprint2/Fase 3/results/thresholds_val.json`
  (`scripts/run_test.py`, función `run_retrieval`).
- Todo el código se ensayó primero en **validación** (sección 6) y después se corrió la prueba una sola vez.

## 2. Métricas

| Métrica | Qué mide | Dónde se calcula |
|---|---|---|
| recall@k, MRR | El artículo fuente está entre los k primeros / en qué posición sale | `run_test.py` (reutiliza `src/retrieval/metrics.py`) |
| Rechazo correcto | % de preguntas **sin** respuesta que el sistema rechaza | `run_test.py` |
| Rechazo indebido | % de preguntas **con** respuesta que el sistema rechaza | `run_test.py` |
| Cita correcta | La respuesta cita la norma y el artículo fuente. Se reporta sobre las respondidas y de forma *global* (rechazar cuenta como error) | `run_test.py`, `hypotheses.py` |
| ROUGE-L | Solapamiento de palabras (subsecuencia común más larga) con la respuesta de referencia | `quality_metrics.py`, función `rouge_l_f1` |
| BERTScore-F1 | Similitud de significado con la referencia (bert-base-multilingual-cased) | `quality_metrics.py` |
| Fidelidad (NLI) | % de oraciones de la respuesta que el **artículo fuente** implica, según mDeBERTa-v3 XNLI multilingüe | `quality_metrics.py`, clase `NLIJudge` |
| Alucinación (H3) | Responder una pregunta que el corpus no cubre | `hypotheses.py`, función `h3` |
| Costo | Latencia p50/p95, VRAM pico, carga del modelo | `run_test.py` (reutiliza `src/cost.py`) |

La fidelidad se mide contra el artículo fuente y no contra lo recuperado. Así A, que no recupera nada, y el RAG se
miden con la misma vara. Una respuesta rechazada cuenta 0 en fidelidad.

## 3. Contraste de hipótesis (definidas en la Fase 1, α = 0.05)

Todas las comparaciones son **pareadas por pregunta**: los dos sistemas responden las mismas preguntas.

| Hipótesis | Compara | Prueba | Se acepta si |
|---|---|---|---|
| **H1** El RAG supera al mismo generador sin recuperación | rag_qwen frente a A_qwen | Wilcoxon pareado (BERTScore, fidelidad), McNemar exacto (cita correcta, respuesta respaldada), IC 95 % bootstrap | El RAG gana con p < 0.05 en BERTScore **y** en fidelidad |
| **H2** El denso supera a BM25 en parafraseadas; BM25 compite en literales | dense frente a bm25 por subconjunto | McNemar exacto (recall@3, recall@5), Wilcoxon (MRR), IC 95 % | El denso gana en recall@5 en parafraseadas (p < 0.05) y no hay diferencia significativa en literales |
| **H3** El umbral de rechazo reduce las alucinaciones | rag_qwen frente a rag_qwen_sin_rechazo | McNemar exacto sobre la alucinación en preguntas sin respuesta; también el rechazo indebido | La alucinación baja con p < 0.05 (el rechazo indebido se reporta) |

- **McNemar exacto:** solo cuentan las preguntas en que los sistemas discrepan. Es una prueba binomial sobre los pares
  discordantes.
- **Wilcoxon:** compara diferencias continuas pareadas sin suponer normalidad.
- **IC 95 % bootstrap:** 10 000 remuestreos de preguntas con semilla 42.
- Código: `scripts/stats_utils.py`, con pruebas en `tests/test_stats.py`.

## 4. Cómo se ejecuta

En **Colab con GPU** (T4) se usa `notebooks/Sprint3_Colab.ipynb`: celdas en orden, unas 2–3 h. Guarda en Google Drive
después de cada respuesta y continúa si Colab se corta.

```bash
python scripts/run_test.py --stage all        # recuperación + generación en prueba (GPU)
python scripts/quality_metrics.py              # ROUGE-L, BERTScore, fidelidad NLI (GPU)
python scripts/hypotheses.py                   # H1–H3, tablas y figuras (CPU)
python scripts/error_analysis.py               # análisis de errores y sesgo por norma (CPU)
python -m pytest -q tests                      # pruebas de la estadística
```

Ensayo sin GPU (validación, solo BM25 y el extractivo):
`python scripts/run_test.py --split val --retrievers bm25 --systems B_bm25_extractivo --out <carpeta>`.

**Salidas** (en `results/`):

| Archivo | Contenido |
|---|---|
| `retrieval_test.csv` y `retrieval_test_per_question.jsonl` | Recuperación |
| `refusal_test.csv` | Rechazo con el τ de validación |
| `generation_test.jsonl`, `generation_test_summary.csv` y `generation_test_meta.json` | Respuestas, resumen, VRAM y dispositivo |
| `quality_test.jsonl` | ROUGE-L, BERTScore y fidelidad por respuesta |
| `summary_test.csv`, `hypotheses_test.json` y **`report_test.md`** | Tablas con IC y decisión de H1–H3 |
| `error_analysis_test.md` y `errors_test.csv` | Análisis de errores |
| `figures/` | Sistemas con IC, costo frente a calidad, recall@k y matriz de confusión del rechazo |

## 5. Resultados en prueba

> **Pendiente de la corrida en Colab.** Al terminar, copiar `results/` aquí y completar esta sección con
> `results/report_test.md` (tablas y decisiones) y `results/error_analysis_test.md`.

## 6. Ensayo en validación (verificación del código, **no** son resultados finales)

Antes de abrir la prueba, cada script se corrió con los datos de **validación** de la Fase 3
(`results/ensayo_val/`):

- `run_test.py` reproduce **exactamente** los números de BM25 de Marcela: recall@5 0.940, MRR 0.853, rechazo
  correcto 93.1 % e indebido 5.1 %. Eso confirma que la Fase 4 usa el mismo pipeline.
- Con las respuestas de validación de la Fase 3:
  - **H1 (cita):** el RAG cita bien el 80.0 % frente al 17.5 % de A (McNemar p ≈ 2·10⁻¹⁸). ROUGE-L 0.443 frente
    a 0.159. Falta BERTScore y fidelidad, que necesitan GPU.
  - **H2:** el denso queda **por debajo** de BM25 con diferencia significativa en literales **y** en parafraseadas
    (recall@5 0.833 frente a 0.944; p = 0.004). En validación H2 no se acepta. Es coherente con la limitación de
    las preguntas de plantilla.
  - **H3:** sin umbral, el RAG respondió las 29 preguntas sin respuesta; con umbral, ninguna (p ≈ 4·10⁻⁹). El rechazo
    indebido sube de 0 % a 1.7 %, una diferencia no significativa (p = 0.5).
- **Hallazgo del análisis de errores:** en 9 de 120 preguntas (6 %) el RAG **no recuperó** el artículo fuente, pero
  igual lo citó bien, porque la pregunta trae el número del artículo. El script lo separa como
  *"cita copiada de la pregunta"* para no contarlo como mérito del recuperador. Es evidencia cuantitativa de la
  limitación de la sección 7.

## 7. Limitaciones que se declaran (criterio 10)

1. **Preguntas de plantilla:** todas incluyen el número y el título del artículo. Esto favorece a BM25 (H2), infla
   la cita correcta del RAG y de A (H1), y hace fácil el rechazo (H3). Ver la sección 5 de la Fase 3.
2. **Un solo generador:** Llama 3.2 1B no se evaluó por falta de `HF_TOKEN`. Si se consigue, se agrega
   `rag_llama` en la celda 2 del notebook.
3. **Las métricas automáticas son aproximaciones:** BERTScore y ROUGE premian parecerse a la referencia (el inicio del
   artículo), no responder bien. El juez NLI también se equivoca, sobre todo con oraciones largas truncadas a 512
   tokens. Se recomienda una revisión manual de 50 respuestas para validar el juez.
4. **El corpus tiene fecha de corte (01/12/2026)** y la respuesta puede quedar desactualizada si una norma cambia.
   Eso se trata en la Fase 6 (monitoreo).
