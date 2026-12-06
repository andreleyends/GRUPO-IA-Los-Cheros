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

**Corrida oficial:** Colab con GPU Tesla T4, 05–06/12/2026, una sola corrida.

- 243 preguntas × 4 sistemas = 972 respuestas, sin duplicados.
- Métricas de calidad sobre las 214 preguntas con respuesta.

Detalle completo en `results/report_test.md` y `results/error_analysis_test.md`; figuras en `results/figures/`.

### 5.1 Comparación de sistemas (IC 95 % bootstrap)

| Sistema | Rechazo correcto | Rechazo indebido | Cita correcta (global) | BERTScore-F1 | ROUGE-L | Fidelidad NLI* | Latencia p50 | VRAM pico |
|---|---|---|---|---|---|---|---|---|
| A · Qwen sin recuperación | 0 % | 0 % | 30.8 % [24.8–36.9] | 0.676 | 0.163 | 14.0 % | 3.8 s | 2.2 GB |
| B · BM25 extractivo | 86.2 % [72.4–96.6] | 1.4 % | **86.9 %** [82.2–91.1] | **0.885** | **0.716** | 31.0 % | **3 ms** | — (CPU) |
| **RAG Qwen + umbral (final)** | **100 %** | 3.3 % [1.4–5.6] | 73.4 % [67.3–79.4] | 0.791 | 0.493 | **44.6 %** | 8.3 s | 2.3 GB |
| RAG Qwen sin rechazo | 0 % | 0 % | 78.0 % [72.4–83.6] | 0.771 | 0.437 | 40.5 % | 12.1 s | 2.4 GB |

\* La fidelidad NLI subestima: ver la sección 7, punto 3. Sirve para comparar sistemas, no como valor absoluto.

### 5.2 Hipótesis (α = 0.05)

| Hipótesis | Decisión | Evidencia principal |
|---|---|---|
| **H1** RAG > mismo generador sin recuperación | **Se acepta** | BERTScore +0.116 [0.104, 0.128], p = 7·10⁻³³; fidelidad +30.6 pp [24.6, 36.7], p = 4·10⁻¹⁵; cita correcta +42.5 pp [34.1, 50.5], McNemar p = 1·10⁻¹⁹ |
| **H2** Denso > BM25 en parafraseadas, empate en literales | **No se acepta** | BM25 gana en **ambos** subconjuntos. Parafraseadas: recall@5 96.3 % frente a 84.1 % (p = 0.001). Literales: 95.3 % frente a 83.2 % (p = 0.002) |
| **H3** El umbral reduce las alucinaciones | **Se acepta** | Alucinación en preguntas sin respuesta: 100 % → 0 % (29/29 discordantes, p = 4·10⁻⁹). Costo: rechazo indebido 0 % → 3.3 % (7/214, p = 0.016) |

### 5.3 Recuperación (214 preguntas con respuesta)

| Recuperador | recall@1 | recall@3 | recall@5 | MRR | Rechazo correcto / indebido con τ de validación | Indexación (T4) |
|---|---|---|---|---|---|---|
| BM25 | 0.883 | 0.953 | 0.958 | 0.918 | 86.2 % / 1.4 % | 0.2 s |
| Denso e5-base (final) | 0.715 | 0.799 | 0.836 | 0.769 | **100 % / 3.3 %** | 54.6 s |
| Híbrido RRF | 0.804 | 0.869 | 0.902 | 0.847 | 89.7 % / 17.3 % | — |

El τ calibrado en validación se **transfiere bien** a prueba:

- En validación, el denso rechazaba 100 % / 1.9 %; en prueba, 100 % / 3.3 %.
- El híbrido sigue siendo el peor para rechazar. Esto confirma la elección del denso por el rechazo y no por el
  recall.

### 5.4 Análisis de errores del sistema final (`results/error_analysis_test.md`)

| Categoría | n | % de 243 |
|---|---|---|
| Correcta (recupera la fuente y la cita bien) | 141 | 58.0 % |
| Rechazo correcto | 29 | 11.9 % |
| Falla de recuperación (no trae el artículo y no lo cita) | 23 | 9.5 % |
| Sin cita | 22 | 9.1 % |
| Cita copiada de la pregunta (no recuperó la fuente, pero la pregunta trae el número) | 16 | 6.6 % |
| Rechazo indebido por el umbral | 7 | 2.9 % |
| Cita incorrecta | 5 | 2.1 % |

**Matriz de confusión del rechazo:**

| | Rechazó | Respondió |
|---|---|---|
| Con respuesta | 7 | 207 |
| Sin respuesta | 29 | 0 |

- Precisión del rechazo: 29/36 = 80.6 %.
- Sensibilidad del rechazo: 29/29 = 100 %.

**Sesgo por norma:** el rendimiento no es uniforme.

- **Res. 000030-2021-SINEACE/CDAH: 8.3 % de cita correcta** (1 de 12). El recuperador denso devuelve siempre sus
  artículos 1, 4 y 5 en lugar de los artículos 20–24 que se preguntan, y el modelo termina citando "Artículo 2".
  Esto se revisó a mano: es un error real, no del verificador de citas.
- **Ley 28740:** 40 % de rechazo indebido (4 de 10).
- **TUO Ley 27444 y Ley 30220:** 82–86 %.

Las normas con menos fragmentos y con artículos de redacción parecida salen perjudicadas. Muestras pequeñas: n = 8–14.

**Literal frente a "parafraseada":** 72.9 % frente a 73.8 % de cita correcta. No hay diferencia, porque las dos
formas de pregunta llevan el número del artículo (ver la sección 7, punto 1).

### 5.5 Lectura de los resultados (criterio 10)

1. **La recuperación es lo que más aporta.** Con el mismo modelo, recuperar sube la cita correcta de 30.8 % a 73.4 %
   y la fidelidad de 14 % a 45 %. Sin recuperación, Qwen solo acierta cuando repite el artículo que trae la pregunta.
2. **El umbral elimina las alucinaciones en preguntas fuera del corpus**, a un costo pequeño pero significativo:
   7 preguntas válidas rechazadas, 4 de ellas de la Ley 28740. Es el compromiso esperado para un asistente legal:
   es preferible "no sé" a inventar un artículo.
3. **Hallazgo honesto: el baseline B (BM25 extractivo) supera al RAG** en cita correcta (86.9 % frente a 73.4 %),
   BERTScore y ROUGE. Además responde en 3 ms y sin GPU. Hay dos razones:
   - BM25 recupera mejor con estas preguntas (H2).
   - La referencia es el inicio del artículo, que es justo lo que B copia.

   El RAG tiene mayor fidelidad (45 % frente a 31 %) y rechaza mejor (100 % frente a 86 %). Además, redacta la
   respuesta para la pregunta, cosa que B no hace. Con preguntas reales, sin el número de artículo, la ventaja de BM25
   debería reducirse (Fase 3, sección 5), pero este conjunto no permite comprobarlo.
4. **H2 no se acepta y no se puede generalizar**: es la consecuencia directa de las preguntas de plantilla. La
   mejora inmediata sería un recuperador **híbrido para buscar + el umbral del denso para rechazar**, o volver a
   generar las preguntas sin el número de artículo. Queda como trabajo futuro.

### 5.6 Demo desplegada (Fase 5)

Las 14 pruebas de humo contra la demo publicada desde Colab dieron **9/14 correctas**, el mismo resultado que en la
Fase 3 (`../Fase 5/results/demo_pruebas_colab.jsonl`):

- **Fuera del corpus:** rechaza las 3 preguntas, en menos de 0.2 s.
- **Naturales:** acierta 5 de 9. Las 4 fallas se reparten así:
  - P06 y P09: no recupera el artículo esperado;
  - P03 y P04: recupera el artículo, pero no lo cita.
- **Sin recuperación (P14):** falla. Era lo esperado, porque muestra al modelo solo, sin fuentes.

### 5.7 Vinculación con los ODS (criterios 3 y 10)

La Fase 1 (sección 2.8) vinculó el proyecto con dos ODS:

- **ODS 16**, meta 16.6 (instituciones eficaces, transparentes y que rinden cuentas) y meta 16.10 (acceso público a
  la información).
- **ODS 4**, meta 4.3 (acceso igualitario a una educación superior de calidad, incluida la universitaria).

Como **indicador del proyecto** fijó el **porcentaje de respuestas con la cita correcta**. Su valor medido en el
conjunto de prueba es:

| Indicador ODS (prueba) | Sin recuperación (A) | **Sistema final (RAG + umbral)** |
|---|---|---|
| Respuestas con la cita correcta (sobre 214 preguntas con respuesta) | 30.8 % [24.8–36.9] | **73.4 % [67.3–79.4]** |
| Preguntas fuera del corpus rechazadas en lugar de inventar una respuesta | 0 % | **100 %** (29 de 29) |

**Aporte al ODS 16 (meta 16.10, acceso a la información):** el sistema acerca normas públicas a personas que no están
familiarizadas con textos legales. Lo hace con tres elementos de transparencia:

- cita el artículo en 3 de cada 4 respuestas, frente a menos de 1 de cada 3 del mismo modelo sin recuperación;
- muestra siempre los fragmentos que usó, para que el usuario verifique la fuente;
- responde "No encuentro esta información" en lugar de inventar, lo que evita una información falsa que parezca
  oficial.

**Aporte al ODS 4 (meta 4.3):** el corpus incluye las normas que regulan la universidad peruana (Ley Universitaria
30220, Ley 28740 del SINEACE y las resoluciones de SUNEDU y SINEACE). Así, estudiantes y docentes pueden conocer sus
derechos y deberes. En las preguntas de la Ley 30220 la cita correcta llega a 86.4 %.

**Límites del aporte (visión holística):**

- **Equidad entre normas.** La meta 4.3 habla de acceso *igualitario*, y el sistema no rinde igual con todas las
  normas. La resolución del SINEACE, que regula la calidad universitaria, solo alcanza 8.3 % de cita correcta. La
  Ley 28740 tiene 40 % de rechazos indebidos. Quien consulte justo esas normas recibe un servicio peor. Antes de un
  uso real, hay que mejorar la recuperación en esas normas (sección 5.5, punto 4).
- **Responsabilidad.** Una respuesta de cada cuatro no trae la cita correcta. Por eso el sistema **orienta y no
  sustituye** la asesoría legal; la demo lo advierte en un aviso visible. Esto es coherente con la Recomendación
  sobre la Ética de la IA de la UNESCO (2021), que pide supervisión humana y transparencia.
- **Privacidad (Ley N.° 29733).** La demo no guarda las consultas y el corpus solo contiene normas públicas. Así,
  el acceso a la información no se paga con datos personales del usuario.
- **Sostenibilidad.** El sistema final corre en una GPU gratuita (T4, 2.4 GB de VRAM). El baseline BM25 extractivo
  responde sin GPU y cita bien el 86.9 % con estas preguntas. Para una institución con pocos recursos sería una opción
  de bajo costo, aunque sin la redacción adaptada a la pregunta.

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
   artículo), no responder bien.
   - **El juez NLI subestima mucho la fidelidad:** en 186 respuestas de B que copian literalmente el artículo
     correcto, solo marcó como respaldado el 34 %, cuando debería acercarse al 100 %.
   - Por eso la fidelidad se usa para **comparar** sistemas con el mismo juez (H1), no como porcentaje absoluto.
     H1 no depende solo de ella: BERTScore y la cita correcta también la sostienen.
   - Para corregirlo, conviene una revisión manual de 50 respuestas, en la línea de `kappa_review_50.csv` de la
     Fase 2.
4. **El corpus tiene fecha de corte (01/12/2026)** y la respuesta puede quedar desactualizada si una norma cambia.
   Eso se trata en la Fase 6 (monitoreo).
