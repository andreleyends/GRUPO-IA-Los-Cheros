# FASE 3: Ingeniería del Modelo (CRISP-ML(Q))

**Sprint 2 · 30/11/2026 – 05/12/2026** · Asistente RAG sobre normativa peruana
Equipo: Huamantalla Ríos, Diego Miguel (022100354D) · Latorre Campos, Andre Ismael (022101034C) ·
Ordoñez Paniura, Marcela Leonor (022100735H) · Suel Monrroy, David Joshua (022101091G)

> **Regla de la fase:** toda decisión (recuperador, k, umbral, generador) se toma con el conjunto de
> **validación**. El conjunto de **prueba** está bloqueado en el código (`TestSetLocked`) hasta la Fase 4.

---

## 1. Entrada de la fase

La Fase 2 (Sprint 1) entregó, en `Sprint1/Fase 2/data/processed/`:

| Producto | Contenido |
|---|---|
| `chunks.jsonl` | 824 fragmentos de 713 artículos de 7 normas, con norma, artículo, capítulo y `contextual_text` |
| `splits/{train,val,test}.jsonl` | 1,620 pares QA: train 1,132 · val 245 · test 243; 0 grupos y 0 fragmentos compartidos |

La Fase 3 indexa **todo el corpus** (el índice no se parte) y usa las particiones solo para las preguntas.

## 2. Arquitectura

```
Pregunta ──► Recuperador (BM25 | e5 + FAISS | híbrido RRF) ──► top-k fragmentos + puntaje
                                                         │
                            max puntaje < τ ? ──sí──► "No encuentro esta información en las normas indexadas."
                                                         │ no
                         Prompt con FRAGMENTOS + regla de cita [Norma, Artículo N] + regla de rechazo
                                                         ▼
                      Generador decoder-only 4 bits (Qwen2.5-1.5B-Instruct | Llama 3.2 1B) ──► respuesta con cita
```

**Justificación de la variante Transformer** (criterio 1). Para recuperar se usa un **encoder-only** (multilingual-e5),
porque solo hace falta un vector por texto. Para generar se usan **decoder-only** instruct pequeños, porque la tarea
pide texto libre condicionado a un contexto y seguir instrucciones (citar, rechazar), y en 4 bits caben en una GPU
gratuita. Un encoder-decoder (Flan-T5, mT5) se discute como contraste: su ventana de entrada típica (512 tokens) no
alcanza para 3 fragmentos + instrucciones sin truncar, y no está ajustado para seguir instrucciones en español.

*Dónde va:* (i) Informe → **Metodología** (diseño del sistema) y **Desarrollo** (justificación de la arquitectura).
(ii) Repo → `Sprint2/Fase 3/src/`. (iii) Criterios **1**, **4** y **5**.

## 3. Sistemas y variantes del diseño experimental

| Sistema | Recuperador | Generador | Rechazo | Para qué |
|---|---|---|---|---|
| **A_qwen** (baseline A) | — | Qwen2.5-1.5B | — | H1: el mismo generador sin recuperación |
| **B_bm25_extractivo** (baseline B) | BM25 | Oración extractiva | τ BM25 | Referencia léxica sin generador |
| **rag_qwen** (principal) | e5 + FAISS | Qwen2.5-1.5B | τ + instrucción | Sistema propuesto |
| **rag_qwen_sin_rechazo** | e5 + FAISS | Qwen2.5-1.5B | ninguno | H3: contraste |
| **rag_llama** | e5 + FAISS | Llama 3.2 1B | τ + instrucción | Arquitectura alternativa |
| Variantes de recuperación | BM25 · denso · híbrido RRF | — | — | H2; k = 1, 3, 5, 10 |
| QLoRA (opcional mínimo) | e5 + FAISS | Qwen2.5-1.5B + LoRA r=8 | τ | Curvas de aprendizaje, 3 semillas |

Decodificación greedy, semilla 42 y 3 semillas (42, 123, 2026) en el entrenamiento: corridas reproducibles.

*Dónde va:* (i) **Metodología** (diseño experimental) y **Desarrollo**. (ii) `scripts/run_generation.py`,
`config/fase3.yaml`. (iii) Criterio **9**.

## 4. Resultados en validación (02–03/12/2026, RTX 3060 Laptop 6 GB)

Entorno: Python 3.12.10, torch 2.6.0+cu124, transformers 5.25.1 (versiones exactas en `requirements-lock.txt`).

### 4.1 Recuperación (216 preguntas con respuesta)

| Recuperador | recall@1 | recall@3 | recall@5 | recall@10 | MRR | Indexación | Latencia p50 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.782 | 0.903 | **0.940** | **1.000** | **0.853** | 0.15 s | 1.1 ms |
| Denso (e5-base + FAISS) | 0.648 | 0.787 | 0.833 | 0.903 | 0.732 | 17.7 s (GPU) | 11.6 ms |
| Híbrido RRF | **0.796** | 0.889 | 0.917 | 0.972 | **0.853** | — (reusa ambos) | 12.6 ms |

Por subconjunto (recall@5): BM25 0.935 literal / 0.944 "parafraseada"; denso 0.833 / 0.833; híbrido 0.917 / 0.917.
Con estas preguntas de plantilla BM25 supera al denso (sección 5).

### 4.2 Umbral de rechazo (245 preguntas: 216 con respuesta, 29 sin respuesta)

| Recuperador | τ | Rechazo correcto | Rechazo indebido |
|---|---|---|---|
| BM25 | 10.61 | 93.1 % | 5.1 % |
| **Denso** | **0.849** (coseno) | **100.0 %** | **1.9 %** |
| Híbrido | 0.0323 (RRF) | 79.3 % | 18.5 % |

La similitud coseno del recuperador denso es la mejor señal para decidir cuándo rechazar.

### 4.3 Generación (149 preguntas: 120 con respuesta, balanceadas por estilo, + 29 sin respuesta)

| Sistema | Rechazo correcto | Rechazo indebido | Con cita | Cita correcta | Latencia p50 | VRAM pico |
|---|---|---|---|---|---|---|
| A · Qwen2.5-1.5B sin recuperación | 0 % | 0 % | 21.7 % | 17.5 % | 3.6 s | 1.1 GB |
| B · BM25 extractivo | 93.1 % | 5.8 % | 100 % | 85.0 % | 1 ms | — |
| **RAG Qwen + umbral (principal)** | **100 %** | **1.7 %** | 90.7 % | 81.4 % | 8.7 s | 2.4 GB |
| RAG Qwen sin rechazo | 0 % | 0 % | 90.0 % | 81.7 % | 14.7 s | 2.5 GB |

"Con cita" y "cita correcta" se calculan sobre las respuestas no rechazadas. Carga del modelo: 9.3 s.

**Lectura preliminar (se decide en la Fase 4 con el conjunto de prueba y pruebas estadísticas):**

- **H3:** sin la regla de rechazo, el RAG respondió las 29 preguntas que el corpus no cubre (0 % de rechazo); con
  umbral e instrucción rechazó las 29 y solo 2 de 120 con respuesta.
- **H1 (cita):** con recuperación, la cita correcta pasa de 17.5 % a 81.4 %. Sin recuperación, el modelo solo acierta
  cuando repite el artículo que trae la pregunta.
- **Costo:** Qwen2.5-1.5B en 4 bits cabe con holgura en 6 GB (2.5 GB pico). La generación domina la latencia
  (≈ 8–15 s por respuesta, hasta 256 tokens) frente a la recuperación (≈ 1–13 ms).
- **Ajuste del prompt (en validación):** el modelo copiaba el texto "[Norma, Artículo N]" en vez de la norma real.
  Se reemplazó por un ejemplo concreto y un recordatorio al final del mensaje: en una prueba de 12 preguntas la cita
  correcta pasó de 2 a 9.

### 4.4 Ajuste QLoRA de Qwen2.5-1.5B (03–04/12/2026)

Configuración: LoRA r=8, alpha 16, dropout 0.05 sobre q/k/v/o_proj (2.18 M parámetros entrenables, 0.14 % del
modelo), lr 2e-4, 2 épocas, acumulación de gradiente 8, 600 ejemplos de train y 120 de val, contexto del recuperador
denso (k=3). La pérdida se calcula solo sobre los tokens de la respuesta.

| Semilla | Val antes de entrenar | Val al final de la época 1 | Val final (época 2) | Train al final |
|---|---|---|---|---|
| 42 | 0.921 | 0.621 | 0.619 | 0.402 |
| 123 | 0.695 | 0.431 | 0.413 | 0.327 |
| 2026 | 0.794 | 0.517 | 0.513 | 0.366 |
| **Media ± d.e. (3 semillas)** | 0.803 | 0.523 | **0.515 ± 0.103** | 0.365 |

**Lectura:**

- **No hay sobreajuste:** la pérdida de validación no sube en ninguna semilla.
- **La validación se estanca después de la época 1:** baja menos de 0.02 en la época 2. Una época bastaría.
- **Train queda por debajo de val** (≈ 0.35 frente a ≈ 0.5). Es la brecha esperada y no crece.
- **Cuidado al comparar semillas:** el subconjunto de 120 preguntas de validación se sortea con la semilla, así que cada
  semilla se evalúa con preguntas distintas. Parte de la diferencia entre 0.62 y 0.41 viene de eso y no del
  entrenamiento. Para la Fase 4 conviene fijar el subconjunto de validación.
- **Lo que aprende el modelo:** las respuestas de referencia son el inicio del artículo (sección 5), así que una
  pérdida baja significa que copia mejor ese inicio, no que razone mejor. La medición de abajo lo confirma.
- **Costo:** unas 6 horas por semilla en la RTX 3060 Laptop. La semilla 2026 se cayó una vez con
  "CUDA error: unknown error" (fallo del driver, no de memoria); al relanzarla sola terminó sin problemas.

Archivos: `results/lora_curves_seed<s>.csv`, `results/lora_curves.png`, adaptadores en `models/lora_qwen_seed<s>/`
(no se suben a GitHub). Para rehacer la gráfica sin entrenar: `python scripts/train_lora.py --plot-only`.

**Medición del adaptador en validación (04/12/2026, semilla 42, mismas 149 preguntas de la sección 4.3):**

| Sistema | Rechazo correcto | Rechazo indebido | Con cita | Cita correcta | Latencia p50 | VRAM pico | Carga |
|---|---|---|---|---|---|---|---|
| rag_qwen (sin LoRA) | 100 % | 1.7 % | 90.7 % | 81.4 % | 8.7 s | 2.4 GB | 9.3 s |
| rag_qwen_lora | 100 % | 1.7 % | **0 %** | **0 %** | 10.0 s | 2.4 GB | 15.0 s |

El rechazo es igual porque lo decide el umbral τ del recuperador, no el generador. Pero **con LoRA el modelo deja de
citar**: responde con el inicio del artículo palabra por palabra (≈ 62 palabras de media), igual que las respuestas de
referencia, que no traen cita. Sin cita no se cumple el objetivo del sistema, así que **el adaptador no entra en la
configuración final**. Para que LoRA sirva, las respuestas de entrenamiento tendrían que incluir la cita
(trabajo futuro). Se eligió la semilla 42 antes de ver resultados, por ser la semilla principal de la config.

Archivos: `results/generation_val_lora.jsonl`, `results/generation_val_lora_summary.csv`
(`python scripts/run_generation.py --systems rag_qwen_lora --suffix _lora`).

### 4.5 Recortes del Sprint 2

- **Llama 3.2 1B (recorte documentado, 04/12/2026):** es un modelo con licencia y en la máquina no hay token de
  Hugging Face (`HF_TOKEN`). El código ya lo soporta (`--systems rag_llama`). Si un integrante acepta la licencia y
  configura el token, se corre en el Sprint 3 solo en validación, antes de usar el conjunto de prueba. Si no, el
  informe compara un solo generador (Qwen2.5-1.5B), con y sin LoRA.
- **BERTScore, ROUGE y fidelidad con NLI:** se miden en la Fase 4.

Archivos: `results/retrieval_val.csv`, `results/thresholds_val.json`, `results/generation_val.jsonl`,
`results/generation_val_summary.csv`, `results/runs.jsonl`.

*Dónde va:* (i) **Desarrollo** (datos, gráficos y tablas de las métricas). (ii) `results/`. (iii) Criterios **8** y **9**.

## 5. Hallazgo sobre el conjunto de preguntas (afecta a H2)

Las 1,620 preguntas de la Fase 2 se generaron con **plantillas** (`generation = template-v1`), no con un LLM:

- Las literales tienen la forma *"¿Qué establece el Artículo 29 de la Ley 29733 sobre [título del artículo]?"*.
- Las "parafraseadas" solo cambian el verbo o la preposición (*"¿Qué dispone…"*, *"…respecto de…"*). Siguen
  llevando el número y el título del artículo.
- La respuesta de referencia es el inicio del artículo (≈ 64 palabras).

**Consecuencias:**

1. **H2 no se puede probar con este conjunto.** No hay paráfrasis real, y el número y el título del artículo están en
   todas las preguntas, lo que favorece a BM25. Se ve en los resultados: literal y "parafraseada" dan casi el mismo
   recall@5 (0.935 frente a 0.944).
2. **H1 y la exactitud de cita quedan sesgadas a favor del RAG**, porque la pregunta dice qué artículo buscar.
3. **Las preguntas sin respuesta también son de plantilla** ("impuesto predial"…) y son fáciles de rechazar.
4. Si se entrena LoRA con estas respuestas, el modelo aprende a copiar el inicio del artículo.

**Recomendación (decisión del equipo):** antes de congelar el conjunto de prueba, regenerar al menos las preguntas
**parafraseadas** y las **sin respuesta** con un LLM distinto de Qwen y Llama. La Fase 2 ya trae `llm_backend.py`
para esto (`--qa-backend llm`). Las preguntas parafraseadas no deben incluir el número ni el título del artículo.
Si no hay tiempo, declarar la limitación en el informe y presentar H2 como no concluyente.

**Decisión para el avance del 04/12/2026:** el equipo quiere regenerar las preguntas, pero hoy no se puede: hace
falta un LLM distinto de Qwen y Llama, y en la máquina no hay clave de API ni Ollama. Para este avance:

- Los resultados de la sección 4 se presentan **con la limitación declarada**: preguntas de plantilla y H2 no
  concluyente.
- **No se reentrena nada.** Los índices y los modelos e5 y Qwen no dependen de las preguntas. El adaptador LoRA queda
  como está, entrenado con las preguntas de plantilla.
- **Si se regeneran antes del 07/12** (inicio de la Fase 4), solo se rehacen la división train/val/test, la
  calibración del umbral y la medición en validación: 1–2 h de GPU, sin entrenamiento. Después, el conjunto de
  prueba se congela.

*Dónde va:* (i) **Desarrollo** (restricciones de datos) y **Resultados** (limitaciones). (ii) Este documento.
(iii) Criterios **7** y **10**.

## 6. Requerimientos computacionales (criterio 8)

| Recurso | Dónde se mide | Qué se reporta |
|---|---|---|
| Tiempo de indexación | `run_retrieval.py` | segundos por recuperador (BM25: 0.11 s) |
| Latencia | `run_retrieval.py`, `run_generation.py` | p50 y p95, recuperación y generación por separado |
| VRAM pico | `run_generation.py` (`torch.cuda.max_memory_allocated`) | MB por generador en 4 bits |
| Carga del modelo | `run_generation.py` | segundos |
| Tokens del prompt | `run_generation.py` | media (efecto de k en la ventana de contexto) |

GPU disponibles: Colab o Kaggle (T4, 16 GB) y una RTX 3060 Laptop de 6 GB del equipo. Un modelo de 1.5B en 4 bits
debe caber en 6 GB; se confirma con la medición de VRAM pico.

## 7. Aseguramiento de calidad de la Fase 3

**Riesgos**

| Riesgo | Mitigación |
|---|---|
| Contaminar la evaluación usando el conjunto de prueba | `load_split("test")` lanza `TestSetLocked`; τ y k se eligen en validación |
| Olvidar los prefijos de e5 | Prefijos en la config y en `DenseIndex` |
| El generador ignora el contexto o inventa artículos | Prompt con cita obligatoria; se mide `con_cita` y `cita_correcta` |
| Falta de memoria en la GPU | 4 bits, un generador cargado a la vez (`unload()`), medición de VRAM |
| Llama 3.2 no descarga (licencia) | Aceptar la licencia y usar `HF_TOKEN`; si falla, documentar y usar otra variante |
| Sobreajuste de LoRA | Curvas de entrenamiento y validación por semilla |
| Preguntas de plantilla (sección 5) | Regenerar parafraseadas y sin respuesta, o declarar H2 como no concluyente |

**Métricas de calidad de la fase:** 14/14 pruebas automáticas pasan; recall@k y MRR en validación; τ con rechazo
correcto e indebido; `con_cita` y `cita_correcta` por sistema; VRAM pico y latencia p50/p95.

**Checklist (definición de terminado del Sprint 2)**

- [x] Código de recuperación, generación, umbral, costo y demo, con pruebas (`python -m pytest -q`)
- [x] BM25 en validación + umbral calibrado
- [x] Bloqueo del conjunto de prueba en el código
- [x] Recuperador denso e híbrido en validación (RTX 3060 local)
- [x] Baselines A y B, RAG con Qwen y RAG sin rechazo en validación
- [x] RAG con Llama 3.2: recorte documentado (falta `HF_TOKEN`, sección 4.5)
- [x] Adaptador LoRA medido en validación (sección 4.4): no entra en la configuración final
- [x] Curvas QLoRA con 3 semillas (42, 123, 2026)
- [x] Tabla de costo: VRAM, indexación y latencia (secciones 4.1 y 4.3)
- [x] Configuración final congelada el 04/12 (`config/final_sprint2.yaml`, sección 9)
- [x] Decisión sobre el conjunto de preguntas para el avance: limitación declarada (sección 5)
- [x] Gradio v0 funcionando con el modelo cargado (sección 9)

## 8. Backlog del sprint

| Tarea | Estado |
|---|---|
| Correr `run_retrieval.py` (BM25, denso e híbrido) | Hecho (02/12, RTX 3060 local) |
| `run_generation.py` con los sistemas; tabla de costo | Hecho con Qwen (03/12); Llama recortado |
| `train_lora.py` y curvas con 3 semillas | Hecho (03–04/12) |
| Medir el adaptador LoRA | Hecho (04/12): no se usa |
| Probar `app/app.py` y congelar la configuración | Hecho (04/12) |
| Decidir qué hacer con las preguntas de plantilla | Limitación declarada; regenerar antes del 07/12 si hay un LLM disponible |
| Review y retro del Sprint 2 | Pendiente: todo el equipo |

**Pasa al Sprint 3:** evaluación con el conjunto de prueba, BERTScore, ROUGE, fidelidad con NLI, pruebas
estadísticas entre sistemas y la demo final (Fase 5).

## 9. Configuración final congelada (04/12/2026)

Archivo: `config/final_sprint2.yaml`. Se eligió **solo con validación**.

| Componente | Elección | Motivo |
|---|---|---|
| Recuperador | Denso: multilingual-e5-base + FAISS | Mejor rechazo (100 % correcto, 1.9 % indebido) |
| Fragmentos al generador | k = 3 | Cabe en la ventana del modelo (≈ 720 tokens de prompt) |
| Umbral de rechazo | τ = 0.849 (similitud coseno) | Máxima exactitud balanceada en validación |
| Generador | Qwen2.5-1.5B-Instruct en 4 bits, sin LoRA | Cita en 90.7 % y cita correcta en 81.4 %; LoRA deja la cita en 0 % |
| Decodificación | Greedy, máximo 256 tokens | Reproducible |

**Prueba de la demo (04/12/2026, RTX 3060 Laptop):** `python app/app.py` levanta la interfaz en
`http://localhost:7860`, con el aviso legal.

**Pruebas de la demo** (`python scripts/test_demo.py` con la demo en marcha; detalle en `results/demo_pruebas.jsonl`).
Son 14 preguntas escritas a mano, fuera de los splits, con el artículo que las responde verificado en el corpus.
Es una prueba de funcionamiento, no la evaluación: la evaluación es la de la Fase 4 con el conjunto de prueba.

| ID | Tipo | Pregunta | Artículo esperado | Resultado |
|---|---|---|---|---|
| P01 | Natural | ¿En cuántos días debe practicarse una notificación? | TUO Ley 27444, Art. 24 | ✔ Correcta y citada (5 días) |
| P02 | Natural | ¿Cuál es el plazo máximo de un procedimiento de evaluación previa? | TUO Ley 27444, Art. 39 | ✔ Correcta y citada |
| P03 | Natural | ¿Cuáles son los derechos de los estudiantes universitarios? | Ley 30220, Art. 100 | ◐ Contenido correcto, **sin cita** |
| P04 | Natural | ¿Qué deberes tiene un docente universitario? | Ley 30220, Art. 87 | ✘ Recupera el Art. 87, pero responde con los Art. 79 y 82 |
| P05 | Natural | ¿Cuál es la finalidad del SINEACE? | Ley 28740, Art. 5 | ✔ Correcta y citada |
| P06 | Natural | ¿La acreditación de la calidad educativa es obligatoria? | Ley 28740, Art. 12 | ✘ No recupera el Art. 12 y el modelo rechaza (rechazo indebido) |
| P07 | Natural | ¿Qué órgano de la Sunedu ejerce la función de supervisión? | Res. 006-2017-SUNEDU-CD, Art. 7 | ✔ Correcta y citada |
| P08 | Natural | ¿Cuándo no se necesita el consentimiento del titular…? | Ley 29733, Art. 14 | ✔ Correcta y citada |
| P09 | Natural | ¿Quién debe demostrar que hubo consentimiento…? | D.S. 016-2024-JUS, Art. 9 | ✘ No recupera el Art. 9; responde sobre el consentimiento en general |
| P10 | Plantilla | ¿Qué establece el Artículo 9 de la D.S. 016-2024-JUS sobre…? | D.S. 016-2024-JUS, Art. 9 | ✔ Correcta y citada |
| P11 | Fuera del corpus | ¿Cuántos días de vacaciones le corresponden a un trabajador? | — | ✔ Rechaza |
| P12 | Fuera del corpus | ¿Cuál es la pena por robo agravado en el Código Penal? | — | ✔ Rechaza |
| P13 | Fuera del corpus | ¿Qué requisitos hay para sacar el pasaporte? | — | ✔ Rechaza |
| P14 | Sin recuperación | Igual que P02, con la casilla desmarcada | TUO Ley 27444, Art. 39 | ✘ Inventa ("10 días naturales") y cita un artículo falso (Ley 29733, Art. 6) |

**Resumen:** 9 de 14 correctas. Con recuperación, 6 de 9 preguntas naturales son correctas y citadas, más 1 correcta
sin cita. Las 3 preguntas fuera del corpus se rechazan. P14 muestra lo que el sistema evita: sin recuperación, el
modelo inventa plazos y artículos (hipótesis H1).

- **Dónde falla:** el recuperador no encuentra el artículo cuando la pregunta usa otras palabras que el título del
  artículo (P06, P09). La misma pregunta escrita con el título (P10) sí funciona. Es el problema de la sección 5: la
  validación de plantilla sobreestima el recall con preguntas reales.
- **Tiempos medidos en el navegador:**
  - Rechazo por umbral: 0.8 s.
  - Respuesta corta: 5.4–5.7 s.
  - Respuesta larga en lista (P03): 19.3 s.
  - Primera consulta tras arrancar: ≈ 40 s, porque además carga el modelo.

  El cliente de prueba suma ≈ 2–4 s de espera propia, por eso sus tiempos son mayores.
- Capturas: `results/capturas/demo_respuesta_con_cita.jpg` y `results/capturas/demo_rechazo.jpg`.
