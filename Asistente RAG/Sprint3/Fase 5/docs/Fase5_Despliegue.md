# Fase 5 · Despliegue (CRISP-ML(Q)) — Sprint 3

> Se despliega **sin cambios** la demo Gradio de la Fase 3 (`Sprint2/Fase 3/app/app.py`) con la configuración
> congelada: denso e5-base + FAISS, k = 3, τ = 0.849 y Qwen2.5-1.5B. Criterios **5** (demostración funcional) y
> **8** (requerimientos computacionales).

## 1. Dos formas de desplegar

| | **A. Colab con GPU (demo en vivo, feria)** | **B. Hugging Face Space (enlace permanente)** |
|---|---|---|
| Hardware | T4 de 16 GB (gratis) | CPU básica: 2 vCPU y 16 GB de RAM (gratis) |
| Generador | Qwen 4 bits NF4 (≈ 2.4 GB de VRAM) | Qwen en float32 sin cuantizar (≈ 6 GB de RAM; bitsandbytes necesita CUDA) |
| Latencia por respuesta | ≈ 8–15 s | ≈ 30–90 s |
| Enlace | `https://….gradio.live`, dura 72 h o hasta cerrar Colab | `https://huggingface.co/spaces/<usuario>/<nombre>`, permanente |
| Cómo | Celdas 5 y 6 de `Fase 4/notebooks/Sprint3_Colab.ipynb` | `python scripts/build_space.py` y subir la carpeta `space/` |

**Decisión:** en la feria se usa **A**, por la latencia. **B** queda como enlace permanente para el informe y el póster,
y como respaldo si Colab falla.

### A. Colab

1. Ejecutar las celdas 0 y 1 del notebook (clonar e instalar).
2. La celda 5 lanza `app.py --share` en segundo plano e imprime el enlace público.
3. La celda 6 corre las **14 pruebas de humo** de Marcela (`Sprint2/Fase 3/scripts/test_demo.py`) contra la demo ya
   desplegada:
   - 9 preguntas naturales;
   - 1 de plantilla;
   - 3 fuera del corpus, que debe rechazar;
   - 1 sin recuperación.

   El resultado queda en `fase5/demo_pruebas_colab.jsonl`.

### B. Hugging Face Space

```bash
python scripts/build_space.py          # crea Fase 5/space/ (no se sube a GitHub)
```

El script copia sin modificar `src/`, `app.py`, el corpus (`chunks.jsonl`, 824 fragmentos) y `thresholds_val.json`.
Si ya existe, copia también el índice denso, para que el Space no tenga que recodificar el corpus al arrancar. Además:

- reescribe solo las rutas de la configuración;
- agrega el `README.md` con la cabecera del Space y un `requirements.txt` sin bitsandbytes;
- al final comprueba que el paquete carga el corpus y el umbral.

Para publicarlo:

1. En huggingface.co: *New Space* → SDK **Gradio** → hardware **CPU basic** (gratis).
2. Subir el contenido de `space/` con *Files → Upload files*, o con
   `huggingface-cli upload <usuario>/<nombre> space/ . --repo-type space`.
3. Esperar la construcción (≈ 5–10 min). La primera consulta descarga Qwen (≈ 3 GB) y tarda más.

## 2. Requerimientos computacionales del despliegue (criterio 8)

| Recurso | Medido / esperado | Fuente |
|---|---|---|
| VRAM pico (Qwen 4 bits + e5) | ≈ 2.4 GB | Fase 3: RTX 3060. En prueba: `generation_test_meta.json` |
| Latencia de recuperación | ≈ 10–15 ms por consulta | `retrieval_test.csv` |
| Latencia de generación (GPU) | p50 ≈ 8.7 s, p95 ≈ 23 s | Fase 3. En prueba: `summary_test.csv` |
| Indexación del corpus (e5-base) | ≈ 18 s en GPU, una sola vez (queda en caché en `indexes/`) | `retrieval_test.csv` |
| Carga del modelo | ≈ 9 s en GPU | `generation_test_meta.json` |

**Compromiso:**

- El rechazo por umbral **ahorra la generación completa**: cuando el puntaje no supera τ, responde en milisegundos.
- BM25 extractivo responde en ≈ 1 ms y sin GPU, con cita correcta parecida en preguntas de plantilla. Pero no redacta
  la respuesta ni la adapta a la pregunta.
- La GPU solo se justifica por la generación.

## 3. Privacidad y uso responsable (criterio 3)

- La demo **no guarda** preguntas ni respuestas (Ley N.° 29733). No hay registro de consultas, ni en Colab ni en el
  Space.
- Muestra un aviso visible: no reemplaza a un abogado, hay que verificar el artículo citado, y el corpus tiene fecha
  de corte 01/12/2026.
- Siempre muestra los **fragmentos recuperados** con norma, artículo y puntaje, para que el usuario verifique la fuente
  (transparencia).
- En el Space, Hugging Face guarda registros técnicos del servidor. Por eso se recomienda no escribir datos
  personales en las consultas, y conviene decirlo en la sustentación.

## 4. Pendiente para la Fase 6 (Sprint 4)

Monitoreo:

- deriva del corpus, cuando cambia una norma: reindexar y recalibrar τ en validación;
- tasa de rechazo en uso real;
- revisión periódica de alucinaciones con una muestra manual.
