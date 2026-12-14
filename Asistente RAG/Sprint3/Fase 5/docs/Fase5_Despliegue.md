# Fase 5 · Despliegue (CRISP-ML(Q)) — Sprint 3

> Se despliega **sin cambios** la demo Gradio de la Fase 3 (`Sprint2/Fase 3/app/app.py`) con la configuración
> congelada: denso e5-base + FAISS, k = 3, τ = 0.849 y Qwen2.5-1.5B. Criterios **5** (demostración funcional) y
> **8** (requerimientos computacionales).

## 0. Interfaz (rediseño del Sprint 3)

`app/app.py` reemplaza la interfaz de la Fase 3 sin cambiar el sistema: mismo recuperador, k, τ y modelo, porque
importa el código de `Sprint2/Fase 3/src`. La idea central es que **la fuente se vea al lado de la respuesta**.

**Identidad visual jurídica.** Membrete azul noche con un sello de balanza en latón y un guilloché, el grabado de seguridad de títulos y billetes, más los datos del corpus (7 normas, 824 fragmentos, corte al 01/12/2026). La vista inicial explica en tres pasos cómo responde, y la hoja de respuesta lleva el sello como marca de agua. Usa el color
lacre de los sellos notariales para la acción y la cita, y latón para los avisos. La tipografía es Libre Caslon, la de
los libros de leyes. Los artículos se muestran con el formato de *El Peruano*: "**Artículo 6.-** *Principio de
finalidad.* Texto…", bajo el título "Base legal consultada". La lista de normas lleva los códigos N01–N07 del corpus.

- **La respuesta y su cita, enlazadas.** La cita aparece marcada dentro de la respuesta. El artículo citado se
  destaca entre los artículos consultados con un borde azul y la nota "Citado en la respuesta". Su texto se muestra
  en tipografía de lectura (Libre Caslon), para verificarlo sin salir de la página.
- **El rechazo se explica.** Muestra la similitud del artículo más parecido frente al umbral τ (H3). Los artículos
  quedan plegados, para no distraer con textos que no responden la pregunta.
- **Cada etapa se ve mientras ocurre.** Primero aparece "Buscando en las 7 normas…" y los artículos recuperados.
  Después, la respuesta se escribe token a token: misma decodificación greedy, mismo prompt y mismo
  `max_new_tokens` que `HFGenerator.generate`, así que el texto final es el mismo. Sin GPU, una nota avisa que la
  redacción tarda alrededor de un minuto.
- **El modo sin búsqueda se advierte.** Al desmarcar "Buscar en las normas antes de responder" aparece el aviso de que
  el modelo responde de memoria. Sirve para mostrar H1 en vivo.
- **Ayudas para usarla:**
  - preguntas de ejemplo que la demo responde bien, más una fuera del corpus (un clic consulta directamente);
  - la lista de las 7 normas que conoce;
  - el tiempo de respuesta.
- **Calidad de la interfaz:**
  - funciona en celular: la respuesta aparece justo después de los ejemplos;
  - el foco del teclado es visible;
  - respeta la preferencia de movimiento reducido;
  - la respuesta del modelo se muestra como texto escapado, de modo que no puede inyectar código HTML.
- **Compatibilidad:** mantiene el endpoint `/responder` de la Fase 3, así que `scripts/test_demo.py` sigue
  funcionando.

Capturas en `results/capturas/`: `interfaz_inicio.png`, `interfaz_respuesta.png`, `interfaz_rechazo.png` e `interfaz_celular.png`. Se
tomaron en local con BM25 y el generador de prueba, por eso la respuesta es un texto fijo; con Qwen la respuesta es
real. Para revisar la interfaz sin GPU: `python app/app.py --retriever bm25 --fake-generator`.

## 1. Dos formas de desplegar

| | **A. Colab con GPU (demo en vivo, feria)** | **B. Hugging Face Space (enlace permanente)** |
|---|---|---|
| Hardware | T4 de 16 GB (gratis) | CPU básica: 2 vCPU y 16 GB de RAM (gratis) |
| Generador | Qwen 4 bits NF4 (≈ 2.4 GB de VRAM) | Qwen en float32 sin cuantizar (≈ 6 GB de RAM; bitsandbytes necesita CUDA) |
| Latencia por respuesta | ≈ 8–15 s | ≈ 30–90 s |
| Enlace | `https://….gradio.live`, dura 72 h o hasta cerrar Colab | `https://huggingface.co/spaces/<usuario>/<nombre>`, permanente |
| Cómo | Celdas 5 y 6 de `Fase 4/notebooks/Sprint3_Colab.ipynb` | `python scripts/build_space.py` y subir la carpeta `space/` |

**Decisión:** se usa **A**. Desde diciembre de 2026, Hugging Face exige la suscripción PRO para alojar Spaces de
Gradio, incluso en CPU básica: sin PRO responde `402 Payment Required` y gratis solo permite Spaces estáticos, que no
pueden ejecutar el modelo. **B** queda preparado: `python scripts/build_space.py --push <usuario>/<nombre>` lo
publica en un solo paso si el equipo activa PRO.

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

Medido en prueba con una Tesla T4 de Colab; entre paréntesis, la RTX 3060 de la Fase 3.

| Recurso | Medido | Fuente |
|---|---|---|
| VRAM pico (Qwen 4 bits + e5) | 2.4 GB de 16 GB (2.4 GB) | `Fase 4/results/generation_test_meta.json` |
| Latencia de recuperación (denso) | 12 ms p50 por consulta | `Fase 4/results/retrieval_test.csv` |
| Latencia total del RAG | p50 8.3 s, p95 18.4 s (8.7 s / 22.8 s) | `Fase 4/results/generation_test_summary.csv` |
| Rechazo por umbral | < 0.2 s, porque no llama al generador | `results/demo_pruebas_colab.jsonl` |
| Indexación del corpus (e5-base, 824 fragmentos) | 54.6 s (17.7 s), una sola vez; queda en caché en `indexes/` | `Fase 4/results/retrieval_test.csv` |
| Carga del modelo | 43 s (9.3 s) | `Fase 4/results/generation_test_meta.json` |
| Demo de punta a punta (14 pruebas) | 0.1–38 s por consulta; la primera incluye calentamiento | `results/demo_pruebas_colab.jsonl` |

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
