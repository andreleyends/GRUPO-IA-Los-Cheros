# Demo pública · Asistente RAG sobre normativa peruana

**Enlace:** https://873a0b24997ae6e908.gradio.live

Demo en Gradio del sistema final (Fase 5): denso multilingual-e5-base + FAISS, k = 3, umbral τ = 0.849 y
Qwen2.5-1.5B-Instruct en 4 bits. Corre en Google Colab con GPU T4 (`Sprint3/Fase 4/notebooks/Sprint3_Colab.ipynb`).

> El enlace `gradio.live` es temporal: dura hasta 72 horas o hasta que se cierre la sesión de Colab.
> Si ya no abre, vuelve a ejecutar las celdas de la demo en el notebook y reemplaza el enlace aquí.

Cómo probarla:

1. Haz una pregunta sobre una de las 7 normas (por ejemplo, la Ley 30220): responde con la cita `[Norma, Artículo N]`.
2. Haz una pregunta fuera del corpus: el sistema la rechaza y muestra la similitud frente a τ (H3).
3. Desmarca "Buscar en las normas antes de responder": el modelo responde de memoria (H1).

La demo no guarda preguntas ni respuestas (Ley N.° 29733). Orienta y no reemplaza la asesoría legal.
