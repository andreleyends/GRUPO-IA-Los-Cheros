# Sprint 3 (07/12 – 11/12/2026) · Fase 4 Evaluación + Fase 5 Despliegue

**Objetivo:** resultados en el conjunto de prueba, H1–H3 contrastadas y demo desplegada.
**Rúbrica:** criterios 3, 5, 7, 8, 9 y 10.

Reutiliza el código del Sprint 2 (`../Sprint2/Fase 3/src`) sin copiarlo ni modificarlo, y evalúa la configuración
congelada el 04/12 (`final_sprint2.yaml`).

```
Fase 4/
  scripts/_common.py          enlace con la Fase 3; abre la prueba y comprueba la config congelada
  scripts/run_test.py         recuperación + generación en prueba (se reanuda si Colab se corta)
  scripts/quality_metrics.py  ROUGE-L, BERTScore-F1, fidelidad con NLI
  scripts/stats_utils.py      McNemar exacto, Wilcoxon, IC 95 % bootstrap
  scripts/hypotheses.py       decisión de H1–H3, tablas y figuras
  scripts/error_analysis.py   categorías de error, matriz de confusión, sesgo por norma
  tests/test_stats.py         pruebas de la estadística
  notebooks/Sprint3_Colab.ipynb   corrida completa en GPU + demo en vivo
  results/ensayo_val/         ensayo en validación (verificación del código)
  docs/Fase4_Evaluacion.md
Fase 5/
  scripts/build_space.py      empaqueta la demo como Hugging Face Space
  docs/Fase5_Despliegue.md
```

## Pasos

1. Subir esta carpeta al repositorio. El notebook clona el repositorio desde GitHub.
2. Abrir `Fase 4/notebooks/Sprint3_Colab.ipynb` en Colab con GPU T4 y ejecutar las celdas en orden (≈ 2–3 h).
3. Descargar `resultados_sprint3.zip` y copiar su carpeta `results/` en `Fase 4/results/`.
4. Completar la sección 5 de `Fase 4/docs/Fase4_Evaluacion.md` con `report_test.md` y `error_analysis_test.md`.
5. Opcional: `python "Fase 5/scripts/build_space.py"` y subir `Fase 5/space/` a un Space de Hugging Face.

Sin GPU (ensayo): `cd "Fase 4"` y luego `python -m pytest -q tests`.
