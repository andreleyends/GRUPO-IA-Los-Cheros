# Fase 2 · Reporte de validación de calidad

**Estado global:** pass

| ID | Verificación | Valor | Meta | Estado |
|----|--------------|-------|------|--------|
| C1 | Normas incluidas con fecha de corte | 7 | 7 | pass |
| C2 | Normas con URL de origen, fecha y SHA-256 | 7/7 | 100% | pass |
| C3 | Fragmentos con metadatos completos | 100.0% | 100% | pass |
| C4 | Pares pregunta-respuesta generados | 1620 | >= 1000 | pass |
| C5 | Preguntas únicas | 1620/1620 | 100% | pass |
| C6 | Pares respondibles enlazados a un fragmento existente | 1620/1620 | 100% | pass |
| C7 | Fuga entre particiones (grupos y fragmentos compartidos) | grupos=0, chunks=0 | 0 y 0 | pass |
| C8 | Particiones train/val/test no vacías | ninguna | ninguna | pass |
| C9 | Proporción de preguntas sin respuesta | 11.98% | 10% - 15% | pass |
| M1 | Artículos bien segmentados (muestreo 10/norma, revisión manual) | plantilla generada: segmentation_review_sample.csv | >= 95% | pending |
| M2 | Acuerdo entre revisores (kappa, 50 ítems) | plantilla generada: kappa_review_50.csv | >= 0.6 | pending |

> M1 y M2 quedan **pendientes** hasta que el equipo complete las plantillas CSV con la revisión manual.
