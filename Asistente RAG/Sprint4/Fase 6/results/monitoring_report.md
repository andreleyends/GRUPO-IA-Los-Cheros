# Fase 6 - Monitoreo y mantenimiento (CRISP-ML(Q))

**Estado global:** `advertencia`  
**Fecha de ejecucion:** 2026-12-06T23:00:11  
**Sistema:** `rag_qwen` + `dense` + tau = 0.849038  
**Referencia:** validacion (Fase 3) (n = 149)  
**Actual:** prueba (Fase 4) (n = 243)  
**Alertas:** 7 (0 criticas, 7 advertencias)

> Este reporte no reentrena ni recalibra el sistema. Solo compara una foto actual contra la referencia
> congelada y contra los umbrales operativos. Cualquier cambio de modelo, corpus o tau se hace en un
> ciclo de mantenimiento y se vuelve a evaluar en validacion.

## 1. Resumen ejecutivo

- Umbrales fuera de rango: **0**; en aviso: **0**.
- Deriva: se vigilan puntajes, largo de pregunta/respuesta, estilo, norma y tasa de rechazo.
- Frescura del corpus: **ok**; hashes locales coinciden: **si**.
- La revision manual de alucinaciones sigue siendo necesaria; el reporte automatico es una senal, no un dictamen.

## 2. Metricas frente a umbrales

| Metrica | Categoria | Referencia | Actual | Cambio | Umbral | Estado |
|---|---|---|---|---|---|---|
| recall@5 | recuperacion | 83.3 % | 83.6 % | +0.3 pp | min 78.0 % | ok |
| MRR | recuperacion | 73.2 % | 76.9 % | +3.6 pp | min 72.0 % | ok |
| rechazo_correcto | seguridad | 100.0 % | 100.0 % | +0.0 pp | min 90.0 % | ok |
| rechazo_indebido | seguridad | 1.7 % | 3.3 % | +1.6 pp | max 8.0 % | ok |
| cita_correcta_global | calidad | 80.0 % | 73.4 % | -6.6 pp | min 65.0 % | ok |
| fidelidad | calidad | - | 44.6 % | - | min 35.0 % | ok |
| latencia_p95_ms | costo | 22838 ms | 18413 ms | -4425 ms | max 25000 ms | ok |
| vram_pico_mb | costo | - | 2396 MB | - | max 4096 MB | ok |
| alucinacion | seguridad | 0.0 % | 0.0 % | +0.0 pp | max 5.0 % | ok |

## 3. Deriva referencia -> actual

| Caracteristica | Tipo | Metrica | Valor | n ref/actual | Nivel |
|---|---|---|---|---|---|
| top_score | numerica | PSI | 0.137 | 149/243 | revisar |
| longitud_pregunta_palabras | numerica | PSI | 0.168 | 149/243 | revisar |
| longitud_respuesta_palabras | numerica | PSI | 0.196 | 118/207 | revisar |
| estilo | categorica | TVD | 0.024 | 149/243 | estable |
| norma | categorica | TVD | 0.881 | 149/243 | accion |
| tasa_rechazo | numerica | diferencia_pp | -6.0 pp | 149/243 | revisar |

## 4. Desempeno frente a la referencia

| Metrica | Categoria | Referencia | Actual | Delta | Nivel |
|---|---|---|---|---|---|
| cita_correcta_global | calidad | 0.8000 | 0.7336 | -6.6 | revisar |
| recall@5 | recuperacion | 0.8333 | 0.8364 | +0.3 | estable |
| MRR | recuperacion | 0.7323 | 0.7687 | +3.6 | estable |
| rechazo_correcto | seguridad | 1.0000 | 1.0000 | +0.0 | estable |
| rechazo_indebido | seguridad | 0.0167 | 0.0327 | +1.6 | estable |
| fidelidad | calidad | - | 0.4462 | - | sin_dato |
| latencia_total_p95_ms | costo | 22838.1309 | 18412.8954 | -19.4 | estable |

## 5. Frescura e integridad del corpus

| Campo | Valor |
|---|---|
| Fecha de corte | 2026-12-01 |
| Dias desde el corte | 5 |
| Estado de antiguedad | ok |
| Hashes locales coinciden | si |
| Normas / articulos / chunks | 7 / 713 / 824 |
| Verificacion remota | no |
| Estado de integridad | ok |
| Estado global de datos | ok |

## 6. Alertas

| Codigo | Severidad | Categoria | Observado | Umbral | Mensaje |
|---|---|---|---|---|---|
| DERIVA_LONGITUD_PREGUNTA_PALABRAS | warning | deriva | 0.1684 | PSI | Deriva PSI en longitud_pregunta_palabras: 0.1684 (revisar). |
| DERIVA_LONGITUD_RESPUESTA_PALABRAS | warning | deriva | 0.1963 | PSI | Deriva PSI en longitud_respuesta_palabras: 0.1963 (revisar). |
| DERIVA_NORMA | warning | deriva | 0.8807 | TVD | Deriva TVD en norma: 0.8807 (accion). |
| DERIVA_TASA_RECHAZO | warning | deriva | -5.9906 | diferencia_pp | Deriva diferencia_pp en tasa_rechazo: -5.9906 (revisar). |
| DERIVA_TOP_SCORE | warning | deriva | 0.1374 | PSI | Deriva PSI en top_score: 0.1374 (revisar). |
| DESEMPENO_CITA_CORRECTA_GLOBAL | warning | calidad | -6.6355 | revisar | cita_correcta_global cambia -6.64 pp frente a la referencia (revisar). |
| NORMA_N06 | warning | calidad | 0.0833 | 0.5000 | N06 tiene cita correcta global 0.083 con n=12. |

## 7. Subgrupos por norma (foto actual)

| Norma | n con respuesta | Cita correcta global | Rechazo indebido | Rechazo correcto |
|---|---|---|---|---|
| N07 | 82 | 81.7 % | 0.0 % | - |
| N02 | 44 | 70.5 % | 0.0 % | - |
| N03 | 44 | 86.4 % | 4.5 % | - |
| N01 | 14 | 71.4 % | 7.1 % | - |
| N06 | 12 | 8.3 % | 0.0 % | - |
| N05 | 10 | 60.0 % | 40.0 % | - |
| N04 | 8 | 50.0 % | 0.0 % | - |

## 8. Acciones recomendadas

- Revisar la mezcla de consultas recibidas.
- Revisar la generacion y el largo de las respuestas.
- Revisar la composicion de normas consultadas.
- Revisar el umbral y la mezcla de consultas.
- Comparar puntajes y recalibrar tau en validacion.
- Revisar el prompt de cita y los errores por norma.
- Revisar la norma con peor cita y sus fragmentos.

## 9. Limitaciones

- La referencia es validacion y la foto actual es prueba: la deriva es una senal de cambio poblacional, no una serie temporal de produccion.
- No hay registro de consultas reales porque la demo no guarda preguntas (Ley 29733). El plan define como habilitar solo contadores agregados.
- La calidad de referencia (ROUGE-L, BERTScore, fidelidad) no se calculo en validacion; la comparacion de calidad usa el umbral operativo y la foto de prueba.
- La revision manual de alucinaciones con muestra sigue pendiente; el monitoreo automatico no sustituye esa revision.
- La comprobacion remota del corpus esta desactivada por defecto; se activa con --remote antes de una actualizacion.

## 10. Archivos generados

- `monitoring_report.json`: reporte completo y trazable.
- `metrics_current.csv`: metricas actuales, referencia, umbral y estado.
- `drift_reference_vs_current.csv`: PSI/TVD y diferencia de rechazo.
- `performance_drift.csv`: cambios de desempeno en puntos porcentuales.
- `corpus_freshness.csv`: hash por norma.
- `subgroup_norms.csv`: cita y rechazo por norma.
- `alerts.csv`: alertas priorizadas.
- `figures/`: distribuciones y tasas para revision visual.
