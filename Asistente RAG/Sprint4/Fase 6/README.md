# Sprint 4 - Fase 6: Monitoreo y mantenimiento (CRISP-ML(Q))

**Fechas:** 12/12 - 16/12/2026  
**Objetivo:** operar el asistente RAG con un plan de monitoreo, alertas y mantenimiento reproducible.  
**Criterios de la rubrica:** 1, 2, 3, 5 y 10.

Esta carpeta contiene **solo la Fase 6**. El cierre del proyecto (informe final, poster en ingles, ensayo y entrega)
no forma parte de estos archivos.

## Que se monitorea

| Bloque | Senal | Fuente |
|---|---|---|
| Calidad | cita correcta, ROUGE-L, BERTScore, fidelidad NLI | respuestas y jueces de la Fase 4 |
| Seguridad | rechazo correcto, rechazo indebido, alucinacion | umbral `tau` y preguntas sin respuesta |
| Recuperacion | recall@1/3/5/10, MRR | indice denso de la Fase 3 |
| Costo | latencia p50/p95, VRAM, tokens | metadatos de la corrida |
| Datos | antiguedad del corte, hashes del corpus, version remota | manifiesto de la Fase 2 |
| Deriva | PSI/TVD de puntajes, largos, estilo, norma y rechazo | validacion vs foto actual |

## Estructura

```
Fase 6/
  config/monitoring.yaml          umbrales, rutas y reglas de deriva
  src/monitoring/
    metrics.py                    metricas de calidad, rechazo y recuperacion
    drift.py                      PSI, TVD y deriva de desempeno
    freshness.py                  hashes y antiguedad del corpus
    alerts.py                     alertas priorizadas
    report.py                     reporte JSON/CSV/Markdown y figuras
  scripts/run_monitoring.py       corre la foto de monitoreo
  scripts/check_corpus_updates.py comprueba el corpus local/remoto
  scripts/aggregate_usage.py      agrega contadores de uso sin texto de consultas
  data/usage/plantilla_diaria.csv plantilla de contadores agregados
  tests/                          22 pruebas sin GPU
  results/                        reporte y figuras de la corrida baseline
  docs/Fase6_Monitoreo_y_Mantenimiento.md
```

## Como ejecutar

No requiere GPU. Usa el entorno de la Fase 2 o instala `requirements.txt`.

```powershell
python scripts\run_monitoring.py
python scripts\check_corpus_updates.py --local
python scripts\aggregate_usage.py
python -m pytest -q tests
```

`aggregate_usage.py` queda en `sin_datos` hasta que exista `data/usage/daily.csv` con contadores
agregados. La demo no guarda preguntas ni respuestas.

Para comprobar tambien la fuente remota (necesita red):

```powershell
python scripts\check_corpus_updates.py
```

Salidas principales en `results/`:

| Archivo | Contenido |
|---|---|
| `monitoring_report.md` | reporte legible con estado, metricas, deriva, alertas y acciones |
| `monitoring_report.json` | reporte completo y trazable |
| `metrics_current.csv` | metrica, referencia, actual, cambio, umbral y estado |
| `drift_reference_vs_current.csv` | PSI/TVD y diferencia de rechazo |
| `performance_drift.csv` | cambios de desempeno en puntos porcentuales |
| `corpus_freshness.csv` | hash por norma |
| `subgroup_norms.csv` | cita, rechazo indebido y rechazo correcto por norma |
| `alerts.csv` | alertas ordenadas por severidad |
| `usage_summary.md/json` | uso agregado (o `sin_datos` si no hay contadores) |
| `figures/` | puntajes, rechazo y recuperacion |

## Estado de la corrida baseline (06/12/2026)

- **Estado global:** `advertencia` (0 criticas, 7 advertencias).
- **Umbrales operativos:** los 9 se cumplen; ninguno queda fuera de rango.
- **Frescura:** 5 dias desde el corte, 7 normas, 713 articulos y 824 chunks; hashes locales correctos
  (normalizando CRLF a LF).
- **Deriva:** cambios moderados en puntajes y largos; la composicion por norma cambia porque la referencia
  de generacion de validacion tiene 149 respuestas y la foto de prueba 243. Es una senal para revisar, no una
  falla automatica del modelo.
- **Punto de atencion real:** N06 (Res. 000030-2021-SINEACE/CDAH) tiene cita correcta global de 8.3 % con
  n=12; se recomienda revisar sus fragmentos y el prompt de cita.

El detalle esta en `results/monitoring_report.md`. El plan completo, el runbook de mantenimiento y las
limitaciones estan en `docs/Fase6_Monitoreo_y_Mantenimiento.md`.
