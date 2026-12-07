# Fase 6 - Monitoreo y mantenimiento (CRISP-ML(Q))

**Sprint 4:** 12/12 - 16/12/2026  
**Objetivo:** mantener el asistente RAG confiable, trazable y actualizado despues de la evaluacion y el despliegue.  
**Criterios de la rubrica:** 1 (problema y objetivos), 2 (datos), 3 (etica y privacidad), 5 (demostracion funcional) y 10 (comunicacion).

> **Alcance.** Esta fase define el monitoreo y el mantenimiento del sistema ya desplegado. No reentrena el modelo,
> no recalibra el umbral y no abre el conjunto de prueba. Tampoco incluye el cierre del proyecto (informe final,
> poster en ingles, ensayo y entrega), que corresponde a la etapa de cierre del Sprint 4.

## 1. Por que monitorear

El sistema final es `rag_qwen`: recuperador denso `intfloat/multilingual-e5-base` + FAISS, `k = 3`,
umbral de rechazo `tau = 0.849037766456604` y generador `Qwen/Qwen2.5-1.5B-Instruct` en 4 bits. La evaluacion de
la Fase 4 mostro que el sistema evita alucinaciones (100 % de rechazo correcto en preguntas sin respuesta), pero
todavia tiene limites: cita correcta global de 73.4 %, fidelidad NLI de 44.6 % y fallas concentradas en algunas
normas. Ademas, la normativa cambia y el corpus tiene fecha de corte.

Monitorear responde tres preguntas:

1. **Se degradó la calidad?** Cita, fidelidad, rechazo y recuperacion frente a la referencia congelada.
2. **Cambio el uso o el corpus?** Deriva de consultas, puntajes, normas y frescura de las fuentes.
3. **Que hacemos si algo falla?** Alertas con severidad, acciones y un runbook de mantenimiento.

## 2. Arquitectura del monitoreo

```
Fase 3 (validacion)  --->  referencia congelada  ---\
                                                       +--> metricas + deriva + frescura --> alertas --> reporte
Fase 4 (prueba)      --->  foto actual            ---/                          |
                                                                                +--> runbook de mantenimiento
Fase 2 (manifiesto)  --->  hashes y fecha de corte -----------------------------/
```

- **Referencia:** respuestas de `rag_qwen` en validacion (`Sprint2/Fase 3/results/generation_val.jsonl`) y
  recuperacion densa en validacion (`retrieval_val_per_question.jsonl`).
- **Foto actual:** respuestas de `rag_qwen` en prueba (`Sprint3/Fase 4/results/generation_test.jsonl`), calidad
  (`quality_test.jsonl`) y recuperacion densa en prueba (`retrieval_test_per_question.jsonl`).
- **Umbrales:** `config/monitoring.yaml`. Son umbrales operativos, no una re-calibracion.
- **Frescura:** manifiesto de la Fase 2 (`data/processed/manifest.json`) y archivos crudos (`data/raw/`).

La comparacion validacion -> prueba es una **senal de cambio poblacional**, no una serie temporal de produccion.
En operacion, la "foto actual" se reemplaza por la ventana semanal o mensual de uso real.

## 3. Catalogo de metricas

### 3.1 Calidad y seguridad

| Metrica | Definicion | Fuente | Umbral | Frecuencia |
|---|---|---|---|---|
| Cita correcta global | Respuestas con cita correcta / preguntas con respuesta; rechazar cuenta como error | `generation_*` | >= 65 % | Semanal |
| Cita correcta por norma | Igual, agrupada por norma | `generation_*` | >= 50 % con n >= 10 | Semanal |
| ROUGE-L | Solapamiento con la referencia | `quality_*` | Informativo | Mensual |
| BERTScore-F1 | Similitud semantica con la referencia | `quality_*` | Informativo | Mensual |
| Fidelidad NLI | Oraciones de la respuesta implicadas por el articulo fuente | `quality_*` | >= 35 % | Mensual |
| Rechazo correcto | Preguntas sin respuesta rechazadas / total sin respuesta | `generation_*` | >= 90 % | Semanal |
| Rechazo indebido | Preguntas con respuesta rechazadas / total con respuesta | `generation_*` | <= 8 % | Semanal |
| Alucinacion | Preguntas sin respuesta no rechazadas / total sin respuesta | `generation_*` | <= 5 % | Semanal |

### 3.2 Recuperacion y costo

| Metrica | Definicion | Fuente | Umbral | Frecuencia |
|---|---|---|---|---|
| recall@5 | Articulo fuente entre los 5 primeros | `retrieval_*` | >= 78 % | Semanal |
| MRR | Media del reciproco del rango del acierto | `retrieval_*` | >= 0.72 | Semanal |
| Latencia p95 | Percentil 95 de recuperacion + generacion | `generation_*` | <= 25 s | Semanal |
| VRAM pico | Memoria GPU maxima | `generation_*_meta` | <= 4 GB | Por corrida |
| Tokens | Prompt y nuevos tokens por respuesta | `generation_*` | Informativo | Mensual |

### 3.3 Datos y uso

| Metrica | Definicion | Fuente | Umbral | Frecuencia |
|---|---|---|---|---|
| Dias desde el corte | Hoy - fecha de corte del corpus | `monitoring.yaml` | <= 90 dias (aviso), <= 180 (critico) | Semanal |
| Hash por norma | SHA-256 del archivo crudo normalizado a LF vs manifiesto | `manifest.json` + `data/raw` | 100 % coincidencia | Semanal |
| Version remota | SHA-256 de la fuente Legalize.pe | `raw_url` | Sin cambios | Mensual o al actualizar |
| Tasa de rechazo | Rechazos / consultas | contadores agregados | Diferencia <= 5 pp | Semanal |
| Norma mas consultada | Distribucion de normas | contadores agregados | Informativo | Mensual |

`scripts/aggregate_usage.py` implementa la agregacion de uso real. Solo acepta las columnas de
`data/usage/plantilla_diaria.csv`; si aparece una columna con texto de consulta, el script falla para
proteger la privacidad. En la entrega actual queda en `sin_datos` porque la demo no registra consultas.

## 4. Deriva

### 4.1 Metodos

- **PSI (Population Stability Index)** para variables numericas: `top_score`, longitud de la pregunta y longitud
  de la respuesta. Se calcula con los deciles de la referencia y se agrupan los valores actuales en esos bins.
- **TVD (Total Variation Distance)** para variables categoricas: estilo de pregunta y norma.
- **Diferencia de tasa de rechazo** en puntos porcentuales.

Interpretacion:

| Nivel | PSI | TVD | Accion |
|---|---|---|---|
| Estable | < 0.10 | < 0.05 | Sin accion |
| Revisar | 0.10 - 0.25 | 0.05 - 0.15 | Revisar la causa en la siguiente ventana |
| Accion | >= 0.25 | >= 0.15 | Abrir mantenimiento y decidir si recalibrar o reindexar |

Las variables categoricas de composicion (estilo y norma) generan **advertencia**, no alerta critica automatica:
un cambio de mezcla de consultas exige revision humana, no reentrenamiento inmediato.

### 4.2 Limites de la comparacion actual

- La referencia de generacion de validacion tiene 149 respuestas; la foto de prueba tiene 243. La diferencia de
  composicion por norma explica el TVD alto de `norma`.
- La calidad de referencia (ROUGE-L, BERTScore, fidelidad) no se calculo en validacion; para esas metricas se usa
  el umbral operativo y la foto de prueba.
- En produccion se debe comparar la ventana actual contra la ventana anterior del mismo tamano y misma mezcla.

## 5. Alertas

Cada alerta tiene codigo, severidad, metrica, valor observado, umbral y accion.

| Severidad | Cuando se dispara | Respuesta |
|---|---|---|
| `critical` | Metrica fuera del umbral por mas de 5 %, PSI/TVD en nivel accion, hash del corpus distinto o antiguedad >= 180 dias | Abrir incidente; no reindexar hasta resolver |
| `warning` | Metrica dentro del margen de 5 %, deriva en nivel revisar, composicion de normas/estilos, cita por norma baja o antiguedad >= 90 dias | Revisar en la siguiente ventana; documentar decision |
| `info` | Cambio informativo sin umbral | Registrar |

Reglas de escalamiento:

1. Dos advertencias consecutivas de la misma metrica pasan a critico.
2. Un critico de datos (hash o frescura) bloquea la reindexacion y la recalibracion.
3. Un critico de calidad o seguridad exige muestreo manual antes de cambiar `tau`.
4. Toda recalibracion se hace **solo con validacion**; la prueba se abre una vez al cerrar el ciclo.

## 6. Mantenimiento

### 6.1 Disparadores

- La fuente remota cambia de hash (norma nueva, modificada o derogada).
- El corpus supera 90 dias desde el corte.
- Deriva en nivel accion o alerta critica de calidad/seguridad.
- Cambio de modelo, cuantizacion, indice o prompt.
- Incidente reportado por un usuario o por la revision legal.

### 6.2 Runbook: actualizacion de una norma

```text
1. Detectar    python scripts/check_corpus_updates.py
2. Adquirir    actualizar data/raw/<norma>.md desde Legalize.pe
3. Limpiar     ejecutar el pipeline de la Fase 2 (cleaning + segmentation + chunking)
4. Manifestar  regenerar manifest.json con hashes y conteos
5. Reindexar   reconstruir el indice FAISS con e5-base
6. Validar     recalibrar tau en validacion; comparar contra la referencia
7. Evaluar     abrir prueba solo si el ciclo lo requiere; correr una vez
8. Desplegar   publicar la nueva version si las metricas se mantienen
9. Registrar   guardar config, hashes, tau, metricas y decision
10. Rollback   volver a indice + config + tau anteriores si hay regresion
```

### 6.3 Calendario

| Actividad | Frecuencia | Responsable |
|---|---|---|
| Foto de monitoreo (metricas + deriva + frescura) | Semanal | Dueno de datos / QA |
| Revision de alertas y tablero | Semanal | Equipo RAG |
| Revision manual de alucinaciones (50 respuestas) | Mensual | QA + revisor legal |
| Comprobacion remota del corpus | Mensual | Dueno de datos |
| Recalibracion de `tau` | Solo si hay cambio de corpus/modelo | Dueno del modelo |
| Auditoria de privacidad y retencion | Trimestral | Responsable de etica |

### 6.4 Revision manual de alucinaciones

Muestra mensual de 50 respuestas, estratificada por norma y por tipo (con respuesta / sin respuesta). Dos
anotadores independientes marcan:

- cita correcta (norma y articulo);
- respuesta respaldada por el articulo;
- rechazo correcto o indebido.

Se reporta kappa de Cohen. Si el acuerdo es < 0.6, se revisa la guia. Si la tasa de respuestas respaldadas baja
de 80 % o la cita correcta baja de 70 %, se abre un ciclo de mantenimiento. Esta revision **no se ejecuto** en la
entrega actual; queda como tarea operativa.

## 7. Versionado y trazabilidad

| Elemento | Version | Donde se registra |
|---|---|---|
| Corpus | Fecha de corte y hashes | `Sprint1/Fase 2/data/processed/manifest.json` |
| Configuracion del sistema | `final_sprint2.yaml` | `Sprint2/Fase 3/config/` |
| Umbral `tau` | `0.849037766456604` | `thresholds_val.json` |
| Modelo | Qwen2.5-1.5B-Instruct 4 bits | `final_sprint2.yaml` |
| Indice | FAISS + e5-base | `indexes/` (fuera de Git) |
| Foto de evaluacion | Corrida y fecha | `results/runs.jsonl` |
| Monitoreo | JSON + CSV + Markdown | `Sprint4/Fase 6/results/` |

Cada cambio de mantenimiento debe quedar en un commit con: motivo, archivos tocados, metrica antes/despues y
decision. Los artefactos grandes (indice, modelo) no se versionan; se reconstruyen con el pipeline.

## 8. Privacidad y uso responsable (Ley N.o 29733)

- La demo **no guarda** preguntas ni respuestas. No hay texto de usuario en este monitoreo.
- El monitoreo de uso real solo admite **contadores agregados** (fecha, total, rechazos, latencias y distribucion
  de normas). Nunca se guarda la consulta, el texto de la respuesta ni datos personales.
- Retencion maxima propuesta: 30 dias para contadores, 12 meses para reportes agregados.
- La demo mantiene el aviso: no reemplaza a un abogado, hay que verificar el articulo citado y el corpus tiene
  fecha de corte.
- En Hugging Face Space existen registros tecnicos del servidor; se recomienda no escribir datos personales.

## 9. Resultados de la corrida baseline

**Fecha:** 06/12/2026. **Estado global:** `advertencia` (0 criticas, 7 advertencias).  
**Referencia:** validacion, 149 respuestas de `rag_qwen`. **Actual:** prueba, 243 respuestas.

### 9.1 Metricas

| Metrica | Referencia | Actual | Cambio | Umbral | Estado |
|---|---|---|---|---|---|
| recall@5 | 83.3 % | 83.6 % | +0.3 pp | >= 78 % | ok |
| MRR | 0.732 | 0.769 | +3.6 pp | >= 0.72 | ok |
| Rechazo correcto | 100 % | 100 % | +0.0 pp | >= 90 % | ok |
| Rechazo indebido | 1.7 % | 3.3 % | +1.6 pp | <= 8 % | ok |
| Cita correcta global | 80.0 % | 73.4 % | -6.6 pp | >= 65 % | ok |
| Fidelidad NLI | - | 44.6 % | - | >= 35 % | ok |
| Latencia p95 | 22.8 s | 18.4 s | -4.4 s | <= 25 s | ok |
| VRAM pico | - | 2.4 GB | - | <= 4 GB | ok |
| Alucinacion | 0 % | 0 % | +0.0 pp | <= 5 % | ok |

### 9.2 Deriva y frescura

| Senal | Valor | Nivel |
|---|---|---|
| PSI `top_score` | 0.137 | revisar |
| PSI longitud de pregunta | 0.168 | revisar |
| PSI longitud de respuesta | 0.196 | revisar |
| TVD estilo | 0.024 | estable |
| TVD norma | 0.881 | accion (revisar composicion) |
| Diferencia de rechazo | -6.0 pp | revisar |
| Dias desde el corte | 5 | ok |
| Hashes locales | 7/7 coinciden | ok |

### 9.3 Alertas y lectura

- **N06:** cita correcta global de 8.3 % con n=12. Es el punto de atencion mas claro; revisar los fragmentos de
  la Res. 000030-2021-SINEACE/CDAH y el formato de cita.
- **Cita global:** baja 6.6 pp frente a validacion, pero sigue por encima del umbral de 65 %.
- **Deriva:** los PSI moderados y el TVD de norma se explican en gran parte por el cambio de tamano y composicion
  entre validacion (149) y prueba (243). Se revisan, no se reentrena automaticamente.
- **Frescura:** el corpus esta a 5 dias del corte y los hashes coinciden. La comprobacion remota queda pendiente
  hasta el proximo ciclo (`--remote`).
- **Uso real:** `aggregate_usage.py` queda en `sin_datos` porque la demo no registra consultas; el esquema de
  contadores agregados queda listo para cuando se habilite.

## 10. Como reproducir

```powershell
# Desde Sprint4/Fase 6
python scripts\run_monitoring.py
python scripts\check_corpus_updates.py --local
python scripts\aggregate_usage.py
python -m pytest -q tests
```

Con el entorno de la Fase 2:

```powershell
& "..\..\Sprint1\Fase 2\.venv\Scripts\python.exe" -m pytest -q tests
& "..\..\Sprint1\Fase 2\.venv\Scripts\python.exe" scripts\run_monitoring.py
& "..\..\Sprint1\Fase 2\.venv\Scripts\python.exe" scripts\check_corpus_updates.py --local
& "..\..\Sprint1\Fase 2\.venv\Scripts\python.exe" scripts\aggregate_usage.py
```

La corrida no necesita GPU: solo lee resultados existentes y calcula agregados.

## 11. Limitaciones

1. La comparacion validacion -> prueba no es una serie temporal de produccion.
2. No hay consultas reales registradas; habilitar contadores agregados requiere una decision de privacidad.
3. La calidad de referencia no incluye ROUGE-L/BERTScore/fidelidad en validacion.
4. La revision manual de alucinaciones y el kappa quedan pendientes.
5. La comprobacion remota esta desactivada por defecto para que la corrida sea reproducible sin red.
6. La latencia p95 de la referencia incluye la corrida en T4 y puede variar con el hardware.

## 12. Mapeo a la rubrica

| Criterio | Evidencia en esta fase |
|---|---|
| 1. Problema y objetivos | Objetivos de monitoreo, KPIs y umbrales en `config/monitoring.yaml` y seccion 1 |
| 2. Datos | Hashes, frescura, manifiesto y runbook de actualizacion |
| 3. Etica y privacidad | Seccion 8: sin texto de usuario, retencion y aviso legal |
| 5. Demostracion funcional | El monitoreo se ejecuta sobre el sistema desplegado y produce reporte reproducible |
| 10. Comunicacion | `monitoring_report.md`, tablas, figuras y acciones priorizadas |
