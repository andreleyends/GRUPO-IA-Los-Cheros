# Análisis de errores de rag_qwen en test

243 preguntas (214 con respuesta, 29 sin respuesta).

## Categorías

| Categoría | n | % |
|---|---|---|
| correcta | 141 | 58.0 % |
| cita copiada de la pregunta | 16 | 6.6 % |
| cita incorrecta | 5 | 2.1 % |
| sin cita | 22 | 9.1 % |
| falla de recuperación | 23 | 9.5 % |
| rechazo indebido (umbral) | 7 | 2.9 % |
| rechazo correcto | 29 | 11.9 % |

## Matriz de confusión del rechazo

| | rechazó | respondió |
|---|---|---|
| con respuesta | 7 | 207 |
| sin respuesta | 29 | 0 |

## Sesgo por norma (preguntas con respuesta)

| Norma | n | Cita correcta | Rechazo indebido |
|---|---|---|---|
| Res. 000030-2021-SINEACE/CDAH | 12 | 8.3 % | 0.0 % |
| Res. 006-2017-SUNEDU/CD | 8 | 50.0 % | 0.0 % |
| Ley 28740 | 10 | 60.0 % | 40.0 % |
| D.S. 016-2024-JUS | 44 | 70.5 % | 0.0 % |
| Ley 29733 | 14 | 71.4 % | 7.1 % |
| TUO Ley 27444 | 82 | 81.7 % | 0.0 % |
| Ley 30220 | 44 | 86.4 % | 4.5 % |

## Por tipo de pregunta

| Estilo | n | Cita correcta | Rechazo indebido |
|---|---|---|---|
| literal | 107 | 72.9 % | 2.8 % |
| parafraseada | 107 | 73.8 % | 3.7 % |

## Ejemplos por categoría de error

- **cita copiada de la pregunta** · QA00077 · Ley 29733 · puntaje 0.860
  - Pregunta: ¿Qué infracciones o sanciones regula el Artículo 39 de la Ley 29733?
  - Respuesta: El Artículo 39 de la Ley 29733 regula las sanciones para infringencias cometidas por los titulares y los encargados de tratamiento de datos personales. Estas sanciones pueden ser de tipo económico, disciplinario o penal, según lo determine la autoridad competente. [Ley 29733, Artículo 39]. [1] Ley 2
- **cita copiada de la pregunta** · QA00083 · D.S. 016-2024-JUS · puntaje 0.871
  - Pregunta: ¿Qué establece el Artículo 1 de la D.S. 016-2024-JUS sobre aprobación?
  - Respuesta: El Artículo 1 de la D.S. 016-2024-JUS establece la aprobación del Decreto Supremo y el Reglamento aprobado en el Artículo 1. [D.S. 016-2024-JUS, Artículo 1]
- **cita incorrecta** · QA00141 · D.S. 016-2024-JUS · puntaje 0.926
  - Pregunta: ¿Qué establece el Artículo 16 de la D.S. 016-2024-JUS sobre receptor de los datos personales?
  - Respuesta: El receptor de los datos personales debe realizar el tratamiento de los datos personales cumpliendo con lo que el emisor informó al titular de los datos personales y respetando el contenido del consentimiento otorgado por el titular de datos personales. Para finalidades adicionales, debe recabar el 
- **cita incorrecta** · QA00142 · D.S. 016-2024-JUS · puntaje 0.926
  - Pregunta: ¿Qué dispone el Artículo 16 de la D.S. 016-2024-JUS sobre receptor de los datos personales?
  - Respuesta: El receptor de los datos personales debe realizar el tratamiento de los datos personales cumpliendo con lo que el emisor informó al titular de los datos personales y respetando el contenido del consentimiento otorgado por el titular de datos personales. Para finalidades adicionales, debe recabar el 
- **sin cita** · QA00061 · Ley 29733 · puntaje 0.911
  - Pregunta: ¿Qué establece el Artículo 31 de la Ley 29733 sobre códigos de conducta?
  - Respuesta: El Artículo 31 de la Ley 29733, Artículo 31 (Códigos de conducta), permite a las entidades representativas de los titulares o encargados de tratamiento de datos personales elaborar códigos de conducta que establezcan normas para el tratamiento de datos personales. Estas normas deben asegurar y mejor
- **sin cita** · QA00076 · Ley 29733 · puntaje 0.852
  - Pregunta: Según la normativa peruana, ¿Qué infracciones o sanciones regula el Artículo 38 de la Ley 29733?
  - Respuesta: Según la normativa peruana, el Artículo 38 de la Ley 29733 regula la tipificación de infracciones. Estas infracciones se clasifican en leves, graves y muy graves, según lo establecido en el numeral 4) del artículo 230 de la Ley Nº 27444, Ley del Procedimiento Administrativo General, mediante Decreto
- **falla de recuperación** · QA00137 · D.S. 016-2024-JUS · puntaje 0.860
  - Pregunta: ¿Qué establece el Artículo 14 de la D.S. 016-2024-JUS (CAPÍTULO III)?
  - Respuesta: El Artículo 14 de la D.S. 016-2024-JUS establece que cualquier persona que tenga conocimiento de un incidente de seguridad de datos personales debe notificarlo inmediatamente a la Autoridad Nacional de Protección de Datos Personales. Esta notificación debe realizarse de manera transparente y precisa
- **falla de recuperación** · QA00147 · D.S. 016-2024-JUS · puntaje 0.859
  - Pregunta: ¿Qué establece el Artículo 19 de la D.S. 016-2024-JUS (CAPÍTULO III)?
  - Respuesta: El Artículo 19 de la D.S. 016-2024-JUS (Capítulo III) establece las garantías para el flujo transfronterizo de datos personales. [D.S. 016-2024-JUS, Artículo 20] Este artículo permite que el emisor o exportador utilice cláusulas contractuales o otros instrumentos jurídicos para establecer las obliga
- **rechazo indebido (umbral)** · QA00078 · Ley 29733 · puntaje 0.845
  - Pregunta: Según la normativa peruana, ¿Qué infracciones o sanciones regula el Artículo 39 de la Ley 29733?
  - Respuesta: No encuentro esta información en las normas indexadas.
- **rechazo indebido (umbral)** · QA00409 · Ley 30220 · puntaje 0.844
  - Pregunta: ¿Qué establece el Artículo 13 de la Ley 30220 sobre finalidad?
  - Respuesta: No encuentro esta información en las normas indexadas.
