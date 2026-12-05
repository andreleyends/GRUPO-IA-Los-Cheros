# Análisis de errores de rag_qwen en val

149 preguntas (120 con respuesta, 29 sin respuesta).

## Categorías

| Categoría | n | % |
|---|---|---|
| correcta | 87 | 58.4 % |
| cita copiada de la pregunta | 9 | 6.0 % |
| cita incorrecta | 2 | 1.3 % |
| sin cita | 8 | 5.4 % |
| falla de recuperación | 12 | 8.1 % |
| rechazo indebido (umbral) | 2 | 1.3 % |
| rechazo correcto | 29 | 19.5 % |

## Matriz de confusión del rechazo

| | rechazó | respondió |
|---|---|---|
| con respuesta | 2 | 118 |
| sin respuesta | 29 | 0 |

## Sesgo por norma (preguntas con respuesta)

| Norma | n | Cita correcta | Rechazo indebido |
|---|---|---|---|
| Ley 29733 | 7 | 42.9 % | 0.0 % |
| Res. 000030-2021-SINEACE/CDAH | 2 | 50.0 % | 0.0 % |
| Ley 28740 | 5 | 60.0 % | 40.0 % |
| Ley 30220 | 22 | 81.8 % | 0.0 % |
| D.S. 016-2024-JUS | 29 | 82.8 % | 0.0 % |
| TUO Ley 27444 | 50 | 84.0 % | 0.0 % |
| Res. 006-2017-SUNEDU/CD | 5 | 100.0 % | 0.0 % |

## Por tipo de pregunta

| Estilo | n | Cita correcta | Rechazo indebido |
|---|---|---|---|
| literal | 60 | 76.7 % | 1.7 % |
| parafraseada | 60 | 83.3 % | 1.7 % |

## Ejemplos por categoría de error

- **cita copiada de la pregunta** · QA00383 · D.S. 016-2024-JUS · puntaje 0.871
  - Pregunta: ¿Qué establecen las Disposiciones Complementarias Transitorias de la D.S. 016-2024-JUS?
  - Respuesta: Las Disposiciones Complementarias Transitorias establecen que la Autoridad Nacional de Protección de Datos Personales emite disposiciones o lineamientos relacionadas con la obligación de notificar incidentes de seguridad de datos personales, para la imputación e imposición de sanciones como consecue
- **cita copiada de la pregunta** · QA00121 · D.S. 016-2024-JUS · puntaje 0.885
  - Pregunta: ¿Qué establece el Artículo 6 de la D.S. 016-2024-JUS sobre consentimiento informado?
  - Respuesta: El Artículo 6 de la D.S. 016-2024-JUS establece que el consentimiento informado debe ser solicitado al titular de los datos personales con anterioridad a la recopilación de tales datos o, en su caso, antes del tratamiento distinto a aquel por el cual ya se recopilaron dichos datos. Este consentimien
- **cita incorrecta** · QA00081 · Ley 29733 · puntaje 0.870
  - Pregunta: ¿Qué establecen las Disposiciones Complementarias Finales de la Ley 29733?
  - Respuesta: Las Disposiciones Complementarias Finales de la Ley 29733, conocida como la Ley de Protección de Datos Personales, establecen el ámbito de aplicación de la ley, especificando que su efectividad se extiende a los datos personales contenidos en bancos de datos de administración pública y privada, pero
- **cita incorrecta** · QA00082 · Ley 29733 · puntaje 0.869
  - Pregunta: ¿Qué disponen las Disposiciones Complementarias Finales de la Ley 29733?
  - Respuesta: Las Disposiciones Complementarias Finales de la Ley 29733 establecen que los titulares y los encargados de tratamiento de datos personales de administración pública tienen derecho a la supresión de sus datos, pero solo podrán hacerlo cuando existan razones justificadas para su negativa, como protege
- **sin cita** · QA00421 · Ley 30220 · puntaje 0.885
  - Pregunta: ¿Qué establece el Artículo 18 de la Ley 30220 sobre causales de vacancia?
  - Respuesta: El Artículo 18 de la Ley 30220 establece las causales de vacancia del cargo de miembro del Consejo Directivo, como mencionado en los fragmentos [2] y [3].
- **sin cita** · QA00593 · Ley 30220 · puntaje 0.911
  - Pregunta: ¿Qué establece el Artículo 99 de la Ley 30220 sobre deberes de los estudiantes?
  - Respuesta: El Artículo 99 de la Ley 30220 establece los deberes de los estudiantes, incluyendo: - Respetar la Constitución Política del Perú y el estado de derecho, - Aprobar las materias correspondientes al periodo lectivo que cursan, - Cumplir con esta Ley y con las normas internas de la universidad, - Respe
- **falla de recuperación** · QA00229 · D.S. 016-2024-JUS · puntaje 0.852
  - Pregunta: ¿Qué establece el Artículo 60 de la D.S. 016-2024-JUS sobre contenido?
  - Respuesta: El Artículo 60 de la D.S. 016-2024-JUS establece que el contenido de la información debe ser amplio y comprender lo indicado en el artículo 75 del mismo reglamento, aunque el requerimiento solo pueda implicar un aspecto de dicha información. [D.S. 016-2024-JUS, Artículo 78]
- **falla de recuperación** · QA01403 · TUO Ley 27444 · puntaje 0.885
  - Pregunta: ¿Qué infracciones o sanciones regula el Artículo 257 de la TUO Ley 27444?
  - Respuesta: El Artículo 257 de la TUO Ley 27444 regula la facultad de las entidades para establecer infracciones administrativas y las consecuentes sanciones a los administrados. Esta norma se aplica con carácter supletorio a todos los procedimientos establecidos en leyes especiales, incluyendo los tributarios,
- **rechazo indebido (umbral)** · QA00773 · Ley 28740 · puntaje 0.843
  - Pregunta: ¿Qué términos se definen en el Artículo 21 de la Ley 28740?
  - Respuesta: No encuentro esta información en las normas indexadas.
- **rechazo indebido (umbral)** · QA00776 · Ley 28740 · puntaje 0.842
  - Pregunta: ¿Qué dispone el Artículo 22 de la Ley 28740 sobre organización?
  - Respuesta: No encuentro esta información en las normas indexadas.
