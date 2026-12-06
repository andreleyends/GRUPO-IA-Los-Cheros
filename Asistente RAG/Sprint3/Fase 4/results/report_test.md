# Fase 4 · Resultados en test (generado por scripts/hypotheses.py)

Porcentajes y medias con IC 95 % bootstrap. Cita correcta global: sobre todas las preguntas con respuesta (rechazar cuenta como error).

| Sistema | rechazo_correcto | rechazo_indebido | cita_correcta_respondidas | cita_correcta_global | fidelidad | respaldada | bertscore | rougeL | Latencia p50 | VRAM pico |
|---|---|---|---|---|---|---|---|---|---|---|
| A_qwen | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 30.8 [24.8–36.9] | 30.8 [24.8–36.9] | 14.0 [9.9–18.4] | 9.8 [6.1–14.0] | 0.676 [0.671–0.680] | 0.163 [0.157–0.169] | 3.81 s | 2.2 GB |
| B_bm25_extractivo | 86.2 [72.4–96.6] | 1.4 [0.0–3.3] | 88.2 [83.4–92.4] | 86.9 [82.2–91.1] | 31.0 [24.9–37.2] | 29.9 [23.8–36.0] | 0.885 [0.869–0.901] | 0.716 [0.675–0.755] | 0.00 s | — |
| rag_qwen | 100.0 [100.0–100.0] | 3.3 [1.4–5.6] | 75.8 [70.0–81.6] | 73.4 [67.3–79.4] | 44.6 [39.4–50.0] | 25.2 [19.6–31.3] | 0.791 [0.778–0.805] | 0.493 [0.458–0.528] | 8.28 s | 2.3 GB |
| rag_qwen_sin_rechazo | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 78.0 [72.4–83.6] | 78.0 [72.4–83.6] | 40.5 [35.8–45.2] | 16.4 [11.7–21.5] | 0.771 [0.760–0.782] | 0.437 [0.407–0.467] | 12.12 s | 2.4 GB |

## Recuperación

| recuperador | subconjunto | n | recall@1 | recall@3 | recall@5 | recall@10 | MRR | indexacion_s | latencia_p50_ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | todas | 214 | 0.883 | 0.953 | 0.958 | 0.972 | 0.918 | 0.170 | 2.100 |
| bm25 | literal | 107 | 0.897 | 0.944 | 0.953 | 0.972 | 0.924 | 0.170 | 2.100 |
| bm25 | parafraseada | 107 | 0.869 | 0.963 | 0.963 | 0.972 | 0.913 | 0.170 | 2.100 |
| dense | todas | 214 | 0.715 | 0.799 | 0.836 | 0.883 | 0.769 | 54.610 | 12.100 |
| dense | literal | 107 | 0.720 | 0.804 | 0.832 | 0.878 | 0.772 | 54.610 | 12.100 |
| dense | parafraseada | 107 | 0.710 | 0.794 | 0.841 | 0.888 | 0.765 | 54.610 | 12.100 |
| hybrid | todas | 214 | 0.804 | 0.869 | 0.902 | 0.944 | 0.847 | 0.000 | 20.800 |
| hybrid | literal | 107 | 0.813 | 0.869 | 0.897 | 0.953 | 0.853 | 0.000 | 20.800 |
| hybrid | parafraseada | 107 | 0.794 | 0.869 | 0.906 | 0.935 | 0.841 | 0.000 | 20.800 |

## H1: **SE ACEPTA**

rag_qwen (a) frente a A_qwen (b), preguntas con respuesta

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| cita_correcta | 73.4 % | 30.8 % | 42.5 % [34.1 %, 50.5 %] | McNemar exacto · discordantes 102/11 | 1.252e-19 |
| bertscore | 0.791 | 0.676 | 0.116 [0.104, 0.128] | Wilcoxon pareado | 6.91e-33 |
| fidelidad | 0.446 | 0.140 | 0.306 [0.246, 0.367] | Wilcoxon pareado | 4.272e-15 |
| respaldada | 25.2 % | 9.8 % | 15.4 % [8.9 %, 22.4 %] | McNemar exacto · discordantes 46/13 | 1.917e-05 |
| rougeL | 0.493 | 0.163 | 0.330 [0.295, 0.365] | Wilcoxon pareado | 4.635e-33 |

## H2: **NO SE ACEPTA**

dense (a) frente a bm25 (b), por subconjunto

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| parafraseada · recall@3 | 79.4 % | 96.3 % | -16.8 % [-24.3 %, -10.3 %] | McNemar exacto · discordantes 0/18 | 7.629e-06 |
| parafraseada · recall@5 | 84.1 % | 96.3 % | -12.1 % [-18.7 %, -5.6 %] | McNemar exacto · discordantes 1/14 | 0.0009766 |
| parafraseada · MRR | 0.765 | 0.913 | -0.148 [-0.217, -0.081] | Wilcoxon pareado | 9.237e-05 |
| literal · recall@3 | 80.4 % | 94.4 % | -14.0 % [-21.5 %, -6.5 %] | McNemar exacto · discordantes 2/17 | 0.0007286 |
| literal · recall@5 | 83.2 % | 95.3 % | -12.1 % [-19.6 %, -5.6 %] | McNemar exacto · discordantes 2/15 | 0.00235 |
| literal · MRR | 0.773 | 0.924 | -0.152 [-0.222, -0.083] | Wilcoxon pareado | 0.0001271 |

> Limitación: las preguntas son de plantilla y todas incluyen el número y el título del artículo (las 'parafraseadas' también), lo que favorece a BM25. El resultado no generaliza a consultas reales; ver Fase 3, sección 5.

## H3: **SE ACEPTA**

rag_qwen (a, con umbral) frente a rag_qwen_sin_rechazo (b)

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| alucinación (sin respuesta) | 0.0 % | 100.0 % | -100.0 % [-100.0 %, -100.0 %] | McNemar exacto · discordantes 0/29 | 3.725e-09 |
| rechazo indebido (con respuesta) | 3.3 % | 0.0 % | 3.3 % [1.4 %, 5.6 %] | McNemar exacto · discordantes 7/0 | 0.01562 |
