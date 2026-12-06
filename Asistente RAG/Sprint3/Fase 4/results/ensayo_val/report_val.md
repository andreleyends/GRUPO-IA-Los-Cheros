# Fase 4 · Resultados en val (generado por scripts/hypotheses.py)

Porcentajes y medias con IC 95 % bootstrap. Cita correcta global: sobre todas las preguntas con respuesta (rechazar cuenta como error).

| Sistema | rechazo_correcto | rechazo_indebido | cita_correcta_respondidas | cita_correcta_global | rougeL | Latencia p50 | VRAM pico |
|---|---|---|---|---|---|---|---|
| A_qwen | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 17.5 [10.8–24.2] | 17.5 [10.8–24.2] | 0.159 [0.151–0.168] | 3.65 s | — |
| B_bm25_extractivo | 93.1 [82.8–100.0] | 5.8 [1.7–10.0] | 85.0 [78.8–91.2] | 80.0 [72.5–86.7] | 0.607 [0.547–0.667] | 0.00 s | — |
| rag_qwen | 100.0 [100.0–100.0] | 1.7 [0.0–4.2] | 81.4 [74.6–88.1] | 80.0 [72.5–86.7] | 0.443 [0.401–0.485] | 8.69 s | — |
| rag_qwen_sin_rechazo | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 81.7 [74.2–88.3] | 81.7 [74.2–88.3] | 0.390 [0.356–0.424] | 14.74 s | — |

## Recuperación

| recuperador | subconjunto | n | recall@1 | recall@3 | recall@5 | recall@10 | MRR | indexacion_s | latencia_p50_ms |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | todas | 216 | 0.782 | 0.903 | 0.940 | 1.000 | 0.853 | 0.150 | 1.100 |
| bm25 | literal | 108 | 0.815 | 0.907 | 0.935 | 1.000 | 0.872 | 0.150 | 1.100 |
| bm25 | parafraseada | 108 | 0.750 | 0.898 | 0.944 | 1.000 | 0.834 | 0.150 | 1.100 |
| dense | todas | 216 | 0.648 | 0.787 | 0.833 | 0.903 | 0.732 | 17.740 | 11.600 |
| dense | literal | 108 | 0.639 | 0.778 | 0.833 | 0.907 | 0.725 | 17.740 | 11.600 |
| dense | parafraseada | 108 | 0.657 | 0.796 | 0.833 | 0.898 | 0.740 | 17.740 | 11.600 |
| hybrid | todas | 216 | 0.796 | 0.889 | 0.917 | 0.972 | 0.853 | 0.000 | 12.600 |
| hybrid | literal | 108 | 0.778 | 0.889 | 0.917 | 0.991 | 0.845 | 0.000 | 12.600 |
| hybrid | parafraseada | 108 | 0.815 | 0.889 | 0.917 | 0.954 | 0.861 | 0.000 | 12.600 |

## H1: **PENDIENTE: faltan BERTScore y/o fidelidad (corra quality_metrics.py en GPU)**

rag_qwen (a) frente a A_qwen (b), preguntas con respuesta

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| cita_correcta | 80.0 % | 17.5 % | 62.5 % [52.5 %, 72.5 %] | McNemar exacto · discordantes 80/5 | 1.806e-18 |
| rougeL | 0.443 | 0.159 | 0.284 [0.243, 0.326] | Wilcoxon pareado | 1.143e-19 |

## H2: **NO SE ACEPTA**

dense (a) frente a bm25 (b), por subconjunto

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| parafraseada · recall@3 | 79.6 % | 89.8 % | -10.2 % [-17.6 %, -2.8 %] | McNemar exacto · discordantes 4/15 | 0.01921 |
| parafraseada · recall@5 | 83.3 % | 94.4 % | -11.1 % [-18.5 %, -4.6 %] | McNemar exacto · discordantes 2/14 | 0.004181 |
| parafraseada · MRR | 0.739 | 0.834 | -0.095 [-0.161, -0.026] | Wilcoxon pareado | 0.01197 |
| literal · recall@3 | 77.8 % | 90.7 % | -13.0 % [-21.3 %, -4.6 %] | McNemar exacto · discordantes 4/18 | 0.004344 |
| literal · recall@5 | 83.3 % | 93.5 % | -10.2 % [-17.6 %, -2.8 %] | McNemar exacto · discordantes 3/14 | 0.01273 |
| literal · MRR | 0.725 | 0.872 | -0.147 [-0.219, -0.075] | Wilcoxon pareado | 0.0002574 |

> Limitación: las preguntas son de plantilla y todas incluyen el número y el título del artículo (las 'parafraseadas' también), lo que favorece a BM25. El resultado no generaliza a consultas reales; ver Fase 3, sección 5.

## H3: **SE ACEPTA**

rag_qwen (a, con umbral) frente a rag_qwen_sin_rechazo (b)

| Métrica | a | b | a − b [IC 95 %] | Prueba | p |
|---|---|---|---|---|---|
| alucinación (sin respuesta) | 0.0 % | 100.0 % | -100.0 % [-100.0 %, -100.0 %] | McNemar exacto · discordantes 0/29 | 3.725e-09 |
| rechazo indebido (con respuesta) | 1.7 % | 0.0 % | 1.7 % [0.0 %, 4.2 %] | McNemar exacto · discordantes 2/0 | 0.5 |
