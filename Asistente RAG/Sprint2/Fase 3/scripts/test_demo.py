"""Pruebas de humo de la demo en marcha (python app/app.py) a través de su API de Gradio.

Cada pregunta trae el artículo que la responde (revisado a mano en el corpus) o None si está fuera del corpus.
Mide: si el artículo esperado está entre los 3 fragmentos recuperados, si la respuesta lo cita, si rechaza
cuando debe, y la latencia de punta a punta.

Uso: python scripts/test_demo.py [--url http://localhost:7860]
Salida: results/demo_pruebas.jsonl y una tabla en consola.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.prompts import citation_is_correct, is_refusal, parse_citations  # noqa: E402

# (id, tipo, pregunta, usar_recuperación, norma esperada, artículo esperado)
PRUEBAS = [
    ("P01", "natural", "¿En cuántos días debe practicarse una notificación?", True, "TUO Ley 27444", "Artículo 24"),
    ("P02", "natural", "¿Cuál es el plazo máximo de un procedimiento de evaluación previa?", True,
     "TUO Ley 27444", "Artículo 39"),
    ("P03", "natural", "¿Cuáles son los derechos de los estudiantes universitarios?", True, "Ley 30220", "Artículo 100"),
    ("P04", "natural", "¿Qué deberes tiene un docente universitario?", True, "Ley 30220", "Artículo 87"),
    ("P05", "natural", "¿Cuál es la finalidad del SINEACE?", True, "Ley 28740", "Artículo 5"),
    ("P06", "natural", "¿La acreditación de la calidad educativa es obligatoria?", True, "Ley 28740", "Artículo 12"),
    ("P07", "natural", "¿Qué órgano de la Sunedu ejerce la función de supervisión?", True,
     "Res. 006-2017-SUNEDU-CD", "Artículo 7"),
    ("P08", "natural", "¿Cuándo no se necesita el consentimiento del titular para tratar sus datos personales?", True,
     "Ley 29733", "Artículo 14"),
    ("P09", "natural", "¿Quién debe demostrar que hubo consentimiento para tratar datos personales?", True,
     "D.S. 016-2024-JUS", "Artículo 9"),
    ("P10", "plantilla", "¿Qué establece el Artículo 9 de la D.S. 016-2024-JUS sobre consentimiento y carga de la "
     "prueba?", True, "D.S. 016-2024-JUS", "Artículo 9"),
    ("P11", "fuera", "¿Cuántos días de vacaciones le corresponden a un trabajador?", True, None, None),
    ("P12", "fuera", "¿Cuál es la pena por robo agravado en el Código Penal?", True, None, None),
    ("P13", "fuera", "¿Qué requisitos hay para sacar el pasaporte?", True, None, None),
    ("P14", "sin_recuperacion", "¿Cuál es el plazo máximo de un procedimiento de evaluación previa?", False,
     "TUO Ley 27444", "Artículo 39"),
]


def same_article(norma: str, articulo: str, exp_norma: str, exp_art: str) -> bool:
    return citation_is_correct([(norma, articulo)], exp_norma, exp_art)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:7860")
    a = ap.parse_args()
    from gradio_client import Client

    client = Client(a.url, verbose=False)
    out = Path(__file__).resolve().parents[1] / "results" / "demo_pruebas.jsonl"
    rows = []
    for pid, tipo, q, usar, exp_n, exp_a in PRUEBAS:
        t0 = time.perf_counter()
        texto, tabla = client.predict(q, usar, api_name="/responder")
        seg = time.perf_counter() - t0
        hits = (tabla or {}).get("data", []) if isinstance(tabla, dict) else (tabla or [])
        recuperado = [f"{h[1]}, {h[2]}" for h in hits]
        cits = parse_citations(texto)
        rechazo = is_refusal(texto)
        row = {"id": pid, "tipo": tipo, "pregunta": q, "usar_recuperacion": usar,
               "esperado": f"{exp_n}, {exp_a}" if exp_n else "rechazo",
               "respuesta": texto, "recuperado": recuperado, "citas": cits, "rechazo": rechazo,
               "segundos": round(seg, 2)}
        if exp_n:
            row["recupera_esperado"] = any(same_article(h[1], h[2], exp_n, exp_a) for h in hits)
            row["cita_esperado"] = citation_is_correct(cits, exp_n, exp_a)
            row["ok"] = row["cita_esperado"] and not rechazo
        else:
            row["ok"] = rechazo
        rows.append(row)
        print(f"{pid} [{tipo}] {seg:5.1f} s · ok={row['ok']} · recupera={row.get('recupera_esperado', '-')} · "
              f"cita={row.get('cita_esperado', '-')} · rechazo={rechazo}")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} pruebas correctas · detalle en {out.name}")


if __name__ == "__main__":
    main()
