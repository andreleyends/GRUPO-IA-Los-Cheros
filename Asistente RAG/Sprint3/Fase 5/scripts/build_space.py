"""Fase 5 · Empaqueta la demo de la Fase 3 como un Hugging Face Space (Gradio) autocontenido.

Copia sin modificar el código de Sprint2/Fase 3 (src/) y la interfaz de la Fase 5 (app/app.py), el corpus de fragmentos, el umbral τ de
validación y, si existe, el índice denso ya calculado. Solo cambia las rutas de la config para que apunten
dentro del Space. En un Space gratuito (CPU) Qwen corre en float32 sin cuantizar: funciona, pero tarda
≈ 30–90 s por respuesta. Para la feria se usa la demo en Colab con GPU (ver docs/Fase5_Despliegue.md).

Uso:  python scripts/build_space.py [--out space] [--push usuario/nombre]
--push crea el Space (si no existe) y sube la carpeta; antes: `hf auth login` con un token de escritura.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

FASE5 = Path(__file__).resolve().parents[1]
ROOT = FASE5.parents[1]
FASE3 = ROOT / "Sprint2" / "Fase 3"
CHUNKS = ROOT / "Sprint1" / "Fase 2" / "data" / "processed" / "chunks.jsonl"

ENTRY = '''"""Punto de entrada del Space: la interfaz de la Fase 5 con el recuperador denso congelado."""
from demo.app import launch

launch("dense")
'''

# torch solo CPU: el Space gratuito no tiene GPU y la rueda CPU pesa ~10 veces menos que la de CUDA.
REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
transformers>=4.44
accelerate>=0.30
sentence-transformers>=3.0
faiss-cpu>=1.7.4
numpy
pandas
pyyaml
"""  # gradio lo instala el Space según sdk_version

README = """---
title: Sistema inteligente RAG de normativa peruana
emoji: ⚖️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Asistente RAG sobre normativa peruana

Responde preguntas sobre 7 normas peruanas (Ley 30220, Ley 29733, Ley 28740, TUO Ley 27444, D.S. 016-2024-JUS,
Res. SUNEDU y SINEACE) citando el artículo, y rechaza lo que el corpus no cubre.
Recuperador intfloat/multilingual-e5-base + FAISS (k = 3), umbral de rechazo τ calibrado en validación,
generador Qwen/Qwen2.5-1.5B-Instruct. En CPU (Space gratuito) la respuesta se escribe en vivo y tarda ≈ 30–90 s;
las preguntas fuera del corpus se rechazan al instante.

**No reemplaza la asesoría de un abogado. Las consultas no se guardan (Ley N.° 29733).**
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(FASE5 / "space"))
    ap.add_argument("--push", metavar="USUARIO/NOMBRE", help="publica el Space en Hugging Face")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copytree(FASE3 / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (out / "demo").mkdir()
    shutil.copy2(FASE5 / "app" / "app.py", out / "demo" / "app.py")  # interfaz rediseñada
    (out / "data").mkdir()
    shutil.copy2(CHUNKS, out / "data" / "chunks.jsonl")
    (out / "results").mkdir()
    shutil.copy2(FASE3 / "results" / "thresholds_val.json", out / "results" / "thresholds_val.json")
    if any((FASE3 / "indexes").glob("*/*")):  # índice denso ya calculado: el Space arranca sin recodificar el corpus
        shutil.copytree(FASE3 / "indexes", out / "indexes")

    cfg = yaml.safe_load((FASE3 / "config" / "fase3.yaml").read_text(encoding="utf-8"))
    cfg["paths"].update(fase2_dir=".", chunks="data/chunks.jsonl")
    (out / "config").mkdir()
    (out / "config" / "fase3.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                               encoding="utf-8")
    (out / "app.py").write_text(ENTRY, encoding="utf-8")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")

    # Comprobación: la config del Space resuelve el corpus y el umbral.
    sys.path.insert(0, str(out))
    from src.config import load_config
    from src.data import load_chunks

    c = load_config(out / "config" / "fase3.yaml")
    n = len(load_chunks(c))
    assert n > 0 and (c["_resolved"]["results_dir"] / "thresholds_val.json").exists()
    print(f"Space listo en {out} · {n} fragmentos · índice denso incluido: {any((out / 'indexes').glob('*/*'))}")

    if a.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.push, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(repo_id=a.push, repo_type="space", folder_path=str(out),
                          ignore_patterns=["**/__pycache__/**"],
                          commit_message="Asistente RAG: demo de la Fase 5")
        print(f"Publicado: https://huggingface.co/spaces/{a.push}")


if __name__ == "__main__":
    main()
