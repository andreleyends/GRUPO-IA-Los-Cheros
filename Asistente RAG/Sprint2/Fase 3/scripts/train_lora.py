"""Ajuste opcional del generador con QLoRA (Hu et al., 2022; Dettmers et al., 2023).

Objetivo: obtener las curvas de pérdida de entrenamiento y validación que pide la actividad
para diagnosticar sobreajuste (la pérdida de validación sube) y subajuste (ambas quedan altas).

Ejemplos: (pregunta, fragmentos recuperados, respuesta de referencia) del split train;
la validación usa el split val. La pérdida es la entropía cruzada SOLO sobre los tokens
de la respuesta (los del prompt se enmascaran con -100).

Uso (GPU):
    python scripts/train_lora.py                     # 3 semillas de la config
    python scripts/train_lora.py --seeds 42 --epochs 1
Salidas: models/lora_<modelo>_seed<s>/, results/lora_curves_seed<s>.csv y results/lora_curves.png
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, set_seed  # noqa: E402
from src.data import load_chunks, load_split  # noqa: E402
from src.generation.prompts import build_messages  # noqa: E402
from src.retrieval import build_retriever  # noqa: E402


def build_examples(qa, retriever, k, tok, max_len, limit, seed):
    rng = random.Random(seed)
    qa = qa[:]
    rng.shuffle(qa)
    examples = []
    for q in qa[:limit]:
        hits = retriever.search(q["question"], k)
        prompt = tok.apply_chat_template(build_messages(q["question"], hits, True), tokenize=False,
                                         add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(q["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[-max_len:]
        labels = ([-100] * len(p_ids) + a_ids)[-max_len:]
        if any(l != -100 for l in labels):
            examples.append((ids, labels))
    return examples


def mean_loss(model, examples, device):
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for ids, labels in examples:
            out = model(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([labels], device=device))
            total += out.loss.item()
            n += 1
    model.train()
    return total / max(n, 1)


def train_one(cfg, seed, epochs, retriever):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from src.generation.generator import load_causal_lm

    set_seed(seed)
    lc = cfg["lora"]
    model_id = cfg["generation"]["models"][lc["model"]]
    tok = AutoTokenizer.from_pretrained(model_id)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = load_causal_lm(model_id, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    k = cfg["generation"]["context_k"]
    train = build_examples([q for q in load_split(cfg, "train")], retriever, k, tok, lc["max_seq_len"],
                           lc["max_train_examples"], seed)
    val = build_examples([q for q in load_split(cfg, "val")], retriever, k, tok, lc["max_seq_len"],
                         lc["max_val_examples"], seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lc["lr"])
    device = model.device
    curve = [{"step": 0, "epoch": 0.0, "train_loss": None, "val_loss": mean_loss(model, val, device)}]
    step, running, seen = 0, 0.0, 0
    model.train()
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(train)
        for i, (ids, labels) in enumerate(train, start=1):
            out = model(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([labels], device=device))
            (out.loss / lc["grad_accum"]).backward()
            running += out.loss.item()
            seen += 1
            if i % lc["grad_accum"] == 0:
                opt.step()
                opt.zero_grad()
                step += 1
                if step % lc["eval_every_steps"] == 0:
                    curve.append({"step": step, "epoch": epoch + i / len(train), "train_loss": running / seen,
                                  "val_loss": mean_loss(model, val, device)})
                    print(f"  seed {seed} · paso {step} · train {curve[-1]['train_loss']:.4f} · "
                          f"val {curve[-1]['val_loss']:.4f}")
                    running, seen = 0.0, 0
    curve.append({"step": step, "epoch": float(epochs), "train_loss": (running / seen) if seen else None,
                  "val_loss": mean_loss(model, val, device)})
    out_dir = cfg["_resolved"]["models_dir"] / f"lora_{lc['model']}_seed{seed}"
    model.save_pretrained(out_dir)
    res = cfg["_resolved"]["results_dir"]
    with open(res / f"lora_curves_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    del model
    torch.cuda.empty_cache()
    return curve


def load_curves(res: Path) -> dict:
    """Lee results/lora_curves_seed<s>.csv -> {semilla: [filas]}."""
    curves = {}
    for p in sorted(res.glob("lora_curves_seed*.csv")):
        seed = int(p.stem.replace("lora_curves_seed", ""))
        with open(p, encoding="utf-8") as f:
            curves[seed] = [{k: (float(v) if v not in ("", None) else None) for k, v in row.items()}
                            for row in csv.DictReader(f)]
    return curves


def plot(curves: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (seed, curve) in enumerate(sorted(curves.items())):
        color = f"C{i}"  # mismo color por semilla: línea continua = train, discontinua = val
        tr = [(c["epoch"], c["train_loss"]) for c in curve if c["train_loss"] is not None]
        va = [(c["epoch"], c["val_loss"]) for c in curve]
        ax.plot(*zip(*tr), color=color, label=f"entrenamiento (semilla {seed})")
        ax.plot(*zip(*va), color=color, linestyle="--", label=f"validación (semilla {seed})")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida (entropía cruzada)")
    ax.set_title("Curvas de aprendizaje QLoRA")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", default=None, help="p. ej. 42,123,2026")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true",
                    help="no entrena: grafica y resume los results/lora_curves_seed*.csv ya guardados")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds_runs"]
    epochs = a.epochs or cfg["lora"]["epochs"]
    res = cfg["_resolved"]["results_dir"]
    if not a.plot_only:
        retriever, _ = build_retriever(cfg["experiments"]["retriever_for_rag"], cfg, load_chunks(cfg))
        for s in seeds:  # cada semilla guarda su CSV al terminar; si una falla, las anteriores quedan
            train_one(cfg, s, epochs, retriever)
    curves = load_curves(res)
    if not curves:
        print("No hay curvas guardadas en", res)
        return
    plot(curves, res / "lora_curves.png")
    finals = [c[-1]["val_loss"] for c in curves.values()]
    mean = sum(finals) / len(finals)
    sd = math.sqrt(sum((x - mean) ** 2 for x in finals) / max(len(finals) - 1, 1))
    print(f"Pérdida de validación final: media {mean:.4f} ± {sd:.4f} ({len(finals)} semillas)")


if __name__ == "__main__":
    main()
