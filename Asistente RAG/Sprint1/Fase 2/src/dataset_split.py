"""Partición 70/15/15 por grupo de artículos (norma + capítulo).

Regla de oro: un grupo completo cae en una sola partición, de modo que no haya
fuga de información (0 grupos y 0 fragmentos compartidos). La asignación es
estratificada por norma y se apoya en un reparto voraz que reduce el desbalance.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .config import Settings
from .utils import write_json, write_jsonl

SPLITS = ("train", "val", "test")


def _split_targets(settings: Settings, total: int) -> dict[str, float]:
    return {
        "train": settings.split["train"] * total,
        "val": settings.split["val"] * total,
        "test": settings.split["test"] * total,
    }


def assign_groups(settings: Settings, chunks: list[dict], pairs: list[dict]) -> dict[str, str]:
    """Devuelve {group_id: split} minimizando el desbalance dentro de cada norma."""
    chunk_group = {c["chunk_id"]: c["group_id"] for c in chunks}
    groups_by_norm: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for c in chunks:
        groups_by_norm[c["norm_id"]][c["group_id"]] = 0  # garantiza incluir todos los grupos
    for p in pairs:
        if p["answerable"] and p["source_chunk_id"] in chunk_group:
            gid = chunk_group[p["source_chunk_id"]]
            groups_by_norm[p["norm_id"]][gid] += 1

    group_to_split: dict[str, str] = {}
    for norm_id, groups in groups_by_norm.items():
        total = sum(groups.values())
        targets = _split_targets(settings, total)
        current = {s: 0 for s in SPLITS}
        # Los grupos más grandes se asignan primero (voraz por mayor déficit).
        for gid, size in sorted(groups.items(), key=lambda kv: kv[1], reverse=True):
            deficits = {s: targets[s] - current[s] for s in SPLITS}
            split = max(SPLITS, key=lambda s: (deficits[s], -SPLITS.index(s)))
            group_to_split[gid] = split
            current[split] += size
    return group_to_split


def _assign_unanswerable(settings: Settings, pairs: list[dict]) -> dict[str, str]:
    rng = random.Random(settings.seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n = len(pairs)
    n_train = round(n * settings.split["train"])
    n_val = round(n * settings.split["val"])
    out: dict[str, str] = {}
    for rank, i in enumerate(idx):
        if rank < n_train:
            s = "train"
        elif rank < n_train + n_val:
            s = "val"
        else:
            s = "test"
        out[pairs[i]["qa_id"]] = s
    return out


def build_splits(settings: Settings, chunks: list[dict], pairs: list[dict]) -> dict:
    chunk_group = {c["chunk_id"]: c["group_id"] for c in chunks}
    group_to_split = assign_groups(settings, chunks, pairs)
    unanswerable_split = _assign_unanswerable(
        settings, [p for p in pairs if not p["answerable"]]
    )

    for c in chunks:
        c["split"] = group_to_split[c["group_id"]]

    for p in pairs:
        if p["answerable"]:
            p["split"] = group_to_split[chunk_group[p["source_chunk_id"]]]
        else:
            p["split"] = unanswerable_split[p["qa_id"]]

    by_split_pairs = {s: [] for s in SPLITS}
    by_split_chunks = {s: [] for s in SPLITS}
    for p in pairs:
        by_split_pairs[p["split"]].append(p)
    for c in chunks:
        by_split_chunks[c["split"]].append(c)

    for s in SPLITS:
        write_jsonl(settings.splits_dir / f"{s}.jsonl", by_split_pairs[s])
        write_jsonl(settings.chunks_by_split_dir / f"{s}.jsonl", by_split_chunks[s])

    # Verificación de fuga: ningún grupo ni fragmento en dos particiones.
    group_sets = {s: {c["group_id"] for c in by_split_chunks[s]} for s in SPLITS}
    chunk_sets = {s: {c["chunk_id"] for c in by_split_chunks[s]} for s in SPLITS}
    shared_groups = sum(
        len(group_sets[a] & group_sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    )
    shared_chunks = sum(
        len(chunk_sets[a] & chunk_sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    )

    def _norm_counts(rows):
        d: dict[str, int] = defaultdict(int)
        for r in rows:
            d[r.get("norm_id") or "sin_respuesta"] += 1
        return dict(sorted(d.items()))

    manifest = {
        "seed": settings.seed,
        "ratios_target": {k: settings.split[k] for k in SPLITS},
        "totals": {
            s: {
                "pairs": len(by_split_pairs[s]),
                "answerable": sum(1 for p in by_split_pairs[s] if p["answerable"]),
                "unanswerable": sum(1 for p in by_split_pairs[s] if not p["answerable"]),
                "chunks": len(by_split_chunks[s]),
                "groups": len(group_sets[s]),
            }
            for s in SPLITS
        },
        "pairs_by_norm": {s: _norm_counts(by_split_pairs[s]) for s in SPLITS},
        "leakage_check": {
            "shared_groups": shared_groups,
            "shared_chunks": shared_chunks,
            "ok": shared_groups == 0 and shared_chunks == 0,
        },
        "group_to_split": dict(sorted(group_to_split.items())),
    }
    write_json(settings.splits_dir / "split_manifest.json", manifest)
    return manifest
