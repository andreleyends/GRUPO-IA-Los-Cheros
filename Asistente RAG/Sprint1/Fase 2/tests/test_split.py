from dataclasses import replace

from src.config import load_settings
from src.dataset_split import build_splits


def make_data():
    chunks = []
    pairs = []
    qa = 1
    for norm in ("N01", "N02"):
        for g in range(20):
            gid = f"{norm}::g{g}"
            for k in range(2):
                cid = f"{norm}-{g:04d}-{k:02d}"
                chunks.append({"chunk_id": cid, "group_id": gid, "norm_id": norm, "split": None})
                pairs.append(
                    {
                        "qa_id": f"QA{qa:05d}",
                        "answerable": True,
                        "source_chunk_id": cid,
                        "norm_id": norm,
                    }
                )
                qa += 1
    pairs.append(
        {"qa_id": f"QA{qa:05d}", "answerable": False, "source_chunk_id": None, "norm_id": None}
    )
    return chunks, pairs


def test_build_splits_has_no_leakage_and_all_splits(tmp_path):
    settings = load_settings(create_dirs=False)
    settings = replace(
        settings,
        splits_dir=tmp_path / "splits",
        chunks_by_split_dir=tmp_path / "chunks_by_split",
    )
    chunks, pairs = make_data()
    manifest = build_splits(settings, chunks, pairs)

    assert manifest["leakage_check"] == {
        "shared_groups": 0,
        "shared_chunks": 0,
        "ok": True,
    }
    assert all(manifest["totals"][s]["pairs"] > 0 for s in ("train", "val", "test"))
    assert sum(manifest["totals"][s]["pairs"] for s in ("train", "val", "test")) == len(pairs)
    assert all(p["split"] in ("train", "val", "test") for p in pairs)

    group_splits = {}
    for c in chunks:
        group_splits.setdefault(c["group_id"], set()).add(c["split"])
    assert all(len(s) == 1 for s in group_splits.values())
