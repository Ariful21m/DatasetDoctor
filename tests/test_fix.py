import csv
import hashlib

import numpy as np

from datasetdoctor import audit
from datasetdoctor.fix import clean_manifest, summarize, write_manifest


def _tree_hash(root):
    h = hashlib.md5()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def test_drop_strategy_removes_leaks_and_reaudit_is_clean(demo, tmp_path):
    root, truth, res = demo
    before = _tree_hash(root)
    rows = clean_manifest(res)
    s = summarize(rows)
    assert s["review"] == 2 * len(truth["label_conflicts"])
    dropped = {r["path"] for r in rows if r["action"] == "drop"}
    for _, test_copy in truth["leak_train_test"] + truth["leak_rotated"] + truth["leak_val_test"]:
        assert test_copy in dropped
    assert set(truth["corrupt"] + truth["empty"]) <= dropped
    m = tmp_path / "clean.csv"
    write_manifest(rows, m)
    again = audit(root, manifest=m, workers=1)
    assert again.check("leakage").status == "ok" and again.check("duplicates").status == "ok"
    assert again.check("files").data["unusable"] == 0
    assert _tree_hash(root) == before, "fix must never change the dataset files"


def test_move_strategy_moves_groups_to_train(demo):
    _, truth, res = demo
    rows = {r["path"]: r for r in clean_manifest(res, leak="move")}
    for _, test_copy in truth["leak_train_test"]:
        assert rows[test_copy]["split"] == "train" and rows[test_copy]["action"] == "moved"


def test_drop_conflicts(demo):
    _, truth, res = demo
    rows = {r["path"]: r for r in clean_manifest(res, drop_conflicts=True)}
    for a, b in truth["label_conflicts"]:
        assert rows[a]["action"] == rows[b]["action"] == "drop"


def test_group_aware_split_keeps_groups_together_and_is_stratified(demo):
    _, _, res = demo
    rows = clean_manifest(res, make_split=(0.6, 0.2, 0.2), seed=1, drop_near=True)
    split_of = {r["path"]: r["split"] for r in rows if r["action"] != "drop"}
    for g in res.groups:
        kept = {split_of[res.records[i]["path"]] for i in g["members"] if res.records[i]["path"] in split_of}
        assert len(kept) <= 1
    kept_rows = [r for r in rows if r["action"] != "drop"]
    for label in ("wheel", "star", "crescent"):
        lab = [r for r in kept_rows if r["label"] == label]
        share = np.mean([r["split"] == "train" for r in lab])
        assert 0.5 < share < 0.7
    # drop_near keeps one image per group per split, so nothing within a split is a duplicate any more
    assert all(r["reason"].startswith(("near-duplicate", "identical")) or r["action"] != "drop" or "decode" in r["reason"]
               or "empty" in r["reason"] for r in rows)


def test_manifest_file_format(demo, tmp_path):
    _, _, res = demo
    m = tmp_path / "m.csv"
    write_manifest(clean_manifest(res), m)
    rows = list(csv.DictReader(open(m, encoding="utf-8")))
    assert set(rows[0]) == {"path", "label", "split", "original_split", "action", "reason"}
    assert len(rows) == res.n_images
