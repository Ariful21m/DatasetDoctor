"""End-to-end: every problem planted in the demo dataset is found, and nothing else."""
from conftest import found_pairs


def test_finds_every_planted_duplicate_pair_and_no_false_ones(demo, truth_pairs):
    _, _, res = demo
    found = found_pairs(res)
    planted = set().union(*truth_pairs.values())
    assert set(found) == planted


def test_kinds_and_transforms(demo, truth_pairs):
    _, _, res = demo
    found = found_pairs(res)
    assert all(found[p]["kind"] == "exact" for p in truth_pairs["exact_within_split"] | truth_pairs["leak_val_test"])
    assert all(found[p]["kind"] == "pixel" for p in truth_pairs["pixel_duplicates"])
    assert all(found[p]["kind"] == "near" and found[p]["transform"] == "identity" for p in truth_pairs["leak_train_test"])
    assert {found[p]["transform"] for p in truth_pairs["leak_rotated"]} <= {"flip_lr", "flip_ud", "rot90", "rot270", "rot180"}
    assert all(found[p]["score"] > 0.99 for p in found)


def test_check_statuses(demo):
    _, _, res = demo
    status = {c.key: c.status for c in res.checks}
    assert status == {"files": "fail", "leakage": "fail", "label_conflicts": "fail", "duplicates": "warn",
                      "balance": "ok", "quality": "warn", "properties": "warn", "shortcut": "fail", "privacy": "warn"}
    assert res.status == "fail"


def test_leakage_numbers(demo, truth_pairs):
    _, truth, res = demo
    c = res.check("leakage")
    n_leak = len(truth["leak_train_test"]) + len(truth["leak_rotated"]) + len(truth["leak_val_test"])
    assert c.data["leaked"] == {"test": n_leak}
    assert c.data["from_val"] == {"test": 1}
    assert len(c.rows) == n_leak


def test_files_quality_privacy_and_conflicts(demo):
    _, truth, res = demo
    files = {r["image"]: r["severity"] for r in res.check("files").rows}
    assert files == {truth["corrupt"][0]: "unusable", truth["empty"][0]: "unusable",
                     truth["extension_mismatch"][0]: "misnamed"}
    assert res.check("files").data["other_files"] == truth["other_files"]
    q = {r["image"]: r["problem"] for r in res.check("quality").rows}
    assert set(q) == set(truth["blank"] + truth["dark"] + truth["blurry"] + truth["tiny"])
    assert q[truth["blank"][0]].startswith("blank") and q[truth["dark"][0]].startswith("very dark")
    assert "blurry" in q[truth["blurry"][0]] and "very small" in q[truth["tiny"][0]]
    assert [r["image"] for r in res.check("privacy").rows] == truth["gps"]
    assert res.check("label_conflicts").data["groups"] == len(truth["label_conflicts"])
    assert res.check("duplicates").data["redundant"] == 4


def test_shortcut_detects_the_planted_size_difference(demo):
    _, truth, res = demo
    c = res.check("shortcut")
    assert c.data["balanced_accuracy"] > 0.6 and c.data["null_mean"] < 0.45
    assert {"width", "height"} & set(c.data["importances"])
    row = next(r for r in c.rows if r["class"] == truth["shortcut_class"])
    assert row["most common size"].startswith("160×160")


def test_writes_all_outputs(demo, tmp_path):
    _, _, res = demo
    paths = res.write(tmp_path / "out")
    html = paths["report"].read_text()
    assert html.startswith("<!doctype html>") and "Train/test leakage" in html and "data:image/jpeg;base64" in html
    assert "<script" not in html.lower()
    import csv
    import json
    data = json.loads(paths["findings"].read_text())
    assert data["summary"]["status"] == "fail" and len(data["pairs"]) == len(res.pairs)
    rows = list(csv.DictReader(open(paths["images"], encoding="utf-8")))
    assert len(rows) == res.n_images and any("leak" in r["flags"] for r in rows)
    card = paths["card"].read_text()
    assert "| crescent |" in card and "Train/test leakage | Problem" in card
