import shutil

import numpy as np
from PIL import Image

from datasetdoctor import audit


def _make(root, spec, size=64, seed=0):
    """spec: {(split, label): n}. Each image is random texture, so all are distinct."""
    rng = np.random.default_rng(seed)
    for (split, label), n in spec.items():
        for i in range(n):
            p = root / split / label / f"{label}_{i}.png" if split else root / label / f"{label}_{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            a = rng.integers(0, 255, (size // 4, size // 4, 3), dtype=np.uint8)
            Image.fromarray(a).resize((size, size), Image.BICUBIC).save(p)


def test_clean_dataset_passes(tmp_path):
    _make(tmp_path, {("train", "a"): 20, ("train", "b"): 20, ("test", "a"): 6, ("test", "b"): 6})
    res = audit(tmp_path, workers=1)
    assert {c.key: c.status for c in res.checks if c.status not in ("ok", "info")} == {}
    assert res.pairs == []


def test_missing_class_in_test_and_imbalance(tmp_path):
    _make(tmp_path, {("train", "a"): 40, ("train", "b"): 8, ("train", "c"): 6, ("test", "a"): 5, ("test", "b"): 3})
    c = audit(tmp_path, workers=1).check("balance")
    assert c.status == "fail" and "no test images for c" in c.summary.lower()
    assert "fewer than 5 test images for b" in c.summary and c.data["imbalance_ratio"] > 6


def test_no_split_means_leakage_is_info(tmp_path):
    _make(tmp_path, {("", "a"): 6, ("", "b"): 6})
    res = audit(tmp_path, workers=1)
    assert res.check("leakage").status == "info" and res.layout == "class folders"


def test_rotation_search_can_be_switched_off(tmp_path):
    _make(tmp_path, {("train", "a"): 6, ("test", "a"): 2, ("train", "b"): 6, ("test", "b"): 2})
    src = tmp_path / "train" / "a" / "a_0.png"
    Image.open(src).transpose(Image.ROTATE_90).save(tmp_path / "test" / "a" / "rotated.png")
    assert audit(tmp_path, workers=1).check("leakage").status == "fail"
    assert audit(tmp_path, workers=1, rotations=False).check("leakage").status == "ok"


def test_threshold_controls_near_duplicates(tmp_path):
    _make(tmp_path, {("train", "a"): 6, ("test", "a"): 2, ("train", "b"): 6, ("test", "b"): 2})
    im = Image.open(tmp_path / "train" / "a" / "a_1.png").convert("RGB")
    im.resize((40, 40)).resize((64, 64)).save(tmp_path / "test" / "a" / "copy.jpg", quality=60)
    near = [p for p in audit(tmp_path, workers=1).pairs if p["kind"] == "near"]
    assert len(near) == 1 and 0.95 <= near[0]["score"] < 1.0
    assert not [p for p in audit(tmp_path, workers=1, near_threshold=0.9999).pairs if p["kind"] == "near"]


def test_shortcut_ok_when_all_classes_share_file_properties(tmp_path):
    _make(tmp_path, {("", "a"): 12, ("", "b"): 12, ("", "c"): 12})
    assert audit(tmp_path, workers=1).check("shortcut").status == "ok"


def test_parallel_and_serial_give_the_same_result(demo):
    root, _, res = demo
    par = audit(root, workers=2)
    assert [(p["a"], p["b"], p["kind"]) for p in par.pairs] == [(p["a"], p["b"], p["kind"]) for p in res.pairs]
    assert [c.status for c in par.checks] == [c.status for c in res.checks]


def test_max_images_limits_the_audit(demo):
    root, _, _ = demo
    res = audit(root, workers=1, max_images=30)
    assert res.n_images == 30 and res.params["truncated"]


def _lookalike_pair(tmp_path):
    """Same design and position, different 'specimen': new fine surface texture and colour."""
    from datasetdoctor.synthetic import _coin
    rng = np.random.default_rng(7)
    a = _coin(rng, "star", 160)
    arr = np.asarray(a, float)
    tex = np.random.default_rng(8).normal(0, 22, arr.shape[:2])[..., None]
    from scipy import ndimage
    tex = ndimage.gaussian_filter(tex, (0.8, 0.8, 0))
    b = Image.fromarray(np.clip(arr * [0.9, 1.05, 1.1] + tex, 0, 255).astype(np.uint8))
    return a, b


def test_lookalike_specimens_are_not_called_duplicates(tmp_path):
    a, b = _lookalike_pair(tmp_path)
    for split in ("train", "test"):
        (tmp_path / split / "star").mkdir(parents=True)
    a.save(tmp_path / "train" / "star" / "a.png")
    b.save(tmp_path / "test" / "star" / "b.png")
    from datasetdoctor.analyze import analyze_image
    da = analyze_image(str(tmp_path / "train" / "star" / "a.png"))["descriptor"]
    db = analyze_image(str(tmp_path / "test" / "star" / "b.png"))["descriptor"]
    assert float((da * db).sum()) > 0.9, "the pair should be a stage-1 candidate"
    assert audit(tmp_path, workers=1).pairs == []


def test_quarter_size_copy_is_still_found(tmp_path):
    _make(tmp_path, {("train", "a"): 4, ("test", "a"): 1}, size=160)
    src = Image.open(tmp_path / "train" / "a" / "a_0.png")
    src.resize((40, 40), Image.BICUBIC).save(tmp_path / "test" / "a" / "small_copy.jpg", quality=85)
    res = audit(tmp_path, workers=1)
    assert len(res.pairs) == 1
    assert {res.records[res.pairs[0]["a"]]["path"], res.records[res.pairs[0]["b"]]["path"]} == \
        {"test/a/small_copy.jpg", "train/a/a_0.png"}
    assert res.check("leakage").status == "fail"
