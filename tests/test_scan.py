import numpy as np
import pytest
from PIL import Image

from datasetdoctor.scan import scan_folder, scan_manifest


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(len(str(path))).integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(path)


def test_class_folders(tmp_path):
    for c in ("cat", "dog"):
        for i in range(3):
            _img(tmp_path / c / f"{i}.png")
    (tmp_path / "readme.txt").write_text("x")
    (tmp_path / "cat" / ".hidden.png").write_text("x")
    s = scan_folder(tmp_path)
    assert s.layout == "class folders" and len(s.items) == 6
    assert {i.label for i in s.items} == {"cat", "dog"} and {i.split for i in s.items} == {""}
    assert s.other_files == ["readme.txt"]


def test_split_folders_with_aliases_and_zip_wrapper(tmp_path):
    root = tmp_path / "wrapper" / "MyData"
    for sp in ("Training", "valid", "TEST"):
        for c in ("a", "b"):
            _img(root / sp / c / "x.jpg")
    s = scan_folder(tmp_path / "wrapper")
    assert s.layout == "split/class folders"
    assert sorted({i.split for i in s.items}) == ["test", "train", "val"]
    assert {i.label for i in s.items} == {"a", "b"}
    assert s.items[0].path.count("/") == 2


def test_flat_folder(tmp_path):
    for i in range(3):
        _img(tmp_path / f"{i}.png")
    s = scan_folder(tmp_path)
    assert s.layout == "flat folder" and all(i.label == "" for i in s.items)


def test_manifest_with_alias_columns_missing_files_and_dropped_rows(tmp_path):
    _img(tmp_path / "imgs" / "1.png")
    _img(tmp_path / "imgs" / "2.png")
    _img(tmp_path / "imgs" / "3.png")
    (tmp_path / "m.csv").write_text("filename;class;subset;action\nimgs/1.png;benign;training;keep\n"
                                    "imgs\\2.png;malignant;testing;keep\nimgs/3.png;benign;training;drop\n"
                                    "imgs/missing.png;benign;training;keep\n")
    s = scan_manifest(tmp_path / "m.csv")
    assert [(i.path, i.label, i.split) for i in s.items] == [("imgs/1.png", "benign", "train"), ("imgs/2.png", "malignant", "test")]
    assert s.missing == ["imgs/missing.png"]


def test_manifest_needs_a_path_column(tmp_path):
    (tmp_path / "m.csv").write_text("label,split\na,train\n")
    with pytest.raises(ValueError, match="path column"):
        scan_manifest(tmp_path / "m.csv")
