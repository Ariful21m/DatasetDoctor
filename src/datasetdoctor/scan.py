"""Find the images of a dataset and their labels and splits.

Supported layouts:
  root/<class>/*.jpg                     (one folder per class, no split)
  root/<split>/<class>/*.jpg             (train / val / test folders, then class folders)
  root/<split>/*.jpg                     (split folders without classes)
  a CSV manifest with a path column and optional label and split columns.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

from .analyze import IMAGE_EXTENSIONS

SPLIT_ALIASES = {
    "train": "train", "training": "train", "trn": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test", "tst": "test", "holdout": "test",
}
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
PATH_COLS = ("path", "filepath", "file_path", "file", "filename", "image", "image_path", "img", "id")
LABEL_COLS = ("label", "class", "category", "target", "y", "class_name", "diagnosis")
SPLIT_COLS = ("split", "subset", "set", "fold", "partition")
SKIP_DIRS = {"__macosx", ".git", ".ipynb_checkpoints", "__pycache__"}


@dataclass
class Item:
    abspath: str
    path: str      # relative, forward slashes
    label: str
    split: str     # "train", "val", "test", another split name, or "" when the dataset has no split


@dataclass
class Scan:
    root: str
    layout: str
    items: list = field(default_factory=list)
    other_files: list = field(default_factory=list)
    missing: list = field(default_factory=list)   # manifest rows whose file does not exist


def _norm_split(name: str) -> str | None:
    return SPLIT_ALIASES.get(name.strip().lower())


def _walk(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d.lower() not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.startswith(".") or fn.startswith("._") or fn.lower() in ("thumbs.db", "desktop.ini"):
                continue
            yield Path(dirpath) / fn


def _single_child_dir(root: Path) -> Path:
    """Zip files often wrap everything in one top folder. Step into it."""
    while True:
        entries = [e for e in root.iterdir() if not e.name.startswith(".") and e.name.lower() not in SKIP_DIRS]
        files = [e for e in entries if e.is_file() and e.suffix.lower() in IMAGE_EXTENSIONS]
        dirs = [e for e in entries if e.is_dir()]
        if len(dirs) == 1 and not files and _norm_split(dirs[0].name) is None:
            sub = dirs[0]
            subdirs = [e for e in sub.iterdir() if e.is_dir()]
            if subdirs:
                root = sub
                continue
        return root


def scan_folder(root: str | os.PathLike, step_into_single_folder: bool = True) -> Scan:
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    if step_into_single_folder:
        root = _single_child_dir(root)
    top_dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in SKIP_DIRS]
    split_dirs = {d.name: _norm_split(d.name) for d in top_dirs if _norm_split(d.name)}
    has_splits = bool(split_dirs)
    scan = Scan(root=str(root), layout="")
    for p in _walk(root):
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            if p.name.lower() not in ("truth.json",):
                scan.other_files.append(rel)
            continue
        split, label = "", ""
        if has_splits and parts[0] in split_dirs:
            split = split_dirs[parts[0]]
            label = parts[1] if len(parts) > 2 else ""
        elif has_splits:
            split = "(outside splits)"
            label = parts[0] if len(parts) > 1 else ""
        else:
            label = parts[0] if len(parts) > 1 else ""
        scan.items.append(Item(str(p), rel, label, split))
    has_labels = any(i.label for i in scan.items)
    scan.layout = ("split/class folders" if has_labels else "split folders") if has_splits else \
        ("class folders" if has_labels else "flat folder")
    return scan


def _pick(header: list[str], names) -> int | None:
    low = [h.strip().lower() for h in header]
    for n in names:
        if n in low:
            return low.index(n)
    return None


def scan_manifest(manifest: str | os.PathLike, root: str | os.PathLike | None = None) -> Scan:
    manifest = Path(manifest).resolve()
    root = Path(root).resolve() if root else manifest.parent
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(f, dialect))
    if not rows:
        raise ValueError("The manifest is empty.")
    header = rows[0]
    ip, il, isp = _pick(header, PATH_COLS), _pick(header, LABEL_COLS), _pick(header, SPLIT_COLS)
    iact = _pick(header, ("action",))   # clean manifests written by `datasetdoctor fix`
    if ip is None:
        raise ValueError(f"The manifest needs a path column (one of: {', '.join(PATH_COLS)}). Found: {header}")
    scan = Scan(root=str(root), layout="manifest")
    for r in rows[1:]:
        if not r or len(r) <= ip or not r[ip].strip():
            continue
        if iact is not None and len(r) > iact and r[iact].strip().lower() == "drop":
            continue
        raw = r[ip].strip().replace("\\", "/")
        p = Path(raw) if Path(raw).is_absolute() else root / raw
        label = r[il].strip() if il is not None and len(r) > il else ""
        split = ""
        if isp is not None and len(r) > isp:
            s = r[isp].strip()
            split = _norm_split(s) or s
        try:
            rel = p.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = raw
        if not p.exists():
            scan.missing.append(rel)
            continue
        scan.items.append(Item(str(p), rel, label, split))
    return scan
