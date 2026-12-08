"""Run every check on a dataset and collect the results."""
from __future__ import annotations

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .analyze import analyze_image, file_extension
from .checks import (Check, build_groups, check_balance, check_duplicates, check_files, check_label_conflicts,
                     check_leakage, check_privacy, check_properties, check_quality, check_shortcut,
                     find_duplicate_pairs, overall_status)
from .scan import Scan, scan_folder, scan_manifest

RECORD_FIELDS = ["path", "split", "label", "size_bytes", "ext", "format", "width", "height", "mode", "md5",
                 "pixel_md5", "phash", "mean", "std", "blur", "exif_gps", "camera", "error", "group", "flags"]


@dataclass
class AuditResult:
    root: str
    layout: str
    records: list
    checks: list
    pairs: list
    groups: list
    params: dict
    elapsed: float
    other_files: list = field(default_factory=list)
    version: str = __version__

    @property
    def status(self) -> str:
        return overall_status(self.checks)

    def check(self, key: str) -> Check:
        return next(c for c in self.checks if c.key == key)

    @property
    def n_images(self) -> int:
        return len(self.records)

    @property
    def n_readable(self) -> int:
        return sum(1 for r in self.records if not r.get("error"))

    def summary(self) -> dict:
        return {"dataset": self.root, "layout": self.layout, "images": self.n_images, "readable": self.n_readable,
                "status": self.status, "checks": {c.key: c.status for c in self.checks},
                "duplicate_groups": len(self.groups), "version": self.version}

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "params": self.params, "elapsed_seconds": round(self.elapsed, 2),
                "checks": [c.to_dict() for c in self.checks],
                "pairs": [{**p, "image_a": self.records[p["a"]]["path"], "image_b": self.records[p["b"]]["path"]}
                          for p in self.pairs],
                "groups": [{**g, "members": [self.records[i]["path"] for i in g["members"]]} for g in self.groups]}

    def write(self, out_dir: str | os.PathLike, html: bool = True) -> dict:
        """Write report.html, findings.json, images.csv, duplicates.csv and dataset_card.md."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        (out / "findings.json").write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        paths["findings"] = out / "findings.json"
        with open(out / "images.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RECORD_FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in self.records:
                w.writerow({**r, "flags": ";".join(r.get("flags", []))})
        paths["images"] = out / "images.csv"
        with open(out / "duplicates.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["group", "image_a", "split_a", "label_a", "image_b", "split_b", "label_b", "kind", "score", "transform"])
            for p in self.pairs:
                a, b = self.records[p["a"]], self.records[p["b"]]
                w.writerow([a.get("group"), a["path"], a["split"], a["label"], b["path"], b["split"], b["label"],
                            p["kind"], p["score"], p["transform"]])
        paths["duplicates"] = out / "duplicates.csv"
        from .report import dataset_card, html_report
        (out / "dataset_card.md").write_text(dataset_card(self), encoding="utf-8")
        paths["card"] = out / "dataset_card.md"
        if html:
            (out / "report.html").write_text(html_report(self), encoding="utf-8")
            paths["report"] = out / "report.html"
        return paths


def _analyze_many(paths: list[str], workers: int, progress=None) -> list[dict]:
    if workers <= 1 or len(paths) < 32:
        out = []
        for k, p in enumerate(paths):
            out.append(analyze_image(p))
            if progress and (k % 25 == 0 or k == len(paths) - 1):
                progress(k + 1, len(paths))
        return out
    out = [None] * len(paths)
    # Threads, not processes: Pillow, NumPy and SciPy release the GIL while decoding and resizing, so threads
    # scale well, and they work in notebooks and scripts without an `if __name__ == "__main__"` guard.
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, res in enumerate(ex.map(analyze_image, paths)):
            out[k] = res
            if progress and (k % 100 == 0 or k == len(paths) - 1):
                progress(k + 1, len(paths))
    return out


def audit(path: str | os.PathLike, manifest: str | os.PathLike | None = None, near_threshold: float = 0.95,
          rotations: bool = True, workers: int | None = None, max_images: int | None = None,
          shortcut: bool = True, progress=None) -> AuditResult:
    """Audit an image dataset folder (or a CSV manifest) and return an AuditResult.

    near_threshold: correlation of high-pass thumbnails above which two images count as near-duplicates.
    rotations: also match copies that are rotated by 90/180/270 degrees or mirrored.
    """
    t0 = time.time()
    scan: Scan = scan_manifest(manifest, path) if manifest else scan_folder(path)
    items = scan.items[:max_images] if max_images else scan.items
    if workers is None:
        workers = max(1, min(8, os.cpu_count() or 2))
    results = _analyze_many([it.abspath for it in items], workers, progress)
    records, descriptors = [], []
    for it, res in zip(items, results):
        desc = res.pop("descriptor", None)
        rec = {"path": it.path, "abspath": it.abspath, "split": it.split, "label": it.label,
               "ext": file_extension(it.path), **res, "group": None, "flags": []}
        records.append(rec)
        descriptors.append(desc)
    pairs = find_duplicate_pairs(records, descriptors, threshold=near_threshold, rotations=rotations)
    groups = build_groups(len(records), pairs, records)
    checks = [
        check_files(records, scan.other_files, scan.missing),
        check_leakage(records, pairs, groups),
        check_label_conflicts(records, pairs, groups),
        check_duplicates(records, pairs, groups),
        check_balance(records),
        check_quality(records),
        check_properties(records),
    ]
    if shortcut:
        checks.append(check_shortcut(records))
    checks.append(check_privacy(records))
    params = {"near_threshold": near_threshold, "rotations": rotations, "manifest": str(manifest) if manifest else None,
              "max_images": max_images, "truncated": bool(max_images and len(scan.items) > max_images),
              "total_found": len(scan.items)}
    return AuditResult(root=scan.root, layout=scan.layout, records=records, checks=checks, pairs=pairs, groups=groups,
                       params=params, elapsed=time.time() - t0, other_files=scan.other_files)
