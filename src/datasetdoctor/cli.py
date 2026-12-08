"""Command-line interface: datasetdoctor audit | fix | demo."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from . import __version__

ICON = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "info": "INFO"}


def _progress(done, total):
    width = 30
    filled = int(width * done / max(1, total))
    sys.stderr.write(f"\r  analysing images [{'#' * filled}{'.' * (width - filled)}] {done}/{total}")
    if done == total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _print_result(res) -> None:
    print(f"\nDataset: {res.root}  ({res.layout}, {res.n_images} images, {res.n_readable} readable)")
    for c in sorted(res.checks, key=lambda c: {"fail": 0, "warn": 1, "info": 2, "ok": 3}[c.status]):
        print(f"  [{ICON[c.status]}] {c.title}: {c.summary}")


def _audit_args(p):
    p.add_argument("path", help="dataset folder (or the root that manifest paths are relative to)")
    p.add_argument("--manifest", help="CSV with a path column and optional label and split columns")
    p.add_argument("--threshold", type=float, default=0.95,
                   help="near-duplicate correlation threshold (default 0.95; lower finds more, with more false alarms)")
    p.add_argument("--no-rotations", action="store_true", help="do not look for rotated or mirrored copies")
    p.add_argument("--workers", type=int, default=None, help="parallel processes for reading images")
    p.add_argument("--max-images", type=int, default=None, help="audit only the first N images (quick look)")


def _run_audit(a):
    from .audit import audit
    return audit(a.path, manifest=a.manifest, near_threshold=a.threshold, rotations=not a.no_rotations,
                 workers=a.workers, max_images=a.max_images, progress=_progress)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="datasetdoctor", description="Audit image datasets for leakage, duplicates, "
                                 "label conflicts, imbalance, quality outliers, shortcut risk and privacy problems.")
    ap.add_argument("--version", action="version", version=f"datasetdoctor {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit", help="audit a dataset and write an HTML report")
    _audit_args(pa)
    pa.add_argument("--out", default="datasetdoctor_report", help="output folder (default: datasetdoctor_report)")
    pa.add_argument("--open", action="store_true", help="open the report in a browser when done")
    pa.add_argument("--strict", action="store_true", help="exit with code 1 if any check fails (for CI pipelines)")

    pf = sub.add_parser("fix", help="write a clean manifest without leaked, duplicate or broken images")
    _audit_args(pf)
    pf.add_argument("--out", default="clean_manifest.csv", help="output CSV (default: clean_manifest.csv)")
    pf.add_argument("--leak", choices=["drop", "move"], default="drop",
                    help="drop leaked copies from val/test (default) or move whole duplicate groups to train")
    pf.add_argument("--drop-conflicts", action="store_true", help="drop images whose duplicates carry another label")
    pf.add_argument("--make-split", metavar="TRAIN,VAL,TEST",
                    help="make a new stratified split that keeps duplicates together, e.g. 0.7,0.15,0.15")
    pf.add_argument("--drop-near-duplicates", action="store_true",
                    help="inside each split keep one image per near-duplicate group (default: drop identical copies only)")
    pf.add_argument("--seed", type=int, default=0)

    pd = sub.add_parser("demo", help="create a small demo dataset with planted problems and audit it")
    pd.add_argument("--out", default="datasetdoctor_demo", help="folder for the demo dataset and report")
    pd.add_argument("--open", action="store_true")

    a = ap.parse_args(argv)

    if a.cmd == "audit":
        res = _run_audit(a)
        paths = res.write(a.out)
        _print_result(res)
        print(f"\nReport: {paths['report']}\nAlso written: findings.json, images.csv, duplicates.csv, dataset_card.md")
        if a.open:
            webbrowser.open(Path(paths["report"]).resolve().as_uri())
        return 1 if (a.strict and res.status == "fail") else 0

    if a.cmd == "fix":
        from .fix import clean_manifest, summarize, write_manifest
        res = _run_audit(a)
        split = tuple(float(x) for x in a.make_split.split(",")) if a.make_split else None
        rows = clean_manifest(res, leak=a.leak, drop_conflicts=a.drop_conflicts, make_split=split, seed=a.seed,
                              drop_near=a.drop_near_duplicates)
        write_manifest(rows, a.out)
        s = summarize(rows)
        print(f"\nClean manifest: {a.out}")
        print(f"  kept {s['kept']} of {s['total']} images, dropped {s['dropped']}, moved {s['moved']}, "
              f"to review {s['review']}")
        print("  split sizes: " + ", ".join(f"{k or 'none'} {v}" for k, v in sorted(s["splits"].items())))
        print("  Your files were not changed. Train from the rows whose action is not 'drop'.")
        return 0

    if a.cmd == "demo":
        from .audit import audit
        from .synthetic import make_demo_dataset
        root = Path(a.out) / "coins-demo"
        make_demo_dataset(root)
        print(f"Demo dataset written to {root} (synthetic coin images with planted problems)")
        res = audit(root, progress=_progress)
        paths = res.write(Path(a.out) / "report")
        _print_result(res)
        print(f"\nReport: {paths['report']}")
        if a.open:
            webbrowser.open(Path(paths["report"]).resolve().as_uri())
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
