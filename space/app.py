"""DatasetDoctor web app (Hugging Face Space).

Upload a zip of an image dataset and get an audit report: train/test leakage (including rotated and mirrored
copies), duplicates, label conflicts, class balance, quality outliers, shortcut risk and GPS metadata.
"""
from __future__ import annotations

import html
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import gradio as gr

from datasetdoctor import __version__, audit
from datasetdoctor.fix import clean_manifest, summarize, write_manifest
from datasetdoctor.report import STATUS_TEXT
from datasetdoctor.scan import _single_child_dir, scan_manifest
from datasetdoctor.synthetic import demo_zip_bytes, make_demo_dataset

# Hugging Face's free plan runs Gradio Spaces on ZeroGPU hardware, which refuses to start an
# app that has no @spaces.GPU function. This app runs entirely on the CPU: the function below
# is never called and uses no GPU time. Outside Hugging Face the import fails and nothing happens.
try:
    import spaces

    @spaces.GPU(duration=10)
    def _zerogpu_probe():
        return "ok"
except ImportError:
    spaces = None

MAX_IMAGES = 4000                  # keeps an audit on the free CPU tier under about a minute
MAX_ZIP_ENTRIES = 12000
MAX_UNZIPPED_BYTES = 1_500_000_000
WORKERS = 2
ROW = "display:flex;gap:10px;align-items:flex-start;padding:8px 4px;border-bottom:1px solid rgba(128,128,128,.2)"
COLOURS = {"ok": ("#e3f4e8", "#24774a"), "warn": ("#fff1d1", "#8a5a00"), "fail": ("#fde2e1", "#b42318"),
           "info": ("#eef1f4", "#52606d")}


def safe_extract(zip_path: str, dest: Path) -> None:
    """Extract a zip without letting entries escape the destination, and with size limits."""
    try:
        z = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise gr.Error("That file is not a valid .zip archive.")
    with z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) > MAX_ZIP_ENTRIES:
            raise gr.Error(f"The zip has {len(infos)} files. The online demo accepts up to {MAX_ZIP_ENTRIES}; "
                           "for bigger datasets install the Python package and run it on your own computer.")
        if sum(i.file_size for i in infos) > MAX_UNZIPPED_BYTES:
            raise gr.Error("The unzipped dataset is larger than 1.5 GB. Run the Python package locally instead.")
        dest = dest.resolve()
        for i in infos:
            name = i.filename.replace("\\", "/")
            parts = Path(name).parts
            if name.startswith("/") or ".." in parts or "__MACOSX" in parts:
                continue
            target = (dest / name).resolve()
            if dest not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def _scorecard(res) -> str:
    n_fail = sum(c.status == "fail" for c in res.checks)
    n_warn = sum(c.status == "warn" for c in res.checks)
    bg, fg = COLOURS[res.status]
    head = {"fail": f"{n_fail} serious problem{'s' if n_fail != 1 else ''}, {n_warn} warning{'s' if n_warn != 1 else ''}",
            "warn": f"No serious problems, {n_warn} warning{'s' if n_warn != 1 else ''}",
            "ok": "No problems found", "info": "No problems found"}[res.status]
    rows = []
    for c in sorted(res.checks, key=lambda c: {"fail": 0, "warn": 1, "info": 2, "ok": 3}[c.status]):
        b, f = COLOURS[c.status]
        rows.append(f'<div style="{ROW}"><div style="flex:0 0 80px"><span style="background:{b};color:{f};font-weight:700;'
                    f'font-size:12px;padding:2px 8px;border-radius:99px">{STATUS_TEXT[c.status]}</span></div>'
                    f'<div><b>{html.escape(c.title)}</b><br><span style="font-size:13px;opacity:.85">'
                    f'{html.escape(c.summary)}</span></div></div>')
    trunc = (f'<p style="font-size:13px">Only the first {MAX_IMAGES} of {res.params["total_found"]} images were audited '
             f'online. Install the package to audit everything.</p>') if res.params.get("truncated") else ""
    return (f'<div style="background:{bg};color:{fg};padding:12px 14px;border-radius:10px;font-weight:700;font-size:17px">'
            f'{head}</div><p style="font-size:13px;margin:8px 2px">{res.n_images} image files, {res.n_readable} readable, '
            f'{html.escape(res.layout)}, {res.elapsed:.1f} s</p>{trunc}'
            f'<div>{"".join(rows)}</div>')


def _finish(res, work: Path, display_name: str):
    res.root = display_name
    out = work / "results"
    paths = res.write(out)
    rows = clean_manifest(res)
    write_manifest(rows, out / "clean_manifest.csv")
    s = summarize(rows)
    bundle = work / "datasetdoctor_results.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p, p.name)
    report = paths["report"].read_text(encoding="utf-8")
    frame = (f'<iframe title="DatasetDoctor report" sandbox="" srcdoc="{html.escape(report, quote=True)}" '
             'style="width:100%;height:1200px;border:1px solid #e4e7eb;border-radius:10px;background:#fff"></iframe>')
    note = (f"<p style='font-size:13px'>The clean manifest keeps {s['kept']} of {s['total']} images "
            f"(drops {s['dropped']}: unreadable files, leaked test copies and identical copies; {s['review']} to review). "
            "Your files are not changed; train from the rows whose action is not <code>drop</code>.</p>")
    return _scorecard(res) + note, frame, [str(paths["report"]), str(bundle), str(out / "clean_manifest.csv"),
                                           str(paths["card"])]


def run_upload(zip_file, manifest_file, threshold, rotations, progress=gr.Progress()):
    if zip_file is None:
        raise gr.Error("Upload a .zip of your dataset first, or click 'Try the demo dataset'.")
    work = Path(tempfile.mkdtemp(prefix="dd_"))
    data = work / "data"
    data.mkdir()
    try:
        progress(0, desc="Unzipping")
        safe_extract(zip_file, data)
        manifest, root = None, data
        if manifest_file is not None:
            inner = _single_child_dir(data)
            options = [r for r in dict.fromkeys([inner, data])]
            root = min(options, key=lambda r: len(scan_manifest(manifest_file, r).missing))
            manifest = manifest_file
        res = audit(root, manifest=manifest, near_threshold=threshold, rotations=rotations, workers=WORKERS,
                    max_images=MAX_IMAGES, progress=lambda d, t: progress(d / t, desc=f"Analysing images {d}/{t}"))
        if res.n_images == 0:
            raise gr.Error("No images were found in the zip. Supported: jpg, png, bmp, tif, webp, gif.")
        return _finish(res, work, Path(zip_file).name)
    finally:
        shutil.rmtree(data, ignore_errors=True)   # uploaded images are deleted as soon as the audit is done


def run_demo(threshold, rotations, progress=gr.Progress()):
    work = Path(tempfile.mkdtemp(prefix="dd_demo_"))
    root = work / "coins-demo"
    try:
        progress(0, desc="Creating the demo dataset")
        make_demo_dataset(root)
        (root / "truth.json").unlink()
        res = audit(root, near_threshold=threshold, rotations=rotations, workers=WORKERS,
                    progress=lambda d, t: progress(d / t, desc=f"Analysing images {d}/{t}"))
        return _finish(res, work, "Demo: synthetic coin images with planted problems")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def demo_zip():
    path = Path(tempfile.mkdtemp(prefix="dd_zip_")) / "coins-demo.zip"
    path.write_bytes(demo_zip_bytes())
    return str(path)


INTRO = f"""
# 🩺 DatasetDoctor
**Audit an image dataset before you train on it or publish it.** DatasetDoctor finds test images that also appear
in the training set (even resized, recompressed, rotated or mirrored), duplicates, images filed under two classes,
broken files, class imbalance, failed captures, labels that can be guessed from file properties alone, and GPS
locations hidden in photo metadata. You get a report, a dataset card for your paper and a clean manifest.

[Source code and Python package](https://github.com/Ariful21m/DatasetDoctor) · version {__version__} ·
by [Ariful Islam](https://ariful21m.github.io)
"""

HOWTO = """
**How to prepare the zip.** Put the images in one of these layouts and zip the top folder:

- `my_dataset/train/<class>/…`, `my_dataset/val/<class>/…`, `my_dataset/test/<class>/…`
  (`valid`, `validation`, `testing` also work)
- `my_dataset/<class>/…` when there is no split (the leakage check is then skipped)
- any layout plus a CSV manifest with `path`, `label` and `split` columns, paths relative to the dataset folder

Up to 4,000 images are audited online. For larger datasets, run the Python package on your own computer.
"""

FOOTER = """
**Privacy.** Uploaded images are deleted as soon as the audit finishes, and results are removed from the server
within two hours. Thumbnails of flagged images are embedded in your report, so treat the report like the data.
For confidential data, install the package and run it offline: `pip install git+https://github.com/Ariful21m/DatasetDoctor`.

**Method.** Exact copies by file hash and decoded-pixel hash. Near-duplicates by correlation of high-pass 32×32
thumbnails under all 8 rotations and reflections, each candidate confirmed at up to 64×64 so that different objects
of the same design are not merged. Shortcut risk: a random forest trained only on width, height, colour mode and
format, compared with shuffled labels. Not detected: copies that were cropped, shifted or rotated by small angles.
"""

with gr.Blocks(title="DatasetDoctor: image dataset audit", delete_cache=(3600, 7200)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=2, min_width=320):
            f_zip = gr.File(label="Dataset (.zip)", file_types=[".zip"])
            f_manifest = gr.File(label="Optional: manifest CSV (path, label, split)", file_types=[".csv"])
            with gr.Accordion("Options", open=False):
                thr = gr.Slider(0.90, 0.99, value=0.95, step=0.01, label="Near-duplicate threshold",
                                info="Correlation needed to call two images copies. Lower finds more, with more false alarms.")
                rot = gr.Checkbox(value=True, label="Also find rotated and mirrored copies")
            with gr.Row():
                b_run = gr.Button("Audit my dataset", variant="primary")
                b_demo = gr.Button("Try the demo dataset")
            gr.Markdown(HOWTO)
            b_zip = gr.Button("Download the demo dataset (.zip) to see the layout", size="sm")
            f_demo = gr.File(label="Demo dataset", interactive=False)
        with gr.Column(scale=3, min_width=360):
            verdict = gr.HTML("<p style='opacity:.7'>Results appear here.</p>")
            files = gr.File(label="Download: report, all results (zip), clean manifest, dataset card", file_count="multiple",
                            interactive=False)
    report = gr.HTML()
    gr.Markdown(FOOTER)

    b_run.click(run_upload, [f_zip, f_manifest, thr, rot], [verdict, report, files])
    b_demo.click(run_demo, [thr, rot], [verdict, report, files])
    b_zip.click(demo_zip, None, f_demo)

THEME = gr.themes.Default(primary_hue="slate", secondary_hue="blue", neutral_hue="slate")

if __name__ == "__main__":
    demo.launch(theme=THEME)
