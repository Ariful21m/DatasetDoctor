"""Self-contained HTML report and a markdown dataset card."""
from __future__ import annotations

import base64
import html
import io
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from . import __version__  # noqa: E402
from .scan import SPLIT_ORDER  # noqa: E402

STATUS_TEXT = {"ok": "OK", "warn": "Warning", "fail": "Problem", "info": "Info"}
PALETTE = ["#3d6b8e", "#c9824a", "#5a9e78", "#a45c7b", "#7a72b8", "#b89a3c", "#4a9aa6", "#8c6d5a"]
MAX_ROWS = 60
MAX_THUMBS = 24
e = html.escape


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def thumbnail(abspath: str, size: int = 120) -> str:
    try:
        with Image.open(abspath) as im:
            im.load()
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _img(rec: dict, caption: str = "") -> str:
    src = thumbnail(rec["abspath"])
    pic = f'<img src="{src}" alt="">' if src else '<div class="noimg">cannot open</div>'
    cap = caption or f"{rec['split'] + ' · ' if rec['split'] else ''}{rec['label']}"
    return f'<figure>{pic}<figcaption><b>{e(cap)}</b><br><span>{e(rec["path"])}</span></figcaption></figure>'


def _table(rows: list[dict], limit: int = MAX_ROWS) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
    head = "".join(f"<th>{e(str(c))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{e(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows[:limit])
    more = f'<p class="muted">Showing {limit} of {len(rows)} rows. All rows are in the CSV and JSON files.</p>' \
        if len(rows) > limit else ""
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{more}'


def _counts_chart(res) -> str:
    bal = res.check("balance").data
    labels, splits, counts = bal.get("labels", []), bal.get("splits", []), bal.get("counts", {})
    if not labels:
        return ""
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * len(labels) + 2.5), 3.2))
    bottom = np.zeros(len(labels))
    colours = {"train": "#3d6b8e", "val": "#c9824a", "test": "#5a9e78", "": "#3d6b8e"}
    for k, s in enumerate(splits):
        vals = np.array([counts[lab][s] for lab in labels], float)
        ax.bar(range(len(labels)), vals, bottom=bottom, label=s or "images", color=colours.get(s, PALETTE[k % 8]))
        bottom += vals
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center")
    ax.set_ylabel("images")
    ax.spines[["top", "right"]].set_visible(False)
    if len(splits) > 1:
        ax.legend(frameon=False, ncol=len(splits))
    ax.set_title("Images per class and split", fontsize=11)
    return _png(fig)


def _size_chart(res) -> str:
    ok = [r for r in res.records if not r.get("error")]
    if not ok:
        return ""
    labels = sorted({r["label"] for r in ok})
    fig, ax = plt.subplots(figsize=(5, 3.2))
    rng = np.random.default_rng(0)
    for k, lab in enumerate(labels):
        rs = [r for r in ok if r["label"] == lab]
        w = np.array([r["width"] for r in rs], float)
        h = np.array([r["height"] for r in rs], float)
        j = 1 + rng.uniform(-0.015, 0.015, size=(2, len(rs)))   # jitter so identical sizes stay visible
        ax.scatter(w * j[0], h * j[1], s=14, alpha=0.6, color=PALETTE[k % 8], label=lab or "images", edgecolors="none")
    ax.set_xlabel("width (px)")
    ax.set_ylabel("height (px)")
    ax.spines[["top", "right"]].set_visible(False)
    if 1 < len(labels) <= 8:
        ax.legend(frameon=False, fontsize=8, markerscale=1.5)
    ax.set_title("Image sizes by class", fontsize=11)
    return _png(fig)


def _visuals(res, key: str) -> str:
    """Thumbnail evidence for checks where seeing the images matters."""
    recs = res.records
    by_path = {r["path"]: r for r in recs}
    blocks = []
    if key == "leakage":
        for row in res.check("leakage").rows[:MAX_THUMBS // 2]:
            a, b = by_path[row["image_a"]], by_path[row["image_b"]]
            blocks.append(f'<div class="pair">{_img(a)}{_img(b)}<p>{e(row["match"])}</p></div>')
    elif key == "label_conflicts":
        for g in res.groups:
            labels = {recs[i]["label"] for i in g["members"]}
            if len(labels) > 1:
                blocks.append('<div class="pair">' + "".join(_img(recs[i]) for i in g["members"][:4]) +
                              f'<p>group {g["id"]}: {e(", ".join(sorted(labels)))}</p></div>')
        blocks = blocks[:MAX_THUMBS // 2]
    elif key == "duplicates":
        for row in res.check("duplicates").rows[:MAX_THUMBS // 2]:
            blocks.append(f'<div class="pair">{_img(by_path[row["kept"]], "kept")}{_img(by_path[row["copy"]], "copy")}'
                          f'<p>{e(row["match"])}</p></div>')
    elif key == "quality":
        figs = [_img(by_path[row["image"]], row["problem"]) for row in res.check("quality").rows[:MAX_THUMBS]]
        return f'<div class="thumbs">{"".join(figs)}</div>' if figs else ""
    return f'<div class="pairs">{"".join(blocks)}</div>' if blocks else ""


def _shortcut_extra(c) -> str:
    d = c.data
    if "balanced_accuracy" not in d:
        return ""
    imp = d.get("importances", {})
    imp_txt = ", ".join(f"{k} ({v:.2f})" for k, v in imp.items() if v > 0.01)
    return (f'<div class="kpis"><div><b>{d["balanced_accuracy"]:.0%}</b><span>balanced accuracy from file properties</span></div>'
            f'<div><b>{d["null_mean"]:.0%}</b><span>with shuffled labels (chance)</span></div>'
            f'<div><b>{d["chance"]:.0%}</b><span>1 / number of classes</span></div></div>'
            + (f'<p class="muted">Most informative properties: {e(imp_txt)}. Random forest, {d["folds"]}-fold '
               f'stratified cross-validation; chance level from 5 label permutations.</p>' if imp_txt else ""))


CSS = """
body{font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1f2933;max-width:1080px;margin:0 auto;padding:28px 18px;background:#fff}
h1{font-size:27px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 8px;border-bottom:1px solid #e4e7eb;padding-bottom:6px}
h3{font-size:15px;margin:14px 0 4px}.muted{color:#616e7c;font-size:13px}a{color:#3d6b8e}
.verdict{padding:14px 16px;border-radius:10px;margin:16px 0;font-weight:600;border-left:5px solid}
.verdict.fail{background:#fdecee;border-color:#c2410c}.verdict.warn{background:#fff6e5;border-color:#d99a00}.verdict.ok,.verdict.info{background:#eef7f0;border-color:#2f9e5b}
.chip{display:inline-block;min-width:68px;text-align:center;font-size:12px;font-weight:700;padding:2px 8px;border-radius:99px}
.chip.ok{background:#e3f4e8;color:#24774a}.chip.warn{background:#fff1d1;color:#8a5a00}.chip.fail{background:#fde2e1;color:#b42318}.chip.info{background:#eef1f4;color:#52606d}
.score{width:100%;border-collapse:collapse}.score td{padding:9px 8px;border-bottom:1px solid #eef1f4;vertical-align:top}.score td:first-child{width:90px}
.score a{font-weight:600;text-decoration:none;color:#1f2933}.score a:hover{text-decoration:underline}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{border-bottom:1px solid #e4e7eb;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f5f7fa;font-size:12px}.scroll{overflow-x:auto}
.box{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:10px 0}.box div{background:#f7f9fb;border-radius:8px;padding:10px 12px;font-size:14px}
.box b{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#616e7c;margin-bottom:2px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:10px 0}.kpis div{flex:1 1 150px;background:#f7f9fb;border-radius:8px;padding:10px 12px}
.kpis b{display:block;font-size:24px}.kpis span{font-size:12px;color:#616e7c}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}.grid img{max-width:100%}
.pairs{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px;margin:10px 0}
.pair{border:1px solid #e4e7eb;border-radius:10px;padding:10px;display:flex;flex-wrap:wrap;gap:8px}.pair p{flex-basis:100%;margin:2px 0 0;font-size:12px;color:#616e7c}
.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin:10px 0}
figure{margin:0;flex:1 1 120px;font-size:11px;min-width:0}figure img,.noimg{width:120px;height:120px;object-fit:contain;background:#f5f7fa;border-radius:6px;display:block}
.noimg{display:grid;place-items:center;color:#b42318}figcaption{word-break:break-all;margin-top:3px;color:#52606d}figcaption b{color:#1f2933;word-break:normal}
footer{margin-top:36px;color:#7b8794;font-size:12px;border-top:1px solid #e4e7eb;padding-top:10px}
@media (max-width:640px){.box{grid-template-columns:1fr}}
"""


def html_report(res, title: str | None = None) -> str:
    ok_recs = [r for r in res.records if not r.get("error")]
    splits = Counter(r["split"] for r in res.records)
    labels = sorted({r["label"] for r in res.records if r["label"]})
    worst = res.status
    n_fail = sum(c.status == "fail" for c in res.checks)
    n_warn = sum(c.status == "warn" for c in res.checks)
    verdict = {"fail": f"{n_fail} serious problem{'s' if n_fail != 1 else ''} and {n_warn} warning{'s' if n_warn != 1 else ''}. "
                       "Fix the problems before training or publishing results on this dataset.",
               "warn": f"No serious problems, {n_warn} warning{'s' if n_warn != 1 else ''} to review.",
               "ok": "No problems found.", "info": "No problems found."}[worst]
    score = "".join(f'<tr><td><span class="chip {c.status}">{STATUS_TEXT[c.status]}</span></td>'
                    f'<td><a href="#{c.key}">{e(c.title)}</a><br><span class="muted">{e(c.summary)}</span></td></tr>'
                    for c in sorted(res.checks, key=lambda c: {"fail": 0, "warn": 1, "info": 2, "ok": 3}[c.status]))
    split_txt = " · ".join(f"{s or 'no split'}: {n}" for s, n in sorted(splits.items(), key=lambda kv: SPLIT_ORDER.get(kv[0], 9)))
    charts = [c for c in (_counts_chart(res), _size_chart(res)) if c]
    sections = []
    for c in res.checks:
        extra = _shortcut_extra(c) if c.key == "shortcut" else ""
        sections.append(
            f'<section id="{c.key}"><h2><span class="chip {c.status}">{STATUS_TEXT[c.status]}</span> {e(c.title)}</h2>'
            f'<p>{e(c.summary)}</p>{extra}'
            f'<div class="box"><div><b>Why it matters</b>{e(c.why)}</div><div><b>How to fix</b>{e(c.fix)}</div></div>'
            f'{_visuals(res, c.key)}{_table(c.rows)}</section>')
    trunc = (f'<p class="verdict warn">Only the first {res.params["max_images"]} of {res.params["total_found"]} images '
             f'were audited.</p>') if res.params.get("truncated") else ""
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title or 'Dataset audit')}: DatasetDoctor</title>
<style>{CSS}</style></head><body>
<h1>{e(title or 'Dataset audit report')}</h1>
<p class="muted">{e(res.root)} · {e(res.layout)} · generated {when} by DatasetDoctor {__version__}</p>
<div class="verdict {worst}">{e(verdict)}</div>{trunc}
<div class="kpis"><div><b>{res.n_images}</b><span>image files</span></div><div><b>{len(ok_recs)}</b><span>readable</span></div>
<div><b>{len(labels)}</b><span>classes</span></div><div><b>{len(res.groups)}</b><span>duplicate groups</span></div></div>
<p class="muted">{e(split_txt)}{' · classes: ' + e(', '.join(labels[:30])) if labels else ''}</p>
<h2>Summary</h2><table class="score">{score}</table>
{'<h2>Overview</h2><div class="grid">' + ''.join(f'<img src="{c}" alt="chart">' for c in charts) + '</div>' if charts else ''}
{''.join(sections)}
<footer>DatasetDoctor {__version__} · near-duplicate threshold r ≥ {res.params['near_threshold']} on high-pass thumbnails ·
rotations and mirroring {'checked' if res.params['rotations'] else 'not checked'} · {res.elapsed:.1f} s ·
https://github.com/Ariful21m/DatasetDoctor</footer></body></html>"""


def dataset_card(res) -> str:
    ok = [r for r in res.records if not r.get("error")]
    bal = res.check("balance").data
    labels, splits, counts = bal.get("labels", []), bal.get("splits", []), bal.get("counts", {})
    props = res.check("properties").data
    lines = [f"# Dataset card: {Path(res.root).name}", "",
             f"Generated by DatasetDoctor {__version__}. Check the numbers and add what software cannot know "
             "(collection method, licence, annotators).", "",
             "| Item | Value |", "|---|---|",
             f"| Image files | {res.n_images} ({len(ok)} readable) |",
             f"| Classes | {len(labels)}{': ' + ', '.join(labels) if labels else ''} |"]
    if splits and any(splits):
        lines.append("| Splits | " + ", ".join(f"{s or 'none'} {sum(1 for r in ok if r['split'] == s)}" for s in splits) + " |")
    if props.get("formats"):
        lines.append("| File formats | " + ", ".join(f"{k} ({v})" for k, v in props["formats"].items()) + " |")
        lines.append("| Colour modes | " + ", ".join(f"{k} ({v})" for k, v in props["modes"].items()) + " |")
        lines.append(f"| Image width (min / median / max) | {' / '.join(map(str, props['width']))} px |")
        lines.append(f"| Image height (min / median / max) | {' / '.join(map(str, props['height']))} px |")
    if labels:
        lines += ["", "## Images per class", "", "| Class | " + " | ".join(s or "images" for s in splits) + " | Total |",
                  "|---|" + "---|" * (len(splits) + 1)]
        for lab in labels:
            row = [counts[lab][s] for s in splits]
            lines.append(f"| {lab} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    lines += ["", "## Quality audit", "", "| Check | Result | Details |", "|---|---|---|"]
    for c in res.checks:
        lines.append(f"| {c.title} | {STATUS_TEXT[c.status]} | {c.summary.replace('|', '/')} |")
    lines += ["", "Duplicates were detected from file hashes, decoded-pixel hashes, and the correlation of high-pass "
              f"32×32 thumbnails (r ≥ {res.params['near_threshold']}"
              f"{', including rotated and mirrored copies' if res.params['rotations'] else ''}).", ""]
    return "\n".join(lines)
