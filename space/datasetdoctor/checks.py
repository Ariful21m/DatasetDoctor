"""The dataset checks. Each returns a Check with a status, a plain-language summary and table rows."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .analyze import TRANSFORMS, dihedral, extension_matches, verification_descriptor
from .scan import SPLIT_ORDER

STATUS_RANK = {"fail": 0, "warn": 1, "info": 2, "ok": 3}


@dataclass
class Check:
    key: str
    title: str
    status: str            # ok | warn | fail | info
    summary: str
    why: str = ""
    fix: str = ""
    rows: list = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"key": self.key, "title": self.title, "status": self.status, "summary": self.summary,
                "why": self.why, "fix": self.fix, "rows": self.rows, "data": self.data}


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _v(n: int, singular: str, plural: str) -> str:
    return singular if n == 1 else plural


def _sentence(parts: list[str]) -> str:
    s = "; ".join(parts)
    return s[:1].upper() + s[1:] + "."


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


TRANSFORM_LABEL = {"identity": "same orientation", "rot90": "rotated 90°", "rot270": "rotated 90°",
                   "rot180": "rotated 180°", "flip_lr": "mirrored", "flip_ud": "mirrored",
                   "transpose": "mirrored and rotated", "anti_transpose": "mirrored and rotated"}


# ---------------------------------------------------------------------------------------- duplicates
def find_duplicate_pairs(records: list[dict], descriptors: list, threshold: float = 0.95,
                         rotations: bool = True, block: int = 512) -> list[dict]:
    """Exact (same bytes), pixel (same decoded pixels) and near-duplicate (detail correlation) pairs."""
    pairs: dict[tuple[int, int], dict] = {}

    def add(a, b, kind, score, transform="identity"):
        key = (min(a, b), max(a, b))
        old = pairs.get(key)
        rank = {"exact": 0, "pixel": 1, "near": 2}
        if old is None or rank[kind] < rank[old["kind"]] or (kind == old["kind"] and score > old["score"]):
            pairs[key] = {"a": key[0], "b": key[1], "kind": kind, "score": round(float(score), 4), "transform": transform}

    for field_name, kind in (("md5", "exact"), ("pixel_md5", "pixel")):
        buckets = defaultdict(list)
        for i, r in enumerate(records):
            if r.get(field_name) and r.get("size_bytes", 0) > 0:
                buckets[r[field_name]].append(i)
        for idx in buckets.values():
            for j in idx[1:]:
                if kind == "pixel" and records[idx[0]]["md5"] == records[j]["md5"]:
                    continue
                add(idx[0], j, kind, 1.0)

    # Near-duplicates, in two stages. Stage 1 compares 32x32 high-pass thumbnails of every pair (fast matrix
    # product, all 8 rotations/mirrorings). Stage 2 re-reads each candidate pair and confirms it at up to 64x64,
    # where different objects of the same design stop matching. The stage-2 size follows the smaller image, so
    # heavily downsized copies are still confirmed.
    candidates: dict[tuple[int, int], tuple[float, int]] = {}
    ok = [i for i, d in enumerate(descriptors) if d is not None]
    if len(ok) > 1:
        X = np.stack([descriptors[i].reshape(-1) for i in ok]).astype(np.float32)
        m = len(ok)
        ks = range(8) if rotations else range(1)
        for k in ks:
            Xk = X if k == 0 else np.stack([dihedral(descriptors[i], k).reshape(-1) for i in ok]).astype(np.float32)
            for s in range(0, m, block):
                C = X[s:s + block] @ Xk.T
                rows, cols = np.nonzero(C >= threshold)
                for r_, c_ in zip(rows, cols):
                    a, b = s + r_, c_
                    if a == b or (k == 0 and b < a):
                        continue
                    ia, ib = ok[a], ok[b]
                    if records[ia]["md5"] == records[ib]["md5"] or records[ia]["pixel_md5"] == records[ib]["pixel_md5"]:
                        continue
                    key = (ia, ib)   # C[a, b] compares image a with transform k applied to image b
                    if key not in candidates or C[r_, c_] > candidates[key][0]:
                        candidates[key] = (float(C[r_, c_]), k)
    cache: dict[tuple[int, int], np.ndarray | None] = {}

    def vdesc(i: int, n: int):
        if (i, n) not in cache:
            cache[(i, n)] = verification_descriptor(records[i]["abspath"], n) if records[i].get("abspath") else None
        return cache[(i, n)]

    for (ia, ib), (coarse, k) in candidates.items():
        side = min(records[ia]["width"], records[ia]["height"], records[ib]["width"], records[ib]["height"])
        n = int(np.clip(side, 32, 64))
        da, db = vdesc(ia, n), vdesc(ib, n)
        if da is None or db is None:
            fine = coarse
        else:
            fine = max(float((da * dihedral(db, kk)).sum()) for kk in {k, *range(8 if rotations else 1)})
        if fine >= threshold:
            add(ia, ib, "near", fine, TRANSFORMS[k])
    return sorted(pairs.values(), key=lambda p: (p["a"], p["b"]))


def build_groups(n: int, pairs: list[dict], records: list[dict]) -> list[dict]:
    uf = UnionFind(n)
    for p in pairs:
        uf.union(p["a"], p["b"])
    members = defaultdict(list)
    kinds_by_root = defaultdict(set)
    for p in pairs:
        kinds_by_root[uf.find(p["a"])].add(p["kind"])
        members[uf.find(p["a"])]
    for i in range(n):
        root = uf.find(i)
        if root in members:
            members[root].append(i)
    groups = []
    for gid, (root, idx) in enumerate(sorted(members.items(), key=lambda kv: min(kv[1]))):
        idx = sorted(set(idx))
        kinds = sorted(kinds_by_root[root])
        groups.append({
            "id": gid + 1, "members": idx,
            "splits": sorted({records[i]["split"] for i in idx}, key=lambda s: SPLIT_ORDER.get(s, 9)),
            "labels": sorted({records[i]["label"] for i in idx}),
            "kinds": kinds,
        })
        for i in idx:
            records[i]["group"] = gid + 1
    return groups


def check_leakage(records, pairs, groups) -> Check:
    splits_present = {r["split"] for r in records if r["split"]}
    eval_splits = [s for s in ("val", "test") if s in splits_present] + \
        sorted(s for s in splits_present if s not in ("train", "val", "test", "(outside splits)"))
    title = "Train/test leakage"
    why = ("When the same image, or a resized, recompressed, recoloured, rotated or mirrored copy of it, is in both the "
           "training and the test set, the model is tested on images it has already seen. Accuracy is inflated, and "
           "published results do not hold on new data. Augmented copies saved to disk are a common cause.")
    fix = ("Remove the leaked copies from the evaluation split, or re-split the data so each duplicate group stays in one "
           "split: `datasetdoctor fix <folder> --out clean_manifest.csv` does either. Report the number of removed "
           "images in your paper.")
    if len(splits_present - {"(outside splits)"}) < 2:
        return Check("leakage", title, "info", "The dataset has no train/validation/test split, so there is nothing "
                     "to leak between. If you split it later, keep duplicate groups together (`datasetdoctor fix "
                     "--make-split`).", why, fix)
    by_group = {g["id"]: g for g in groups}
    leaked = defaultdict(list)    # split -> record indices whose group reaches an earlier split
    for i, r in enumerate(records):
        g = by_group.get(r.get("group"))
        if not g or r["split"] not in eval_splits:
            continue
        others = {records[j]["split"] for j in g["members"] if j != i}
        if "train" in others:
            leaked[r["split"]].append((i, "train"))
        elif r["split"] == "test" and "val" in others:
            leaked[r["split"]].append((i, "val"))
    rows = []
    for p in pairs:
        a, b = records[p["a"]], records[p["b"]]
        if a["split"] != b["split"] and a["split"] and b["split"]:
            if SPLIT_ORDER.get(a["split"], 9) > SPLIT_ORDER.get(b["split"], 9):
                a, b = b, a
            rows.append({"image_a": a["path"], "split_a": a["split"], "image_b": b["path"], "split_b": b["split"],
                         "match": _match_text(p), "score": p["score"]})
    sizes = Counter(r["split"] for r in records if not r.get("error"))
    data = {"leaked": {s: len(v) for s, v in leaked.items()},
            "leaked_fraction": {s: round(len(v) / max(1, sizes[s]), 4) for s, v in leaked.items()},
            "from_train": {s: sum(1 for _, src in v if src == "train") for s, v in leaked.items()},
            "from_val": {s: sum(1 for _, src in v if src == "val") for s, v in leaked.items()}}
    for s, v in leaked.items():
        for i, src in v:
            records[i].setdefault("flags", []).append(f"leak:{src}->{s}")
    if not rows:
        return Check("leakage", title, "ok", "No image in the validation or test split has a copy in an earlier split.",
                     why, fix, rows, data)
    parts = [f"{len(v)} of {sizes[s]} {s} images ({100 * len(v) / max(1, sizes[s]):.1f}%) also appear in "
             f"{'train' if all(src == 'train' for _, src in v) else 'train or val'}" for s, v in leaked.items()]
    return Check("leakage", title, "fail", "; ".join(parts) + ". Reported accuracy on these splits is inflated.",
                 why, fix, rows, data)


def _match_text(p: dict) -> str:
    if p["kind"] == "exact":
        return "identical file"
    if p["kind"] == "pixel":
        return "identical pixels, different file"
    t = TRANSFORM_LABEL.get(p["transform"], p["transform"])
    return f"near-duplicate ({t}, r = {p['score']:.4f})"


def check_duplicates(records, pairs, groups) -> Check:
    rows, redundant = [], 0
    for g in groups:
        by_split = defaultdict(list)
        for i in g["members"]:
            by_split[records[i]["split"]].append(i)
        for split, idx in by_split.items():
            if len(idx) < 2:
                continue
            labels = {records[i]["label"] for i in idx}
            if len(labels) > 1:
                continue  # reported as a label conflict
            redundant += len(idx) - 1
            keep = idx[0]
            for j in idx[1:]:
                p = next((p for p in pairs if {p["a"], p["b"]} == {keep, j}), None) or \
                    next((p for p in pairs if j in (p["a"], p["b"])), None)
                rows.append({"kept": records[keep]["path"], "copy": records[j]["path"], "split": split or "(no split)",
                             "match": _match_text(p) if p else "same group"})
                records[j].setdefault("flags", []).append("duplicate")
    title = "Duplicates within a split"
    why = ("Copies inside the training set give some images extra weight and make the dataset look bigger than it is. "
           "Copies inside the test set count the same answer twice.")
    fix = "Delete the extra copies (the clean manifest from `datasetdoctor fix` drops exact copies and keeps one of each group)."
    if not redundant:
        return Check("duplicates", title, "ok", "No duplicate images inside any split.", why, fix)
    n_ok = sum(1 for r in records if not r.get("error"))
    return Check("duplicates", title, "warn",
                 f"{_plural(redundant, 'image')} ({100 * redundant / max(1, n_ok):.1f}%) "
                 f"{_v(redundant, 'is a copy', 'are copies')} of another image in the same split and class.",
                 why, fix, rows, {"redundant": redundant})


def check_label_conflicts(records, pairs, groups) -> Check:
    rows = []
    for g in groups:
        labels = {records[i]["label"] for i in g["members"]}
        if len(labels) > 1 and all(labels):
            rows.append({"group": g["id"], "labels": ", ".join(sorted(labels)),
                         "images": " | ".join(f"{records[i]['path']} [{records[i]['label']}]" for i in g["members"])})
            for i in g["members"]:
                records[i].setdefault("flags", []).append("label-conflict")
    title = "Label conflicts"
    why = ("The same image filed under two classes is a labelling error. The model is trained to give two answers for "
           "one input, and the test score punishes it whichever it picks.")
    fix = "Look at each group, decide the correct class with a domain expert, and remove the wrong copy."
    if not rows:
        return Check("label_conflicts", title, "ok", "No image appears under more than one class.", why, fix)
    return Check("label_conflicts", title, "fail",
                 f"{_plural(len(rows), 'group')} of identical or near-identical images "
                 f"{_v(len(rows), 'carries', 'carry')} different labels.",
                 why, fix, rows, {"groups": len(rows)})


# ---------------------------------------------------------------------------------------- files
def check_files(records, other_files, missing) -> Check:
    rows = []
    for r in records:
        if r.get("error"):
            rows.append({"image": r["path"], "problem": r["error"], "severity": "unusable"})
        elif not extension_matches(r.get("format"), r["ext"]):
            rows.append({"image": r["path"], "problem": f"extension {r['ext']} but the file is {r['format']}",
                         "severity": "misnamed"})
            r.setdefault("flags", []).append("extension-mismatch")
        elif r.get("frames", 1) > 1:
            rows.append({"image": r["path"], "problem": f"{r['frames']} frames (only the first is used)", "severity": "note"})
    for m in missing:
        rows.append({"image": m, "problem": "listed in the manifest but the file does not exist", "severity": "missing"})
    bad = sum(1 for x in rows if x["severity"] in ("unusable", "missing"))
    mis = sum(1 for x in rows if x["severity"] == "misnamed")
    title = "Unreadable and misnamed files"
    why = ("Corrupt, truncated or empty files crash training scripts or are silently skipped, so the real dataset size "
           "differs from the reported one. A wrong extension breaks tools that trust the file name.")
    fix = "Re-download or re-export broken files, or remove them and report the final count. Rename misnamed files."
    other = f" {_plural(len(other_files), 'non-image file')} ignored." if other_files else ""
    data = {"unusable": bad, "misnamed": mis, "other_files": other_files[:200]}
    if bad:
        return Check("files", title, "fail", f"{_plural(bad, 'file')} cannot be used"
                     + (f" and {mis} {_v(mis, 'has', 'have')} the wrong extension" if mis else "") + "." + other,
                     why, fix, rows, data)
    if mis:
        return Check("files", title, "warn", f"{_plural(mis, 'file')} {_v(mis, 'has', 'have')} the wrong extension."
                     + other, why, fix, rows, data)
    return Check("files", title, "ok", "Every image opens and decodes completely." + other, why, fix, rows, data)


# ---------------------------------------------------------------------------------------- balance
def check_balance(records) -> Check:
    ok = [r for r in records if not r.get("error")]
    title = "Class balance and split coverage"
    why = ("Rare classes get too few examples to learn from and too few test images for a stable per-class score. "
           "A class missing from the test set cannot be evaluated at all, and different class mixes between splits "
           "make validation scores misleading.")
    fix = ("Report per-class metrics (balanced accuracy, macro F1) instead of plain accuracy, collect more data for "
           "rare classes or use class weights, and use stratified splits (`datasetdoctor fix --make-split`).")
    labels = sorted({r["label"] for r in ok if r["label"]})
    splits = sorted({r["split"] for r in ok}, key=lambda s: SPLIT_ORDER.get(s, 9))
    counts = {lab: {s: 0 for s in splits} for lab in labels}
    for r in ok:
        if r["label"]:
            counts[r["label"]][r["split"]] += 1
    data = {"counts": counts, "labels": labels, "splits": splits}
    if len(labels) < 2:
        return Check("balance", title, "info", "No class labels were found (fewer than two classes), so balance "
                     "was not checked.", why, fix, [], data)
    rows, problems, warnings = [], [], []
    totals = {lab: sum(c.values()) for lab, c in counts.items()}
    ratio = max(totals.values()) / max(1, min(totals.values()))
    data["imbalance_ratio"] = round(ratio, 2)
    for lab in labels:
        row = {"class": lab}
        row.update({s or "all": counts[lab][s] for s in splits})
        row["total"] = totals[lab]
        row["share"] = f"{100 * totals[lab] / max(1, sum(totals.values())):.1f}%"
        rows.append(row)
    eval_splits = [s for s in splits if s in ("val", "test")]
    for s in eval_splits:
        missing = [lab for lab in labels if counts[lab][s] == 0]
        if missing:
            problems.append(f"no {s} images for {', '.join(missing)}")
        small = [lab for lab in labels if 0 < counts[lab][s] < 5]
        if small:
            warnings.append(f"fewer than 5 {s} images for {', '.join(small)}")
    if "train" in splits:
        tr = np.array([counts[lab]["train"] for lab in labels], float)
        tr = tr / max(1, tr.sum())
        for s in eval_splits:
            ev = np.array([counts[lab][s] for lab in labels], float)
            if ev.sum() == 0:
                continue
            diff = float(np.max(np.abs(ev / ev.sum() - tr))) * 100
            data[f"class_mix_difference_{s}"] = round(diff, 1)
            if diff > 10:
                warnings.append(f"the class mix of {s} differs from train by up to {diff:.0f} percentage points")
    if ratio > 3:
        warnings.append(f"the largest class has {ratio:.1f}× as many images as the smallest")
    summary = f"{len(labels)} classes."
    if problems:
        return Check("balance", title, "fail", summary + " " + _sentence(problems + warnings),
                     why, fix, rows, data)
    if warnings:
        return Check("balance", title, "warn", summary + " " + _sentence(warnings), why, fix, rows, data)
    return Check("balance", title, "ok", summary + f" Largest/smallest class = {ratio:.1f}; every class is present "
                 "in every split.",
                 why, fix, rows, data)


# ---------------------------------------------------------------------------------------- quality
def check_quality(records) -> Check:
    ok = [r for r in records if not r.get("error")]
    rows = []
    if ok:
        blur = np.array([max(r["blur"], 1e-6) for r in ok])
        logb = np.log10(blur)
        med, mad = np.median(logb), np.median(np.abs(logb - np.median(logb))) * 1.4826
        min_side = np.array([min(r["width"], r["height"]) for r in ok])
        med_side = float(np.median(min_side))
        for r, lb in zip(ok, logb):
            probs = []
            if r["std"] < 3:
                probs.append("blank (almost one colour)")
            else:
                if r["mean"] < 30:
                    probs.append(f"very dark (mean {r['mean']:.0f}/255)")
                elif r["mean"] > 230:
                    probs.append(f"very bright (mean {r['mean']:.0f}/255)")
                if r["std"] < 12 and r["mean"] >= 30:
                    probs.append(f"low contrast (std {r['std']:.1f})")
                tiny = min(r["width"], r["height"]) < 32 or min(r["width"], r["height"]) < 0.25 * med_side
                if not tiny and len(ok) >= 20 and mad > 0 and lb < med - 3 * mad and r["blur"] < 0.35 * 10 ** med:
                    probs.append(f"blurry (sharpness {r['blur']:.3f} vs typical {10 ** med:.3f})")
            side = min(r["width"], r["height"])
            if side < 32 or side < 0.25 * med_side:
                probs.append(f"very small ({r['width']}×{r['height']})")
            ar = max(r["width"], r["height"]) / max(1, min(r["width"], r["height"]))
            if ar > 4:
                probs.append(f"extreme aspect ratio ({ar:.1f}:1)")
            if probs:
                rows.append({"image": r["path"], "split": r["split"], "label": r["label"], "problem": "; ".join(probs)})
                r.setdefault("flags", []).append("quality")
    title = "Image quality outliers"
    why = ("Blank, black, washed-out, blurry or tiny images usually come from failed captures or export errors. They add "
           "noise to training, and in a test set they lower scores for reasons unrelated to the task.")
    fix = "Look at the flagged images. Remove failed captures; keep genuinely hard but valid cases and say so in the paper."
    if not rows:
        return Check("quality", title, "ok", "No blank, very dark or bright, low-contrast, blurry or tiny images.", why, fix)
    return Check("quality", title, "warn", f"{_plural(len(rows), 'image')} {_v(len(rows), 'looks', 'look')} "
                 "like failed or unusual captures.",
                 why, fix, rows, {"flagged": len(rows)})


def check_properties(records) -> Check:
    ok = [r for r in records if not r.get("error")]
    title = "Image properties"
    why = ("Mixed colour modes or very different resolutions mean the images were captured or exported in different "
           "ways. Preprocessing must handle every case, and if the differences follow the classes they become a shortcut.")
    fix = "Convert all images to one colour mode and document the original resolutions in the dataset description."
    if not ok:
        return Check("properties", title, "info", "No readable images.", why, fix)
    modes = Counter(r["mode"] for r in ok)
    formats = Counter(r["format"] for r in ok)
    sizes = Counter(f"{r['width']}×{r['height']}" for r in ok)
    w = np.array([r["width"] for r in ok])
    h = np.array([r["height"] for r in ok])
    data = {"modes": dict(modes), "formats": dict(formats), "distinct_sizes": len(sizes),
            "top_sizes": sizes.most_common(8), "width": [int(w.min()), int(np.median(w)), int(w.max())],
            "height": [int(h.min()), int(np.median(h)), int(h.max())]}
    rows = [{"property": "colour modes", "values": ", ".join(f"{k}: {v}" for k, v in modes.most_common())},
            {"property": "formats", "values": ", ".join(f"{k}: {v}" for k, v in formats.most_common())},
            {"property": "sizes", "values": f"{len(sizes)} distinct; most common " +
             ", ".join(f"{k} ({v})" for k, v in sizes.most_common(4))},
            {"property": "width (min / median / max)", "values": " / ".join(map(str, data["width"]))},
            {"property": "height (min / median / max)", "values": " / ".join(map(str, data["height"]))}]
    colourish = {"RGB", "RGBA", "P", "CMYK", "YCbCr"}
    grayish = {"L", "LA", "1", "I;16", "I", "F"}
    has_c = any(m in colourish for m in modes)
    has_g = any(m in grayish for m in modes)
    if has_c and has_g:
        minority = min(sum(v for k, v in modes.items() if k in colourish), sum(v for k, v in modes.items() if k in grayish))
        return Check("properties", title, "warn", f"Colour and grayscale images are mixed ({minority} in the minority "
                     f"mode). {len(sizes)} distinct image sizes.", why, fix, rows, data)
    return Check("properties", title, "info", f"{len(sizes)} distinct image sizes; modes: "
                 f"{', '.join(modes)}; formats: {', '.join(str(f) for f in formats)}.", why, fix, rows, data)


# ---------------------------------------------------------------------------------------- shortcut
def check_shortcut(records, seed: int = 0) -> Check:
    title = "Shortcut risk (labels predictable from file properties)"
    why = ("If image size, colour mode or file format differ between classes, for example because each class came from "
           "a different camera, hospital or website, a model can learn those differences instead of the visual task. "
           "It then scores well on this dataset and fails elsewhere.")
    fix = ("Find out why acquisition differs by class and report it. Bring images to one size, mode and format before "
           "training, and test on data from another source. Resizing alone may not remove every trace.")
    ok = [r for r in records if not r.get("error") and r["label"]]
    counts = Counter(r["label"] for r in ok)
    if len(counts) < 2 or min(counts.values()) < 5:
        return Check("shortcut", title, "info", "Needs at least two classes with five readable images each.", why, fix)
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
    except ImportError:
        return Check("shortcut", title, "info", "Install scikit-learn to run this check.", why, fix)
    modes = sorted({r["mode"] for r in ok})
    fmts = sorted({str(r["format"]) for r in ok})
    names = ["width", "height", "aspect ratio"] + [f"mode {m}" for m in modes] + [f"format {f}" for f in fmts]
    X = np.array([[r["width"], r["height"], r["width"] / max(1, r["height"])]
                  + [r["mode"] == m for m in modes] + [str(r["format"]) == f for f in fmts] for r in ok], float)
    y = np.array([r["label"] for r in ok])
    k = int(min(5, min(counts.values())))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1)
    if X.std(axis=0).sum() == 0:
        acc, null = 1.0 / len(counts), [1.0 / len(counts)]
        importances = {}
    else:
        acc = balanced_accuracy_score(y, cross_val_predict(clf, X, y, cv=cv))
        rng = np.random.default_rng(seed)
        null = [balanced_accuracy_score(yp, cross_val_predict(clf, X, yp, cv=cv)) for yp in
                (rng.permutation(y) for _ in range(5))]
        clf.fit(X, y)
        importances = dict(sorted(zip(names, clf.feature_importances_.round(3)), key=lambda kv: -kv[1])[:5])
    null_mean, null_sd = float(np.mean(null)), float(np.std(null))
    gain = acc - null_mean
    rows = []
    for lab in sorted(counts):
        rs = [r for r in ok if r["label"] == lab]
        sz = Counter(f"{r['width']}×{r['height']}" for r in rs).most_common(1)[0]
        md = Counter(r["mode"] for r in rs).most_common(1)[0]
        ft = Counter(str(r["format"]) for r in rs).most_common(1)[0]
        rows.append({"class": lab, "images": len(rs), "most common size": f"{sz[0]} ({100 * sz[1] / len(rs):.0f}%)",
                     "most common mode": f"{md[0]} ({100 * md[1] / len(rs):.0f}%)",
                     "most common format": f"{ft[0]} ({100 * ft[1] / len(rs):.0f}%)"})
    data = {"balanced_accuracy": round(float(acc), 3), "chance": round(1 / len(counts), 3),
            "null_mean": round(null_mean, 3), "null_sd": round(null_sd, 3), "features": names,
            "importances": {k: float(v) for k, v in importances.items()}, "folds": k}
    summary = (f"A classifier that sees only width, height, colour mode and format reaches {acc:.0%} balanced accuracy "
               f"(chance with shuffled labels: {null_mean:.0%}).")
    if gain >= 0.25 and acc >= 0.55:
        return Check("shortcut", title, "fail", summary + " File properties strongly reveal the class.", why, fix, rows, data)
    if gain >= 0.12:
        return Check("shortcut", title, "warn", summary + " File properties partly reveal the class.", why, fix, rows, data)
    return Check("shortcut", title, "ok", summary + " No sign that file properties reveal the class.", why, fix, rows, data)


# ---------------------------------------------------------------------------------------- privacy
def check_privacy(records) -> Check:
    ok = [r for r in records if not r.get("error")]
    gps = [r for r in ok if r.get("exif_gps")]
    cams = Counter(r["camera"] for r in ok if r.get("camera"))
    rows = [{"image": r["path"], "metadata": "GPS location" + (f"; camera {r['camera']}" if r.get("camera") else "")} for r in gps]
    for r in gps:
        r.setdefault("flags", []).append("gps")
    title = "Privacy: location and camera metadata"
    why = ("Photos taken with phones often store the GPS position in their EXIF metadata. Publishing them can reveal "
           "where patients were treated, where a collector keeps artefacts, or a contributor's home.")
    fix = ("Strip metadata before sharing, e.g. `exiftool -all= -r <folder>` or re-save the images with Pillow without "
           "the `exif` argument.")
    data = {"gps": len(gps), "cameras": dict(cams.most_common(10))}
    cam_txt = f" Camera models recorded: {', '.join(cams)}." if cams else ""
    if gps:
        return Check("privacy", title, "warn", f"{_plural(len(gps), 'image')} {_v(len(gps), 'contains', 'contain')} "
                     f"GPS coordinates.{cam_txt}",
                     why, fix, rows, data)
    return Check("privacy", title, "ok", f"No GPS coordinates found.{cam_txt}", why, fix, rows, data)


def overall_status(checks: list[Check]) -> str:
    return min((c.status for c in checks), key=lambda s: STATUS_RANK[s]) if checks else "ok"
