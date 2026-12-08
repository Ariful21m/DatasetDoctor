"""Turn audit findings into a clean manifest. Files are never moved or deleted."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

import numpy as np

from .scan import SPLIT_ORDER


def clean_manifest(res, leak: str = "drop", drop_conflicts: bool = False, make_split: tuple | None = None,
                   seed: int = 0, drop_near: bool = False) -> list[dict]:
    """Return rows {path, label, split, original_split, action, reason}.

    leak: "drop" removes leaked copies from val/test; "move" moves the whole duplicate group to train.
    drop_conflicts: drop every image of a label-conflict group (otherwise they are kept and marked "review").
    make_split: (train, val, test) fractions for a new split that keeps duplicate groups together and is
        stratified by class. Overrides the original split.
    drop_near: inside one split, keep only one image of each near-duplicate group (by default only
        identical copies are dropped and near-duplicates are kept).
    """
    if leak not in ("drop", "move"):
        raise ValueError("leak must be 'drop' or 'move'")
    recs = res.records
    rows = [{"path": r["path"], "label": r["label"], "split": r["split"], "original_split": r["split"],
             "action": "keep", "reason": ""} for r in recs]
    groups = {g["id"]: g for g in res.groups}

    def drop(i, why):
        if rows[i]["action"] != "drop":
            rows[i]["action"], rows[i]["reason"] = "drop", why

    for i, r in enumerate(recs):
        if r.get("error"):
            drop(i, r["error"])

    conflict_groups = {g["id"] for g in groups.values() if len({recs[i]["label"] for i in g["members"]}) > 1}
    for gid in conflict_groups:
        for i in groups[gid]["members"]:
            if drop_conflicts:
                drop(i, f"label conflict (group {gid})")
            elif rows[i]["action"] == "keep":
                rows[i]["action"], rows[i]["reason"] = "review", f"same image has different labels (group {gid})"

    if make_split:
        _assign_group_split(res, rows, make_split, seed)
    else:
        for g in groups.values():
            if g["id"] in conflict_groups:
                continue
            members = [i for i in g["members"] if rows[i]["action"] != "drop"]
            splits = {rows[i]["split"] for i in members}
            if len(splits) < 2:
                continue
            first = min(splits, key=lambda s: SPLIT_ORDER.get(s, 9))
            for i in members:
                if rows[i]["split"] != first:
                    if leak == "drop":
                        drop(i, f"copy of a {first} image (group {g['id']})")
                    else:
                        rows[i]["split"], rows[i]["action"] = first, "moved"
                        rows[i]["reason"] = f"moved to {first} with its duplicates (group {g['id']})"

    # copies inside one split: keep the first (identical copies always, near-duplicates if drop_near)
    for g in groups.values():
        if g["id"] in conflict_groups:
            continue
        seen: dict[tuple, int] = {}
        for i in g["members"]:
            if rows[i]["action"] == "drop":
                continue
            r = recs[i]
            key = (rows[i]["split"], g["id"] if drop_near else (r.get("pixel_md5") or r.get("md5")))
            if key in seen:
                drop(i, f"{'near-duplicate' if drop_near else 'identical copy'} of {recs[seen[key]]['path']}")
            else:
                seen[key] = i
    return rows


def _assign_group_split(res, rows, fractions, seed):
    fr = np.array(fractions, float)
    if len(fr) != 3 or fr.min() < 0 or fr.sum() <= 0:
        raise ValueError("make_split needs three non-negative fractions, e.g. (0.7, 0.15, 0.15)")
    fr = fr / fr.sum()
    names = ["train", "val", "test"]
    recs = res.records
    group_of = {i: g["id"] for g in res.groups for i in g["members"]}
    units = defaultdict(list)          # group id or ("single", i) -> member indices still kept
    for i, row in enumerate(rows):
        if row["action"] != "drop":
            units[group_of.get(i, ("single", i))].append(i)
    by_label = defaultdict(list)
    for key, idx in units.items():
        lab = Counter(recs[i]["label"] for i in idx).most_common(1)[0][0]
        by_label[lab].append(idx)
    rng = np.random.default_rng(seed)
    for lab, unit_list in by_label.items():
        order = rng.permutation(len(unit_list))
        unit_list = [unit_list[k] for k in order]
        unit_list.sort(key=len, reverse=True)              # place big groups first, stable for equal sizes
        total = sum(len(u) for u in unit_list)
        target = fr * total
        have = np.zeros(3)
        for u in unit_list:
            k = int(np.argmax(target - have))              # split with the largest remaining deficit
            have[k] += len(u)
            for i in u:
                rows[i]["split"] = names[k]
                if rows[i]["action"] == "keep" and rows[i]["split"] != rows[i]["original_split"]:
                    rows[i]["reason"] = "new group-aware split"


def write_manifest(rows: list[dict], path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "original_split", "action", "reason"])
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict]) -> dict:
    kept = [r for r in rows if r["action"] != "drop"]
    return {"total": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept),
            "moved": sum(r["action"] == "moved" for r in rows), "review": sum(r["action"] == "review" for r in rows),
            "splits": dict(Counter(r["split"] for r in kept))}
