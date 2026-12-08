"""A small synthetic image dataset with planted problems, for demos and tests.

The images are drawn coin-like discs in three classes (wheel, star, crescent). Every problem
DatasetDoctor looks for is planted on purpose and recorded in ``truth.json``.
"""
from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

CLASSES = ("wheel", "star", "crescent")
SPLIT_SIZES = {"train": 30, "val": 8, "test": 8}


def _coin(rng: np.random.Generator, cls: str, size: int) -> Image.Image:
    """Draw one coin-like image. Position, radius, colours, motif angle and texture all vary."""
    bg = rng.integers(150, 235, size=3)
    noise = rng.normal(0, 9, size=(size, size, 1))
    grad = np.linspace(-1, 1, size)[None, :, None] * rng.uniform(-18, 18)
    base = np.clip(bg[None, None, :] + noise + grad, 0, 255).astype(np.uint8)
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    cx = size / 2 + rng.uniform(-0.12, 0.12) * size
    cy = size / 2 + rng.uniform(-0.12, 0.12) * size
    r = size * rng.uniform(0.27, 0.40)
    metal = np.array([rng.integers(120, 190), rng.integers(80, 140), rng.integers(30, 80)])
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(v) for v in metal),
              outline=tuple(int(v * 0.6) for v in metal), width=max(2, int(r * 0.08)))
    ink = tuple(int(v * 0.45) for v in metal)
    a0 = rng.uniform(0, 2 * math.pi)
    w = max(2, int(r * 0.07))
    if cls == "wheel":
        spokes = int(rng.integers(5, 9))
        for k in range(spokes):
            a = a0 + 2 * math.pi * k / spokes
            d.line([cx, cy, cx + 0.75 * r * math.cos(a), cy + 0.75 * r * math.sin(a)], fill=ink, width=w)
        d.ellipse([cx - 0.75 * r, cy - 0.75 * r, cx + 0.75 * r, cy + 0.75 * r], outline=ink, width=w)
    elif cls == "star":
        pts = int(rng.integers(5, 8))
        poly = []
        for k in range(2 * pts):
            rr = 0.72 * r if k % 2 == 0 else 0.32 * r
            a = a0 + math.pi * k / pts
            poly.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        d.polygon(poly, fill=ink)
    else:  # crescent
        rr = 0.62 * r
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=ink)
        off = 0.35 * r
        d.ellipse([cx - rr + off * math.cos(a0), cy - rr + off * math.sin(a0),
                   cx + rr + off * math.cos(a0), cy + rr + off * math.sin(a0)], fill=tuple(int(v) for v in metal))
    # a few random "worn" scratches make every coin unique
    for _ in range(int(rng.integers(3, 8))):
        x0, y0 = rng.uniform(cx - r, cx + r), rng.uniform(cy - r, cy + r)
        a = rng.uniform(0, 2 * math.pi)
        L = rng.uniform(0.1, 0.4) * r
        d.line([x0, y0, x0 + L * math.cos(a), y0 + L * math.sin(a)],
               fill=tuple(int(v * rng.uniform(0.5, 1.2)) % 256 for v in metal), width=1)
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))


def _save_jpeg(im: Image.Image, path: Path, quality: int = 90, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", quality=quality, **kw)


def make_demo_dataset(root: str | Path, seed: int = 0, overwrite: bool = True) -> dict:
    """Write the demo dataset to ``root`` (layout root/split/class/*.jpg) and return the ground truth."""
    root = Path(root)
    if root.exists() and overwrite:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth: dict = {"clean_images": 0, "exact_within_split": [], "pixel_duplicates": [], "leak_train_test": [],
                   "leak_rotated": [], "leak_val_test": [], "label_conflicts": [], "corrupt": [], "empty": [],
                   "extension_mismatch": [], "blank": [], "dark": [], "blurry": [], "tiny": [], "gps": [],
                   "grayscale": [], "other_files": [], "shortcut_class": "crescent"}

    def rel(p: Path) -> str:
        return p.relative_to(root).as_posix()

    files: dict[str, dict[str, list[Path]]] = {s: {c: [] for c in CLASSES} for s in SPLIT_SIZES}
    for split, n in SPLIT_SIZES.items():
        for cls in CLASSES:
            size = 160 if cls == "crescent" else 128  # planted acquisition shortcut
            for i in range(n):
                p = root / split / cls / f"{cls}_{split}_{i:03d}.jpg"
                _save_jpeg(_coin(rng, cls, size), p)
                files[split][cls].append(p)
                truth["clean_images"] += 1

    # exact byte copies inside train
    for cls, i in (("wheel", 0), ("star", 1), ("star", 2)):
        src = files["train"][cls][i]
        dst = src.with_name(src.stem + "_copy.jpg")
        shutil.copyfile(src, dst)
        truth["exact_within_split"].append([rel(src), rel(dst)])

    # same pixels, different file format (lossless re-save)
    src = files["train"]["wheel"][3]
    dst = src.with_name("wheel_train_003_resaved.png")
    Image.open(src).save(dst, "PNG")
    truth["pixel_duplicates"].append([rel(src), rel(dst)])

    # near-duplicates leaking train -> test: resized, recompressed, brighter
    for cls, i in (("wheel", 5), ("star", 6), ("crescent", 7), ("star", 9)):
        src = files["train"][cls][i]
        im = Image.open(src)
        w, h = im.size
        im = ImageEnhance.Brightness(im.resize((int(w * 0.85), int(h * 0.85)), Image.BICUBIC)).enhance(1.08)
        im = im.resize((w, h), Image.BICUBIC)
        dst = root / "test" / cls / f"{cls}_test_leak_{i:03d}.jpg"
        _save_jpeg(im, dst, quality=72)
        truth["leak_train_test"].append([rel(src), rel(dst)])

    # flipped / rotated copies leaking train -> test (typical augmentation leak)
    for cls, i, op in (("wheel", 10, Image.FLIP_LEFT_RIGHT), ("star", 11, Image.ROTATE_90), ("crescent", 12, Image.ROTATE_180)):
        src = files["train"][cls][i]
        dst = root / "test" / cls / f"{cls}_test_aug_{i:03d}.jpg"
        _save_jpeg(Image.open(src).transpose(op), dst, quality=88)
        truth["leak_rotated"].append([rel(src), rel(dst)])

    # exact copy val -> test
    src = files["val"]["crescent"][0]
    dst = root / "test" / "crescent" / "crescent_test_from_val.jpg"
    shutil.copyfile(src, dst)
    truth["leak_val_test"].append([rel(src), rel(dst)])

    # the same image filed under two classes
    for cls, other, i in (("wheel", "star", 14), ("star", "crescent", 15)):
        src = files["train"][cls][i]
        dst = root / "train" / other / f"{other}_train_mislabel_{i:03d}.jpg"
        shutil.copyfile(src, dst)
        truth["label_conflicts"].append([rel(src), rel(dst)])

    # broken files
    src = files["train"]["wheel"][20]
    data = src.read_bytes()
    bad = root / "train" / "wheel" / "wheel_train_truncated.jpg"
    bad.write_bytes(data[: len(data) // 2])
    truth["corrupt"].append(rel(bad))
    empty = root / "val" / "star" / "star_val_empty.jpg"
    empty.write_bytes(b"")
    truth["empty"].append(rel(empty))
    mism = root / "train" / "star" / "star_train_really_png.jpg"
    _coin(rng, "star", 128).save(mism, "PNG")
    truth["extension_mismatch"].append(rel(mism))
    notes = root / "train" / "notes.txt"
    notes.write_text("Collection notes (not an image).\n")
    truth["other_files"].append(rel(notes))

    # quality outliers
    p = root / "train" / "wheel" / "wheel_train_blank.jpg"
    _save_jpeg(Image.new("RGB", (128, 128), (128, 128, 128)), p)
    truth["blank"].append(rel(p))
    p = root / "train" / "star" / "star_train_dark.jpg"
    _save_jpeg(ImageEnhance.Brightness(_coin(rng, "star", 128)).enhance(0.12), p)
    truth["dark"].append(rel(p))
    p = root / "test" / "wheel" / "wheel_test_blurry.jpg"
    _save_jpeg(_coin(rng, "wheel", 128).filter(ImageFilter.GaussianBlur(6)), p)
    truth["blurry"].append(rel(p))
    p = root / "val" / "wheel" / "wheel_val_tiny.jpg"
    _save_jpeg(_coin(rng, "wheel", 24), p)
    truth["tiny"].append(rel(p))

    # privacy: a photo that still carries GPS coordinates
    p = root / "train" / "crescent" / "crescent_train_gps.jpg"
    im = _coin(rng, "crescent", 160)
    ex = im.getexif()
    ex[0x010F], ex[0x0110] = "DemoCam", "Model 1"
    g = ex.get_ifd(0x8825)
    g[1], g[2], g[3], g[4] = "N", (23.0, 48.0, 0.0), "E", (90.0, 24.0, 0.0)
    _save_jpeg(im, p, exif=ex)
    truth["gps"].append(rel(p))

    # mixed colour modes
    for i in (21, 22):
        p = files["train"]["wheel"][i]
        Image.open(p).convert("L").save(p, "JPEG", quality=90)
        truth["grayscale"].append(rel(p))

    (root / "truth.json").write_text(json.dumps(truth, indent=2))
    return truth


def demo_zip_bytes(seed: int = 0) -> bytes:
    """The demo dataset as a zip archive in memory (used by the web app)."""
    import tempfile
    import zipfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "coins-demo"
        make_demo_dataset(root, seed=seed)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.name != "truth.json":
                    z.write(p, p.relative_to(root.parent).as_posix())
        return buf.getvalue()
