"""Per-image analysis: one decode per file gives hashes, quality statistics and metadata."""
from __future__ import annotations

import hashlib
import io
import os

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import fft, ndimage

# Pillow format name -> file extensions that are correct for it
FORMAT_EXTENSIONS = {
    "JPEG": {".jpg", ".jpeg", ".jpe", ".jfif"},
    "PNG": {".png"},
    "BMP": {".bmp"},
    "TIFF": {".tif", ".tiff"},
    "WEBP": {".webp"},
    "GIF": {".gif"},
    "MPO": {".jpg", ".jpeg"},
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}

# 8 symmetries of the square: identity, 3 rotations, 4 reflections
TRANSFORMS = ("identity", "rot90", "rot180", "rot270", "flip_lr", "flip_ud", "transpose", "anti_transpose")


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return a
    if k == 1:
        return np.rot90(a, 1)
    if k == 2:
        return np.rot90(a, 2)
    if k == 3:
        return np.rot90(a, 3)
    if k == 4:
        return a[:, ::-1]
    if k == 5:
        return a[::-1, :]
    if k == 6:
        return a.T
    return np.rot90(a, 2).T


def bits_to_int(bits: np.ndarray) -> int:
    out = 0
    for b in bits.ravel():
        out = (out << 1) | int(b)
    return out


def phash(g32: np.ndarray) -> int:
    """64-bit perceptual hash from a 32x32 grayscale array (DCT, low 8x8 frequencies vs their median)."""
    d = fft.dctn(g32.astype(np.float64), norm="ortho")[:8, :8]
    med = np.median(d.ravel()[1:])
    return bits_to_int(d > med)


def detail_descriptor(g32: np.ndarray) -> np.ndarray | None:
    """Unit-norm high-pass 32x32 thumbnail used to confirm near-duplicates.

    Removing the low frequencies (a Gaussian blur, sigma 1) makes different photos of similar
    objects on similar backgrounds clearly dissimilar, while re-encoded, resized, recoloured or
    lightly blurred copies stay almost identical (correlation > 0.98). Returns None for
    near-uniform images, which have no detail to compare.
    """
    h = g32 - ndimage.gaussian_filter(g32, 1.0)
    h = h - h.mean()
    n = np.linalg.norm(h)
    if n < 8.0:
        return None
    return (h / n).astype(np.float32)


def verification_descriptor(path: str, n: int) -> np.ndarray | None:
    """High-pass n x n descriptor (n between 32 and 64) used to confirm a near-duplicate candidate.

    At 64 x 64 the descriptor keeps fine detail such as wear, scratches and texture, which separates two
    different objects of the same design (for example two coins from the same die) that look alike at 32 x 32.
    """
    try:
        with Image.open(path) as im:
            im.load()
            g = np.asarray(_to_gray(im).resize((n, n), Image.LANCZOS), dtype=np.float64)
    except Exception:
        return None
    h = g - ndimage.gaussian_filter(g, 0.5 + n / 64)
    h = h - h.mean()
    norm = np.linalg.norm(h)
    return (h / norm).astype(np.float32) if norm > 8.0 else None


def _to_gray(im: Image.Image) -> Image.Image:
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        lo, hi = np.percentile(a, [0.5, 99.5])
        a = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255
        return Image.fromarray(a.astype(np.uint8))
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("L")


def _exif(im: Image.Image) -> tuple[bool, str]:
    try:
        ex = im.getexif()
    except Exception:
        return False, ""
    if not ex:
        return False, ""
    gps = False
    try:
        g = ex.get_ifd(0x8825)
        gps = bool(g) and any(k in g for k in (1, 2, 3, 4))
    except Exception:
        gps = False
    camera = " ".join(str(ex.get(t, "")).strip("\x00 ") for t in (0x010F, 0x0110)).strip()
    return gps, camera


def analyze_image(path: str) -> dict:
    """Analyse one file. Never raises: problems are returned in the 'error' field."""
    out: dict = {"error": None, "format": None, "width": None, "height": None, "mode": None,
                 "pixel_md5": None, "phash": None, "descriptor": None,
                 "mean": None, "std": None, "blur": None, "dark_frac": None, "bright_frac": None,
                 "exif_gps": False, "camera": "", "frames": 1}
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        out.update(size_bytes=0, md5=None, error=f"cannot read file: {e.strerror or e}")
        return out
    out["size_bytes"] = len(data)
    out["md5"] = hashlib.md5(data).hexdigest()
    if not data:
        out["error"] = "empty file (0 bytes)"
        return out
    try:
        with Image.open(io.BytesIO(data)) as im:
            out["format"] = im.format
            out["width"], out["height"] = im.size
            out["mode"] = im.mode
            out["frames"] = getattr(im, "n_frames", 1)
            out["exif_gps"], out["camera"] = _exif(im)
            im.load()  # raises on truncated or damaged data
            pix = np.asarray(im)
            out["pixel_md5"] = hashlib.md5(pix.tobytes() + str(pix.shape).encode() + im.mode.encode()).hexdigest()
            gray = _to_gray(im)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        msg = str(e) or type(e).__name__
        out["error"] = "cannot decode image: " + msg[:160]
        return out
    except Exception as e:  # defensive: decoders can raise odd things on bad files
        out["error"] = f"cannot decode image ({type(e).__name__}): {str(e)[:160]}"
        return out

    g256 = np.asarray(gray.resize((256, 256), Image.BILINEAR), dtype=np.float64)
    g32 = np.asarray(gray.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    out["mean"] = float(g256.mean())
    out["std"] = float(g256.std())
    out["dark_frac"] = float((g256 < 20).mean())
    out["bright_frac"] = float((g256 > 235).mean())
    # sharpness = variance of the Laplacian relative to the image variance, so darkening or lowering
    # contrast does not make an image look blurry
    out["blur"] = float(ndimage.laplace(g256).var() / (g256.var() + 1.0))
    out["phash"] = f"{phash(g32):016x}"
    out["descriptor"] = detail_descriptor(g32)
    return out


def file_extension(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def extension_matches(fmt: str | None, ext: str) -> bool:
    if fmt is None:
        return True
    allowed = FORMAT_EXTENSIONS.get(fmt)
    return allowed is None or ext in allowed
