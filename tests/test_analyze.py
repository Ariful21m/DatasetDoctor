import io

import numpy as np
from PIL import Image, ImageEnhance

from datasetdoctor.analyze import (analyze_image, detail_descriptor, dihedral, extension_matches, phash)


def _photo(seed=0, size=128):
    rng = np.random.default_rng(seed)
    a = rng.normal(128, 40, (size // 8, size // 8, 3))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return im


def _save(im, path, fmt="JPEG", **kw):
    im.save(path, fmt, **kw)
    return str(path)


def _desc(path):
    return analyze_image(path)["descriptor"].reshape(32, 32)


def test_reads_basic_properties(tmp_path):
    r = analyze_image(_save(_photo(), tmp_path / "a.jpg"))
    assert r["error"] is None and r["format"] == "JPEG" and (r["width"], r["height"]) == (128, 128)
    assert r["mode"] == "RGB" and len(r["md5"]) == 32 and len(r["phash"]) == 16
    assert 0 < r["mean"] < 255 and r["std"] > 0 and r["blur"] > 0


def test_empty_truncated_and_garbage_files_report_errors(tmp_path):
    (tmp_path / "empty.jpg").write_bytes(b"")
    assert analyze_image(str(tmp_path / "empty.jpg"))["error"].startswith("empty file")
    good = _save(_photo(), tmp_path / "g.jpg")
    data = open(good, "rb").read()
    (tmp_path / "t.jpg").write_bytes(data[: len(data) // 2])
    assert "cannot decode" in analyze_image(str(tmp_path / "t.jpg"))["error"]
    (tmp_path / "x.png").write_bytes(b"not an image at all")
    assert "cannot decode" in analyze_image(str(tmp_path / "x.png"))["error"]


def test_descriptor_is_robust_to_reencoding_resizing_and_brightness(tmp_path):
    im = _photo(1)
    a = _desc(_save(im, tmp_path / "a.jpg", quality=95))
    b = _desc(_save(ImageEnhance.Brightness(im.resize((90, 90))).enhance(1.2), tmp_path / "b.jpg", quality=50))
    c = _desc(_save(im.convert("L"), tmp_path / "c.png", "PNG"))
    other = _desc(_save(_photo(2), tmp_path / "o.jpg"))
    assert (a * b).sum() > 0.97 and (a * c).sum() > 0.97
    assert (a * other).sum() < 0.5


def test_rotated_copy_matches_after_the_right_transform(tmp_path):
    im = _photo(3)
    a = _desc(_save(im, tmp_path / "a.png", "PNG"))
    b = _desc(_save(im.transpose(Image.ROTATE_90), tmp_path / "b.png", "PNG"))
    scores = [(dihedral(a, k) * b).sum() for k in range(8)]
    assert max(scores) > 0.99 and (a * b).sum() < 0.5


def test_blank_image_has_no_descriptor():
    assert detail_descriptor(np.full((32, 32), 120.0)) is None


def test_phash_identical_for_identical_arrays_and_differs_otherwise():
    rng = np.random.default_rng(0)
    g = rng.uniform(0, 255, (32, 32))
    assert phash(g) == phash(g.copy())
    assert phash(g) != phash(rng.uniform(0, 255, (32, 32)))


def test_pixel_hash_matches_across_lossless_formats(tmp_path):
    im = _photo(4)
    a = analyze_image(_save(im, tmp_path / "a.png", "PNG"))
    b = analyze_image(_save(im, tmp_path / "b.bmp", "BMP"))
    assert a["md5"] != b["md5"] and a["pixel_md5"] == b["pixel_md5"]


def test_exif_gps_and_camera(tmp_path):
    im = _photo(5)
    ex = im.getexif()
    ex[0x010F] = "Canon"
    ex.get_ifd(0x8825)[1] = "N"
    ex.get_ifd(0x8825)[2] = (23.0, 1.0, 0.0)
    r = analyze_image(_save(im, tmp_path / "gps.jpg", exif=ex))
    assert r["exif_gps"] and "Canon" in r["camera"]
    assert not analyze_image(_save(im, tmp_path / "plain.jpg"))["exif_gps"]


def test_sixteen_bit_and_transparent_images(tmp_path):
    a16 = (np.random.default_rng(0).uniform(0, 4000, (64, 64))).astype(np.uint16)
    p = tmp_path / "mri.png"
    Image.fromarray(a16).save(p)
    r = analyze_image(str(p))
    assert r["error"] is None and r["descriptor"] is not None
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    rgba.paste(_photo(6, 32).convert("RGBA"), (16, 16))
    assert analyze_image(_save(rgba, tmp_path / "t.png", "PNG"))["error"] is None


def test_extension_matching():
    assert extension_matches("JPEG", ".jpg") and extension_matches("JPEG", ".jpeg")
    assert not extension_matches("PNG", ".jpg")
    assert extension_matches(None, ".jpg") and extension_matches("ICNS", ".icns")
