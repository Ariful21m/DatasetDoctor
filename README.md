# DatasetDoctor

**Audit an image dataset before you train on it or publish it.** DatasetDoctor finds test images that also appear in the training set (even when resized, recompressed, recoloured, rotated or mirrored), duplicates, images filed under two classes, broken files, class imbalance, failed captures, labels that can be guessed from file properties alone, and GPS locations hidden in photo metadata. It writes an HTML report, a dataset card for your paper and a clean, leak-free manifest. Your files are never changed.

[![tests](https://github.com/Ariful21m/DatasetDoctor/actions/workflows/tests.yml/badge.svg)](https://github.com/Ariful21m/DatasetDoctor/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.9%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-blue)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ariful21m/DatasetDoctor/blob/main/examples/DatasetDoctor_Colab.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25012400.svg)](https://doi.org/10.5281/zenodo.25012400)

**Live demo:** [a real report on a demo dataset](https://ariful21m.github.io/DatasetDoctor/) · **Try it on your own data, free and with no installation:** [open the Colab notebook](https://colab.research.google.com/github/Ariful21m/DatasetDoctor/blob/main/examples/DatasetDoctor_Colab.ipynb)

![Report summary](docs/figures/report_summary.png)

## Why

A model is only as trustworthy as the split it was tested on. Duplicates across splits are common even in famous benchmarks: 3.3% of CIFAR-10 and 10% of CIFAR-100 test images have near-duplicates in the training set (Barz & Denzler, 2020). In medical imaging, models for COVID-19 radiographs learned the differences between data sources instead of the disease (DeGrave et al., 2021). A review of 62 COVID-19 imaging models found none of potential clinical use, because of biases and methodological flaws (Roberts et al., 2021).

These problems are cheap to find before training and expensive to find after publication. Dataset authors, reviewers and anyone fine-tuning on a public dataset need a quick, explainable check. DatasetDoctor runs on a laptop, needs no GPU and no deep-learning framework, and explains every finding in plain language.

## What it checks

| Check | Finds | Why it matters |
|---|---|---|
| **Train/test leakage** | Validation or test images with a copy in an earlier split: identical files, identical pixels, or near-duplicates that were resized, recompressed, recoloured, blurred, rotated by 90°/180° or mirrored | Inflated test accuracy that will not hold on new data |
| **Label conflicts** | The same image under two classes | Contradictory training signal and unfair test scores |
| **Duplicates within a split** | Copies inside train, val or test | Over-weighted images; test answers counted twice |
| **Unreadable and misnamed files** | Empty, truncated or undecodable files; a PNG named `.jpg`; missing manifest entries | Silent crashes and wrong dataset sizes |
| **Class balance and split coverage** | Imbalance ratio, classes missing from val/test, tiny test classes, different class mixes between splits | Unstable or impossible per-class evaluation |
| **Image quality outliers** | Blank, very dark or bright, low-contrast, blurry, tiny or extremely elongated images | Failed captures that add noise |
| **Image properties** | Colour and grayscale mixed, many different sizes | Inconsistent preprocessing, possible shortcuts |
| **Shortcut risk** | Whether a classifier can predict the label from width, height, colour mode and format alone | The model may learn the camera, hospital or website instead of the task |
| **Privacy** | GPS coordinates and camera models in EXIF metadata | Publishing locations of patients, collectors or contributors |

## Quick start

```bash
pip install git+https://github.com/Ariful21m/DatasetDoctor

datasetdoctor demo --open                     # make a small demo dataset with planted problems and audit it
datasetdoctor audit path/to/dataset --open    # audit your own dataset
datasetdoctor fix path/to/dataset --out clean_manifest.csv
```

Supported layouts: `dataset/train|val|test/<class>/*.jpg`, `dataset/<class>/*.jpg`, or any layout with a CSV manifest (`--manifest labels.csv` with `path`, `label` and optional `split` columns). Formats: JPEG, PNG, BMP, TIFF (including 16-bit), WebP and GIF.

**Outputs** (in `datasetdoctor_report/`):

| File | Contents |
|---|---|
| `report.html` | Self-contained report with thumbnails of every finding (no internet needed to open it) |
| `dataset_card.md` | Counts per class and split, formats, sizes and the audit results, ready for a paper or a Hugging Face dataset card ([example](docs/example_dataset_card.md)) |
| `findings.json` | Every check, pair and group, for scripts |
| `images.csv` | One row per image: size, format, hashes, brightness, sharpness, flags |
| `duplicates.csv` | Every duplicate pair with its kind and similarity |

**From Python or a Kaggle notebook:**

```python
from datasetdoctor import audit

res = audit("/kaggle/input/my-dataset")
print(res.status)                    # "fail", "warn" or "ok"
print(res.check("leakage").summary)
res.write("audit")                   # report.html, dataset_card.md, ...
```

In a CI pipeline, `datasetdoctor audit data/ --strict` exits with code 1 when a check fails.

## Fixing problems: the clean manifest

`datasetdoctor fix` writes a CSV with one row per image and an `action` column (`keep`, `drop`, `moved` or `review`) plus the reason. It never moves or deletes files.

- Unreadable files are dropped.
- Leaked copies are dropped from val/test (`--leak drop`, default) or their whole group is moved to train (`--leak move`).
- Identical copies inside a split are dropped. Add `--drop-near-duplicates` to keep one image per near-duplicate group as well.
- Label conflicts are marked `review` for a human to decide, or dropped with `--drop-conflicts`.
- `--make-split 0.7,0.15,0.15` builds a new split that is stratified by class and keeps every duplicate group in one split, so it cannot leak.

Audit the cleaned version with `datasetdoctor audit <folder> --manifest clean_manifest.csv`: rows marked `drop` are skipped.

| Leakage evidence | Shortcut risk |
|---|---|
| ![Leakage](docs/figures/report_leakage.png) | ![Shortcut](docs/figures/report_shortcut.png) |

## How it works

**One pass per image.** Each file is read once: MD5 of the bytes, MD5 of the decoded pixels, format, size and colour mode, EXIF GPS and camera tags, brightness and contrast, sharpness (variance of the Laplacian divided by the image variance, so darker images do not look blurrier), a 64-bit perceptual hash (exported for your own use) and a 32×32 *detail descriptor*. Images are read in parallel threads.

**Duplicates in three tiers.**
1. *Identical files*: same MD5.
2. *Identical pixels*: same decoded pixels in a different file, for example a JPEG re-saved as PNG.
3. *Near-duplicates*, in two stages.
   - *Stage 1:* a grayscale thumbnail is high-pass filtered (the image minus a Gaussian blur) and normalised. The correlation of every pair is computed as a matrix product, under all eight rotations and reflections of the square.
   - *Stage 2:* each candidate above the threshold (default r ≥ 0.95) is re-read and confirmed at up to 64×64. At that size, fine detail such as wear, scratches and texture separates different objects of the same design. A typical case is two coins struck from the same die, which can look identical at 32×32. The stage-2 size follows the smaller image, so copies shrunk to a quarter of the size are still confirmed.

Why high-pass? Photos of similar objects on similar backgrounds (coins, cells, X-rays) share their overall layout, so plain thumbnails and perceptual hashes call them duplicates. Removing low frequencies keeps the detail that differs between objects but survives re-encoding. In our tests, true copies after JPEG quality 20, halving the size, a 1-pixel blur, noise, brightness or contrast changes, grayscale conversion, or rotation with recompression all scored at least 0.96 at 64×64. Different coins of the same design scored at most 0.92.

Pairs are merged into groups with union-find. A group is *leakage* when it spans splits, a *label conflict* when it spans classes, and a *duplicate* otherwise.

**Shortcut probe.** A random forest is trained by stratified cross-validation (up to 5 folds) on file properties only: width, height, aspect ratio, colour mode and format. Its balanced accuracy is compared with the same model trained on shuffled labels (5 permutations). A gain of 0.25 or more is a problem; 0.12 or more is a warning. Pixel content is deliberately left out: brightness or texture may legitimately differ between classes, file properties should not.

**Quality outliers.** Blank (standard deviation < 3), very dark or bright (mean < 30 or > 230 out of 255), low contrast (standard deviation < 12), blurry (log-sharpness more than 3 robust standard deviations below the dataset median), tiny (shorter side < 32 px or < 25% of the median), or extreme aspect ratio (> 4:1).

## Validation

* 38 automated tests on Python 3.9, 3.11 and 3.13 (GitHub Actions). They cover:
  - hashing and descriptor robustness, 16-bit and transparent images, EXIF;
  - every folder layout and manifest format;
  - each check on purpose-built datasets;
  - the fix strategies, with a test that the dataset files are unchanged;
  - the command line.
* The demo dataset has 26 planted problems of 17 kinds, recorded in `truth.json`. The test suite asserts that DatasetDoctor finds exactly the 14 planted duplicate pairs (none missed, no false ones) and every other planted problem.
* On 3,000 distinct synthetic coin images (about 36 million comparisons including rotations), DatasetDoctor reported **no false duplicates** and finished in 7 seconds on a 2-core machine.
* A look-alike pair (same design and position, different surface texture) is rejected, and a copy shrunk to 25% is still found. Both are regression tests.

## Limitations

* Copies that were **cropped, shifted or rotated by small angles** are not detected, because their fine detail no longer lines up. Keypoint matching is on the roadmap.
* Different patients, specimens or photos that are genuinely near-identical (for example two consecutive slices of a scan) may be grouped. Treat near-duplicate groups as findings to review, not automatic deletions.
* Leakage between images of the *same patient or object* that look different (patient-level leakage) needs metadata DatasetDoctor does not have. If you have patient IDs, split by patient.
* Descriptors take about 4 KB per image, and the pairwise comparison grows with the square of the number of images. We measured 3,000 images in 7 seconds; by that scaling, tens of thousands of images need several minutes. `--no-rotations` makes the comparison step 8 times faster.
* The shortcut probe only looks at file properties. A model can still find shortcuts in pixel content (text markers, rulers, borders).

## Project structure

```
src/datasetdoctor/
  analyze.py    one decode per image: hashes, detail descriptor, quality statistics, EXIF
  scan.py       folder layouts and CSV manifests
  checks.py     leakage, duplicates, label conflicts, files, balance, quality, properties, shortcut, privacy
  audit.py      runs everything, AuditResult, writes outputs
  report.py     HTML report and dataset card
  fix.py        clean manifest and group-aware stratified split
  synthetic.py  demo dataset with planted problems and ground truth
  cli.py        datasetdoctor audit | fix | demo
space/          Gradio web app (run it with `python space/app.py`, or deploy it as a Hugging Face Space)
docs/           demo page for GitHub Pages: a real report, screenshots and a dataset card
tests/          pytest suite
examples/       Python example, Colab notebook and Kaggle guide
```

## Related tools

General-purpose tools such as cleanlab's CleanVision and Visual Layer's fastdup also find duplicate and unusual images. DatasetDoctor focuses on what an evaluation or a dataset paper needs: split-aware leakage including rotated and mirrored copies, label conflicts, a shortcut-risk probe, privacy metadata, a dataset card and a leak-free manifest. It has no deep-learning dependency, and every finding comes with an explanation.

## Cite

If DatasetDoctor helped you, please cite it (see `CITATION.cff`):

> Islam, A. (2026). *DatasetDoctor: auditing image datasets for leakage, duplicates and shortcut risk* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25012400

The DOI always resolves to the latest version; each release also has its own DOI on Zenodo.

### References

- Barz B, Denzler J. Do we train on test data? Purging CIFAR of near-duplicates. *J. Imaging* 2020;6(6):41. https://doi.org/10.3390/jimaging6060041
- DeGrave AJ, Janizek JD, Lee S-I. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nat Mach Intell* 2021;3:610–619. https://doi.org/10.1038/s42256-021-00338-7
- Roberts M, Driggs D, Thorpe M, et al. Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. *Nat Mach Intell* 2021;3:199–217. https://doi.org/10.1038/s42256-021-00307-0

## Licence

MIT © 2026 Ariful Islam
