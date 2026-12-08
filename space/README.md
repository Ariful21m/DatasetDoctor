---
title: DatasetDoctor
emoji: 🩺
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: Find train/test leakage and other problems in image datasets
tags:
  - data-quality
  - data-leakage
  - duplicate-detection
  - computer-vision
  - medical-imaging
---

# DatasetDoctor: audit an image dataset

Upload a zip of an image dataset and get a report on train/test leakage (including rotated and mirrored copies),
duplicates, label conflicts, broken files, class balance, quality outliers, shortcut risk and GPS metadata, plus a
dataset card and a clean manifest.

- Source code and Python package: https://github.com/Ariful21m/DatasetDoctor
- Author: Ariful Islam · https://ariful21m.github.io

The demo dataset is synthetic. Uploaded images are deleted as soon as the audit finishes.
