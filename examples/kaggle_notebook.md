# Running DatasetDoctor on Kaggle or Google Colab

Paste these cells into a notebook. Internet must be switched on (Kaggle: *Settings → Internet → On*).

**Cell 1: install**
```python
!pip install -q git+https://github.com/Ariful21m/DatasetDoctor
```

**Cell 2: audit** (change the path to your dataset; on Kaggle, datasets are under `/kaggle/input/`)
```python
from datasetdoctor import audit
res = audit("/kaggle/input/YOUR-DATASET")
for c in res.checks:
    print(f"{c.status:5s} {c.title}: {c.summary}")
paths = res.write("/kaggle/working/audit")
```

**Cell 3: show the report inside the notebook**
```python
from IPython.display import HTML, display
import html
report = paths["report"].read_text()
display(HTML(f'<iframe srcdoc="{html.escape(report)}" style="width:100%;height:900px;border:0"></iframe>'))
```

**Cell 4: leak-free manifest** (files are not changed)
```python
from datasetdoctor.fix import clean_manifest, write_manifest, summarize
rows = clean_manifest(res)                                   # keep the original split, drop leaked copies
# rows = clean_manifest(res, make_split=(0.7, 0.15, 0.15))   # or make a new group-aware split
write_manifest(rows, "/kaggle/working/clean_manifest.csv")
print(summarize(rows))
```

Then train only on rows whose `action` is not `drop`:
```python
import pandas as pd
m = pd.read_csv("/kaggle/working/clean_manifest.csv")
train = m[(m.action != "drop") & (m.split == "train")]
```

The files in `/kaggle/working/audit/` (report.html, dataset_card.md, images.csv, duplicates.csv, findings.json)
appear in the notebook's *Output* panel for download.
