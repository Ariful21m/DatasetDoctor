"""DatasetDoctor quickstart: audit a dataset, look at the findings, write a clean manifest.

Run:  python examples/quickstart.py [path/to/dataset]
Without a path, a small demo dataset with planted problems is created first.
"""
import sys
from pathlib import Path

from datasetdoctor import audit
from datasetdoctor.fix import clean_manifest, summarize, write_manifest
from datasetdoctor.synthetic import make_demo_dataset

if len(sys.argv) > 1:
    root = Path(sys.argv[1])
else:
    root = Path("datasetdoctor_demo/coins-demo")
    make_demo_dataset(root)
    print(f"Demo dataset created in {root}")

res = audit(root)
print(f"\nOverall: {res.status.upper()}  ({res.n_images} images, {res.layout})")
for c in res.checks:
    print(f"  {c.status:5s} {c.title}: {c.summary}")

leak = res.check("leakage")
if leak.rows:
    print("\nFirst leaked pairs:")
    for row in leak.rows[:5]:
        print(f"  {row['image_a']}  ->  {row['image_b']}  ({row['match']})")

paths = res.write("datasetdoctor_report")
print(f"\nReport written to {paths['report']}")

rows = clean_manifest(res, leak="drop", make_split=None)
write_manifest(rows, "clean_manifest.csv")
print("Clean manifest:", summarize(rows))
