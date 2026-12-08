import json

import pytest

from datasetdoctor import audit
from datasetdoctor.synthetic import make_demo_dataset


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("data") / "coins-demo"
    truth = make_demo_dataset(root, seed=0)
    res = audit(root, workers=1)
    return root, truth, res


@pytest.fixture(scope="session")
def truth_pairs(demo):
    _, truth, _ = demo
    keys = ("exact_within_split", "pixel_duplicates", "leak_train_test", "leak_rotated", "leak_val_test", "label_conflicts")
    return {k: {frozenset(p) for p in truth[k]} for k in keys}


def found_pairs(res):
    return {frozenset((res.records[p["a"]]["path"], res.records[p["b"]]["path"])): p for p in res.pairs}
