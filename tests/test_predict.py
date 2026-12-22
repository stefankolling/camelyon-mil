import csv
import json

import numpy as np
import pytest
import torch

from camelyon_mil import manifest, mil, predict, store
from camelyon_mil.config import MASK_METHOD, Paths

ARM = mil.ARMS["A-raw"]
D = ARM.in_dim


def _feature(paths, dataset, sid, seed):
    rng = np.random.default_rng(seed)
    store.write_slide(paths.features / dataset / f"{sid}.h5", coords0=np.arange(12).reshape(6, 2),
                      tile_size0=224.0, mpp0=0.5, features={"phikon_raw": rng.normal(size=(6, D))},
                      thumbnail=np.zeros((4, 4, 3), np.uint8), tissue_mask=np.ones((4, 4), bool),
                      attrs={"mask_method": MASK_METHOD})


def _save(paths, prefix, k, seed):
    torch.manual_seed(seed)
    m = mil.ABMIL(D, ARM.pooling)
    d = paths.runs / ARM.name
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "arm": ARM.name, "fold": k}, d / f"{prefix}{k}.pt")


def _root(tmp_path, missing=()):
    paths = Paths(tmp_path)
    recs = [manifest.SlideRecord(f"t{i}", "c16", "test", 0, f"t{i}", "k", 1, "x", "") for i in range(3)]
    recs.append(manifest.SlideRecord("tr0", "c16", "train", 0, "tr0", "k", 1, "x", "negative"))
    split = []
    for p, role in (("patient_001", "adaptation"), ("patient_002", "held-out"), ("patient_003", "held-out"),
                    ("patient_004", "excluded")):
        split.append([p, 0, role, ""])
        for n in range(2):
            sid = f"{p}_node_{n}"
            recs.append(manifest.SlideRecord(sid, "c17", "labelled", 0, p, "k", 1, "x", ""))
    manifest.write_records(paths.manifest, recs)
    paths.docs_data.mkdir(parents=True)
    with open(paths.docs_data / "c17_split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "center", "role", "note"])
        w.writerows(split)
    for i, r in enumerate(recs):
        if r.slide_id not in missing:
            _feature(paths, r.dataset, r.slide_id, i)
    for k in range(5):
        _save(paths, "fold", k, k)
        _save(paths, "ft_fold", k, 10 + k)
    d = paths.runs / ARM.name
    (d / "recal.json").write_text(json.dumps({"a": 0.4, "b": 0.7, "triage": 0.1, "flagging": 0.9}))
    (d / "ft_recal.json").write_text(json.dumps({"a": -0.2, "b": 1.3, "triage": 0.1, "flagging": 0.9}))
    return paths


def _rows(paths):
    with open(paths.runs / "predictions" / f"{ARM.name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_predict_arm_writes_every_row_once(tmp_path):
    paths = _root(tmp_path)
    out = predict.predict_arm(paths, ARM, torch.device("cpu"), log=lambda s: None)
    assert out == paths.runs / "predictions" / "A-raw.csv"
    rows = _rows(paths)
    keys = [(r["set"], r["stage"], r["slide_id"]) for r in rows]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    expected = {("c16-test", "unadapted", f"t{i}") for i in range(3)}
    for stage in ("unadapted", "recalibrated", "fine-tuned"):
        expected |= {("c17-held", stage, f"patient_00{p}_node_{n}") for p in (2, 3) for n in range(2)}
        expected |= {("c17-adapt", stage, f"patient_001_node_{n}") for n in range(2)}
    assert set(keys) == expected and len(keys) == len(expected)
    assert list(rows[0]) == ["slide_id", "set", "stage", "logit", "prob", "fold_logits"]
    assert not any("tr0" in r["slide_id"] or "patient_004" in r["slide_id"] for r in rows)


def test_predict_arm_probabilities(tmp_path):
    paths = _root(tmp_path)
    predict.predict_arm(paths, ARM, torch.device("cpu"), log=lambda s: None)
    by = {(r["set"], r["stage"], r["slide_id"]): r for r in _rows(paths)}
    sid = "patient_002_node_0"
    un, rc, ft = (by[("c17-held", s, sid)] for s in ("unadapted", "recalibrated", "fine-tuned"))
    assert float(un["prob"]) == mil.prob_from_logit(float(un["logit"]))
    assert rc["logit"] == un["logit"] and rc["fold_logits"] == un["fold_logits"]
    assert float(rc["prob"]) == mil.prob_from_logit(0.4 + 0.7 * float(un["logit"]))
    assert float(ft["prob"]) == mil.prob_from_logit(-0.2 + 1.3 * float(ft["logit"]))
    assert ft["logit"] != un["logit"]
    folds = [float(x) for x in un["fold_logits"].split(";")]
    assert len(folds) == 5 and float(un["logit"]) == pytest.approx(np.mean(folds), abs=1e-5)


def test_predict_arm_counts_a_missing_held_out_slide(tmp_path):
    paths = _root(tmp_path, missing={"patient_003_node_1"})
    logs = []
    predict.predict_arm(paths, ARM, torch.device("cpu"), log=logs.append)
    ids = {r["slide_id"] for r in _rows(paths)}
    assert "patient_003_node_1" not in ids and "patient_003_node_0" in ids
    assert any("1 technical failure" in line for line in logs)
    assert not any("patient_" in line or "t0" in line for line in logs)


def test_predict_arm_has_no_label_column(tmp_path):
    paths = _root(tmp_path)
    predict.predict_arm(paths, ARM, torch.device("cpu"), log=lambda s: None)
    header = (paths.runs / "predictions" / "A-raw.csv").read_text().splitlines()[0]
    assert "label" not in header and "y" not in header.split(",")


def test_predict_arm_asks_for_cm_adapt_when_a_recal_file_is_missing(tmp_path):
    paths = _root(tmp_path)
    (paths.runs / ARM.name / "ft_recal.json").unlink()
    with pytest.raises(FileNotFoundError, match="cm adapt"):
        predict.predict_arm(paths, ARM, torch.device("cpu"), log=lambda s: None)


def test_adapt_and_predict_sources_never_use_the_census_word():
    from pathlib import Path
    for name in ("adapt.py", "predict.py"):
        src = (Path(predict.__file__).parent / name).read_text()
        assert "sealed" not in src.lower()
