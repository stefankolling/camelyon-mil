import csv
import json

import numpy as np
import pytest
import torch
from helpers import record_failure, write_feature_file

from camelyon_mil import features, manifest, mil, predict, store
from camelyon_mil.config import Paths

ARM = mil.ARMS["A-raw"]
D = ARM.in_dim


def _save(paths, arm, prefix, k, seed):
    torch.manual_seed(seed)
    m = mil.ABMIL(D, arm.pooling)
    d = paths.runs / arm.name
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "arm": arm.name, "fold": k}, d / f"{prefix}{k}.pt")


def _root(tmp_path, missing=(), failures=None, macenko=None, arms=(ARM,)):
    """Three CAMELYON16 test slides, one training slide, and per role one CAMELYON17 patient of two nodes (two held
    out). missing: slides without a feature file; failures: {slide_id: stage} recorded in failures-<set>.csv (no
    file either); macenko: {slide_id: write_feature_file's macenko}."""
    paths = Paths(tmp_path)
    failures, macenko = dict(failures or {}), dict(macenko or {})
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
        if r.slide_id in failures:
            record_failure(paths, r.dataset, r.slide_id, failures[r.slide_id])
        elif r.slide_id not in missing:
            write_feature_file(paths, r.dataset, r.slide_id, np.random.default_rng(i), n_tiles=6,
                               macenko=macenko.get(r.slide_id, "ok"))
    for arm in arms:
        for k in range(5):
            _save(paths, arm, "fold", k, k)
            _save(paths, arm, "ft_fold", k, 10 + k)
        d = paths.runs / arm.name
        (d / "recal.json").write_text(json.dumps({"a": 0.4, "b": 0.7, "triage": 0.1, "flagging": 0.9}))
        (d / "ft_recal.json").write_text(json.dumps({"a": -0.2, "b": 1.3, "triage": 0.1, "flagging": 0.9}))
    return paths


def _rows(paths, arm=ARM):
    with open(paths.runs / "predictions" / f"{arm.name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _companion(paths, arm=ARM):
    return json.loads(predict.companion_path(paths, arm.name).read_text())


def quiet(s):
    pass


def test_predict_arm_writes_every_row_once(tmp_path):
    paths = _root(tmp_path)
    out = predict.predict_arm(paths, ARM, log=quiet)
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
    zero = {"download": 0, "extract": 0}
    assert _companion(paths) == {"arm": "A-raw", "device": "cpu", "torch": torch.__version__, "sets": {
        "c16-test": {"slides": 3, "scored": 3, "failed": 0, "failed_by_stage": zero, "macenko_fallback": 0},
        "c17-adapt": {"slides": 2, "scored": 2, "failed": 0, "failed_by_stage": zero, "macenko_fallback": 0},
        "c17-held": {"slides": 4, "scored": 4, "failed": 0, "failed_by_stage": zero, "macenko_fallback": 0}}}


def test_predict_arm_probabilities_and_the_cpu_inference_path(tmp_path):
    paths = _root(tmp_path)
    predict.predict_arm(paths, ARM, log=quiet)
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
    h = torch.from_numpy(store.read_features(paths.features / "c17" / f"{sid}.h5", "phikon_raw"))
    assert float(un["logit"]) == mil.slide_logits(mil.load_fold_models(paths, "A-raw"), h)[0]   # exactly


@pytest.mark.parametrize("sid, set_name", [("patient_003_node_1", "c17-held"), ("patient_001_node_0", "c17-adapt"),
                                           ("t1", "c16-test")])
def test_predict_arm_refuses_a_missing_slide_the_extraction_did_not_record(tmp_path, sid, set_name):
    paths = _root(tmp_path, missing={sid})
    with pytest.raises(features.FeatureSetError) as e:
        predict.predict_arm(paths, ARM, log=quiet)
    msg = str(e.value)
    assert msg.startswith(f"{set_name}: 1 of ") and "not recorded as failed" in msg and "§5.6" in msg
    assert sid not in msg
    assert not (paths.runs / "predictions" / "A-raw.csv").exists()


def test_predict_arm_counts_a_recorded_failure_by_stage(tmp_path):
    failures = {"patient_003_node_1": "extract", "patient_002_node_0": "download", "patient_001_node_1": "extract",
                "t2": "download"}
    paths = _root(tmp_path, failures=failures)
    logs = []
    predict.predict_arm(paths, ARM, log=logs.append)
    ids = {r["slide_id"] for r in _rows(paths)}
    assert not ids & set(failures) and "patient_003_node_0" in ids
    sets = _companion(paths)["sets"]
    assert sets["c17-held"] == {"slides": 4, "scored": 2, "failed": 2, "failed_by_stage": {"download": 1, "extract": 1},
                                "macenko_fallback": 0}
    assert sets["c17-adapt"]["failed_by_stage"] == {"download": 0, "extract": 1} and sets["c17-adapt"]["scored"] == 1
    assert sets["c16-test"]["failed_by_stage"] == {"download": 1, "extract": 0} and sets["c16-test"]["scored"] == 2
    assert any("c17-held: 2 slides scored, 2 technical failures recorded by the extraction (download 1, extract 1)"
               in line for line in logs)
    assert not any("patient_" in line or "t0" in line for line in logs)


def test_a_mac_scores_a_failed_macenko_slide_on_its_raw_features_and_counts_it(tmp_path):
    a_mac = mil.ARMS["A-mac"]
    macenko = {"patient_002_node_1": "failed", "patient_003_node_0": "failed-no-dataset", "t0": "failed",
               "patient_001_node_1": "failed-no-dataset"}
    paths = _root(tmp_path, macenko=macenko, arms=(a_mac, ARM))
    predict.predict_arm(paths, a_mac, log=quiet)
    predict.predict_arm(paths, ARM, log=quiet)
    by = {(r["set"], r["stage"], r["slide_id"]): r for r in _rows(paths, a_mac)}
    models = mil.load_fold_models(paths, "A-mac")
    ft = mil.load_fold_models(paths, "A-mac", prefix="ft_fold")
    for sid, s in (("patient_003_node_0", "c17-held"), ("t0", "c16-test"), ("patient_002_node_0", "c17-held")):
        f = paths.features / ("c16" if s == "c16-test" else "c17") / f"{sid}.h5"
        feature = "phikon_raw" if sid in macenko else "phikon_macenko"
        h = torch.from_numpy(store.read_features(f, feature))
        assert float(by[(s, "unadapted", sid)]["logit"]) == mil.slide_logits(models, h)[0]
        if s != "c16-test":
            assert float(by[(s, "fine-tuned", sid)]["logit"]) == mil.slide_logits(ft, h)[0]
    assert {s: c["macenko_fallback"] for s, c in _companion(paths, a_mac)["sets"].items()} == {
        "c16-test": 1, "c17-adapt": 1, "c17-held": 2}
    assert {c["macenko_fallback"] for c in _companion(paths)["sets"].values()} == {0}       # A-raw: unaffected


def test_a_mac_refuses_a_slide_with_neither_macenko_features_nor_a_recorded_failure(tmp_path):
    a_mac = mil.ARMS["A-mac"]
    paths = _root(tmp_path, macenko={"patient_002_node_1": "absent"}, arms=(a_mac,))
    with pytest.raises(features.FeatureSetError, match="no phikon_macenko features and no recorded Macenko failure"):
        predict.predict_arm(paths, a_mac, log=quiet)


def test_predict_arm_has_no_label_column(tmp_path):
    paths = _root(tmp_path)
    predict.predict_arm(paths, ARM, log=quiet)
    header = (paths.runs / "predictions" / "A-raw.csv").read_text().splitlines()[0]
    assert "label" not in header and "y" not in header.split(",")


def test_predict_arm_asks_for_cm_adapt_when_a_recal_file_is_missing(tmp_path):
    paths = _root(tmp_path)
    (paths.runs / ARM.name / "ft_recal.json").unlink()
    with pytest.raises(FileNotFoundError, match="cm adapt"):
        predict.predict_arm(paths, ARM, log=quiet)


def test_adapt_and_predict_sources_never_use_the_census_word():
    from pathlib import Path
    for name in ("adapt.py", "predict.py", "features.py", "mil.py"):
        src = (Path(predict.__file__).parent / name).read_text()
        assert "sealed" not in src.lower()
