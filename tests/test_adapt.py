import csv
import json

import numpy as np
import pytest
import torch
from helpers import record_failure, write_feature_file

from camelyon_mil import adapt, features, mil, store
from camelyon_mil.config import Paths
from camelyon_mil.stats import flagging_threshold, triage_threshold

ARM = mil.Arm("T", ("phikon_raw",), "phikon_raw", "attention", in_dim=8)


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _split_files(paths, split_rows, label_rows):
    _write(paths.docs_data / "c17_split.csv", ["patient_id", "center", "role", "note"], split_rows)
    _write(paths.meta / "c17_adaptation_labels.csv",
           ["slide_id", "patient_id", "center", "stage", "patient_stage"], label_rows)


def _good(paths):
    split = [["patient_001", 0, "adaptation", ""], ["patient_002", 1, "held-out", ""]]
    stages = ["negative", "itc", "micro", "macro", "negative"]
    labels = [[f"patient_001_node_{i}", "patient_001", 0, s, "pN1"] for i, s in enumerate(stages)]
    _split_files(paths, split, labels)


def test_read_adaptation_labels_maps_the_stages(tmp_path):
    paths = Paths(tmp_path)
    _good(paths)
    assert adapt.read_split(paths) == {"patient_001": (0, "adaptation"), "patient_002": (1, "held-out")}
    rows = adapt.read_adaptation_labels(paths)
    assert [r["y"] for r in rows] == [0, 0, 1, 1, 0]
    assert rows[0] == {"slide_id": "patient_001_node_0", "patient_id": "patient_001", "center": 0, "y": 0}


def test_read_adaptation_labels_refuses_a_non_adaptation_patient(tmp_path):
    paths = Paths(tmp_path)
    _good(paths)
    with open(paths.meta / "c17_adaptation_labels.csv", "a") as f:
        f.write("patient_002_node_0,patient_002,1,macro,pN1\n")
    with pytest.raises(ValueError, match="not an adaptation patient"):
        adapt.read_adaptation_labels(paths)


def test_read_adaptation_labels_refuses_a_patient_missing_from_the_split(tmp_path):
    paths = Paths(tmp_path)
    _good(paths)
    with open(paths.meta / "c17_adaptation_labels.csv", "a") as f:
        f.write("patient_009_node_0,patient_009,1,macro,pN1\n")
    with pytest.raises(ValueError, match="not in the split"):
        adapt.read_adaptation_labels(paths)


def test_read_adaptation_labels_refuses_a_missing_slide(tmp_path):
    paths = Paths(tmp_path)
    _good(paths)
    lines = (paths.meta / "c17_adaptation_labels.csv").read_text().splitlines()
    (paths.meta / "c17_adaptation_labels.csv").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="5 slides"):
        adapt.read_adaptation_labels(paths)


def test_read_adaptation_labels_refuses_an_adaptation_patient_without_labels(tmp_path):
    paths = Paths(tmp_path)
    _good(paths)
    rows = list(csv.reader(open(paths.docs_data / "c17_split.csv")))[1:]
    _write(paths.docs_data / "c17_split.csv", ["patient_id", "center", "role", "note"],
           rows + [["patient_003", 1, "adaptation", ""]])
    with pytest.raises(ValueError, match="5 slides"):
        adapt.read_adaptation_labels(paths)


def test_recalibrate_recovers_a_miscalibrated_model():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 4000)
    # the model's logit z is too confident: truth is a + b z with a = 0.8, b = 0.6
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.8 + 0.6 * z)))).astype(int)
    r = adapt.recalibrate(z, y)
    assert r["a"] == pytest.approx(0.8, abs=0.1) and r["b"] == pytest.approx(0.6, abs=0.1)
    p = 1 / (1 + np.exp(-(r["a"] + r["b"] * z)))
    assert r["triage"] == triage_threshold(y, p) and r["flagging"] == flagging_threshold(y, p)
    assert r["n_pos"] == int(y.sum()) and r["n_neg"] == int((1 - y).sum())
    assert (p[y == 1] >= r["triage"]).mean() >= 0.95


def test_recalibrate_uses_firth_for_a_separated_fit():
    z, y = np.array([-2.0, -1, 1, 2]), np.array([0, 0, 1, 1])
    r = adapt.recalibrate(z, y)
    assert r["method"] == "firth" and np.isfinite(r["a"]) and np.isfinite(r["b"]) and r["b"] > 0
    assert 0 < r["triage"] < 1 and 0 < r["flagging"] <= 1
    p = 1 / (1 + np.exp(-(r["a"] + r["b"] * z)))
    assert r["triage"] == triage_threshold(y, p) and r["flagging"] == flagging_threshold(y, p)


def test_recalibrate_uses_maximum_likelihood_when_it_can():
    rng = np.random.default_rng(5)
    z = rng.normal(0, 2, 300)
    y = (rng.random(300) < 1 / (1 + np.exp(-z))).astype(int)
    assert adapt.recalibrate(z, y)["method"] == "ml"


def test_recalibrate_raises_when_firth_fails_too():
    with pytest.raises(ValueError, match="Firth"):
        adapt.recalibrate(np.array([1.0, 2, 3]), np.array([1, 1, 1]))


def test_recalibrate_per_hospital_falls_back_where_separated():
    rng = np.random.default_rng(1)
    z0 = rng.normal(0, 2, 200)
    y0 = (rng.random(200) < 1 / (1 + np.exp(-(0.5 + z0)))).astype(int)
    z1 = np.array([-3.0, -2, -1, 1, 2, 3])
    y1 = np.array([0, 0, 0, 1, 1, 1])
    pooled = {"a": 0.3, "b": 0.9}
    out = adapt.recalibrate_per_hospital(np.concatenate([z0, z1]), np.concatenate([y0, y1]),
                                         np.array([0] * 200 + [1] * 6), pooled)
    assert out[1] == {"a": 0.3, "b": 0.9, "fallback": True}
    assert out[0]["fallback"] is False and out[0]["a"] != 0.3


def _models(k=2, seed=0):
    out = []
    for i in range(k):
        torch.manual_seed(seed + i)
        out.append(mil.ABMIL(8).eval())
    return out


def _bags(n=6):
    rng = np.random.default_rng(3)
    data = {f"s{i}": torch.from_numpy(rng.normal(size=(5, 8)).astype(np.float16)) for i in range(n)}
    return mil.Bags({"phikon_raw": data}), {f"s{i}": i % 2 for i in range(n)}


def test_fine_tune_copies_counts_steps_and_is_deterministic(monkeypatch):
    models = _models()
    before = [{k: v.clone() for k, v in m.state_dict().items()} for m in models]
    bags, labels = _bags()
    ids = sorted(labels)
    steps = []

    class Counting(torch.optim.Adam):
        def step(self, *a, **k):
            steps.append(1)
            return super().step(*a, **k)

    monkeypatch.setattr(torch.optim, "Adam", Counting)
    cpu = torch.device("cpu")
    tuned = adapt.fine_tune(models, ARM, bags, ids, labels, cpu, epochs=3, lr=1e-3)
    assert len(steps) == 2 * 3 * len(ids)
    assert all(t is not m for t, m in zip(tuned, models, strict=True))
    for m, b in zip(models, before, strict=True):
        assert all(torch.equal(m.state_dict()[k], b[k]) for k in b)
    assert any(not torch.equal(t.state_dict()[k], b[k]) for t, b in zip(tuned, before, strict=True) for k in b)
    again = adapt.fine_tune(models, ARM, bags, ids, labels, cpu, epochs=3, lr=1e-3)
    for t, u in zip(tuned, again, strict=True):
        assert all(torch.equal(t.state_dict()[k], u.state_dict()[k]) for k in t.state_dict())
    assert not any(t.training for t in tuned)


def _adapt_root(tmp_path, arm_name="A-raw", failures=None, unrecorded=(), macenko=None, n_patients=2):
    """n_patients adaptation patients (one per centre, 5 nodes each), their labels, feature files and arm_name's 5
    fold models. failures: {slide_id: stage} recorded in failures-c17.csv without a file; unrecorded: no file, no
    record; macenko: {slide_id: write_feature_file's macenko}."""
    paths = Paths(tmp_path)
    failures, macenko = dict(failures or {}), dict(macenko or {})
    stages = ["negative", "micro", "negative", "macro", "itc"]
    split = [[f"patient_00{1 + p}", p, "adaptation", ""] for p in range(n_patients)]
    labels = [[f"patient_00{1 + p}_node_{i}", f"patient_00{1 + p}", p, s, "pN1"]
              for p in range(n_patients) for i, s in enumerate(stages)]
    _split_files(paths, split, labels)
    rng = np.random.default_rng(0)
    for sid, *_, stage, _ in labels:
        if sid in failures:
            record_failure(paths, "c17", sid, failures[sid])
        elif sid not in unrecorded:
            write_feature_file(paths, "c17", sid, rng, y=int(stage in ("micro", "macro")), n_tiles=5,
                               macenko=macenko.get(sid, "ok"))
    d = paths.runs / arm_name
    d.mkdir(parents=True)
    arm = mil.ARMS[arm_name]
    for k in range(5):
        torch.manual_seed(k)
        torch.save({"state_dict": mil.ABMIL(arm.in_dim, arm.pooling).state_dict(), "arm": arm_name, "fold": k},
                   d / f"fold{k}.pt")
    return paths, arm, labels


@pytest.fixture
def no_git(monkeypatch):
    from camelyon_mil import gitinfo
    monkeypatch.setattr(gitinfo, "git_head", lambda root: "abc123")


def _cpu_logits(paths, arm, ids, prefix="fold", feature=None):
    models = mil.load_fold_models(paths, arm.name, prefix=prefix)
    out = []
    for sid in ids:
        f = paths.features / "c17" / f"{sid}.h5"
        x = store.read_features(f, feature) if feature else mil.infer_features(arm, f)[0]
        out.append(mil.slide_logits(models, torch.from_numpy(x))[0])
    return np.array(out)


def test_adapt_arm_writes_its_files_and_ft_checkpoints_load(tmp_path, no_git):
    paths, arm, labels = _adapt_root(tmp_path)
    d = paths.runs / "A-raw"
    res = adapt.adapt_arm(paths, arm, torch.device("cpu"), log=lambda s: None)
    for name in ("recal.json", "ft_recal.json", "recal_per_hospital.json"):
        assert (d / name).exists()
    assert res["recalibrated"]["n_pos"] == 4 and res["recalibrated"]["n_neg"] == 6
    for r in res.values():
        assert (r["n_used"], r["n_failed"], r["failed_by_stage"], r["macenko_fallback"]) == (
            10, 0, {"download": 0, "extract": 0}, 0)
    ck = torch.load(d / "ft_fold3.pt", weights_only=False)
    assert ck["fine_tuned"] is True and ck["fold"] == 3 and "state_dict" in ck and ck["epochs_run"] == 10
    assert res["recalibrated"]["method"] in ("ml", "firth") and res["fine_tuned"]["method"] in ("ml", "firth")
    assert len(mil.load_fold_models(paths, "A-raw", prefix="ft_fold")) == 5
    assert len(mil.load_fold_models(paths, "A-raw")) == 5
    # the fits are on the CPU inference path of `cm predict`: the saved models, scored by mil.slide_logits
    ids = [r[0] for r in labels]
    y = np.array([int(r[3] in ("micro", "macro")) for r in labels])
    assert adapt.recalibrate(_cpu_logits(paths, arm, ids), y) == {k: v for k, v in res["recalibrated"].items()
                                                                  if k in ("a", "b", "method", "triage", "flagging",
                                                                           "n_pos", "n_neg")}
    refit = adapt.recalibrate(_cpu_logits(paths, arm, ids, "ft_fold"), y)
    assert all(refit[k] == res["fine_tuned"][k] for k in refit)
    assert json.loads((d / "ft_recal.json").read_text()) == res["fine_tuned"]


def test_adapt_arm_fits_on_the_remaining_slides_when_one_is_a_recorded_failure(tmp_path, no_git):
    failures = {"patient_001_node_1": "extract", "patient_002_node_4": "download"}
    paths, arm, labels = _adapt_root(tmp_path, failures=failures)
    logs = []
    res = adapt.adapt_arm(paths, arm, torch.device("cpu"), log=logs.append, epochs=1)
    for r in res.values():
        assert (r["n_used"], r["n_failed"], r["failed_by_stage"]) == (8, 2, {"download": 1, "extract": 1})
        assert r["n_pos"] == 3 and r["n_neg"] == 5
    kept = [r for r in labels if r[0] not in failures]
    ids, y = [r[0] for r in kept], np.array([int(r[3] in ("micro", "macro")) for r in kept])
    z, z_ft = _cpu_logits(paths, arm, ids), _cpu_logits(paths, arm, ids, "ft_fold")
    assert adapt.recalibrate(z, y)["a"] == res["recalibrated"]["a"]
    assert adapt.recalibrate(z_ft, y)["b"] == res["fine_tuned"]["b"]
    per_h = json.loads((paths.runs / "A-raw" / "recal_per_hospital.json").read_text())
    centres = np.array([r[2] for r in kept])
    assert per_h["recalibrated"] == {str(c): v for c, v in adapt.recalibrate_per_hospital(
        z, y, centres, res["recalibrated"]).items()}
    assert any("adapted on 8 of 10 slides" in line and "download 1, extract 1" in line for line in logs)
    assert not any("patient_" in line for line in logs)


def test_adapt_arm_refuses_a_missing_slide_the_extraction_did_not_record(tmp_path, no_git):
    paths, arm, _ = _adapt_root(tmp_path, failures={"patient_001_node_1": "extract"}, unrecorded={"patient_002_node_0"})
    with pytest.raises(features.FeatureSetError) as e:
        adapt.adapt_arm(paths, arm, torch.device("cpu"), log=lambda s: None, epochs=1)
    msg = str(e.value)
    assert msg.startswith("c17-adapt: 1 of 10 slides have no feature file")
    assert "1 recorded failures: download 0, extract 1" in msg and "patient_002" not in msg
    assert not (paths.runs / "A-raw" / "recal.json").exists() and not (paths.runs / "A-raw" / "ft_fold0.pt").exists()


def test_a_per_hospital_fit_without_a_slide_keeps_the_pooled_fit():
    out = adapt.recalibrate_per_hospital(np.array([0.1, 2.0]), np.array([0, 1]), np.array([0, 0]),
                                         {"a": 0.3, "b": 0.9}, every={0, 1})
    assert out[1] == {"a": 0.3, "b": 0.9, "fallback": True}


def test_adapt_arm_a_mac_uses_the_macenko_fallback_for_the_fits_and_the_fine_tuning(tmp_path, no_git, monkeypatch):
    macenko = {"patient_001_node_3": "failed-no-dataset", "patient_002_node_1": "failed"}
    paths, arm, labels = _adapt_root(tmp_path, "A-mac", macenko=macenko)
    seen = []
    real = mil.Bags.load_infer

    def spy(arm_, files):
        bags, fallback = real(arm_, files)
        seen.append((bags, fallback))
        return bags, fallback

    monkeypatch.setattr(mil.Bags, "load_infer", spy)
    res = adapt.adapt_arm(paths, arm, torch.device("cpu"), log=lambda s: None, epochs=1)
    bags, fallback = seen[0]
    assert sorted(fallback) == sorted(macenko)
    f = paths.features / "c17" / "patient_001_node_3.h5"
    assert np.array_equal(bags.infer(arm, "patient_001_node_3").numpy(), store.read_features(f, "phikon_raw"))
    assert res["recalibrated"]["macenko_fallback"] == res["fine_tuned"]["macenko_fallback"] == 2
    ids, y = [r[0] for r in labels], np.array([int(r[3] in ("micro", "macro")) for r in labels])
    assert adapt.recalibrate(_cpu_logits(paths, arm, ids), y)["a"] == res["recalibrated"]["a"]


def test_adapt_arm_removes_stale_ft_folds(tmp_path, no_git):
    paths, arm, _ = _adapt_root(tmp_path, n_patients=1)
    d = paths.runs / "A-raw"
    (d / "ft_fold7.pt").write_text("stale")
    adapt.adapt_arm(paths, arm, torch.device("cpu"), log=lambda s: None, epochs=1)
    assert not (d / "ft_fold7.pt").exists() and (d / "ft_fold0.pt").exists()
    assert torch.load(d / "ft_fold0.pt", weights_only=False)["epochs_run"] == 1
