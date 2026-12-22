import csv
import json
from collections import Counter

import numpy as np
import pytest
import torch

from camelyon_mil import cli, gitinfo, manifest, mil, store
from camelyon_mil.config import MASK_METHOD, Paths

ARM = mil.Arm("T", ("phikon_raw",), "phikon_raw", "attention", in_dim=16)


def test_make_folds():
    ids = [f"s{i:02d}" for i in range(50)]
    labels = {s: int(i % 2 == 0) for i, s in enumerate(ids)}
    centres = {s: (i // 2) % 2 for i, s in enumerate(ids)}
    folds = mil.make_folds(ids, labels, centres)
    assert len(folds) == 5
    assert sorted(x for f in folds for x in f) == ids
    assert all(f == sorted(f) for f in folds)
    counts = [Counter((labels[s], centres[s]) for s in f) for f in folds]
    for key in {k for c in counts for k in c}:
        vals = [c[key] for c in counts]
        assert max(vals) - min(vals) <= 1
    assert mil.make_folds(ids, labels, centres) == folds


def test_inner_split():
    ids = [f"s{i:02d}" for i in range(40)]
    labels = {s: int(i % 4 == 0) for i, s in enumerate(ids)}
    fit, val = mil.inner_split(ids, labels, 2)
    assert len(val) == 6 and len(fit) == 34
    assert not set(fit) & set(val) and sorted(fit + val) == ids
    assert fit == sorted(fit) and val == sorted(val)
    assert abs(sum(labels[s] for s in val) - 0.15 * 10) <= 1
    assert mil.inner_split(ids, labels, 2) == (fit, val)
    assert mil.inner_split(ids, labels, 3)[1] != val


def test_early_stopping():
    es = mil.EarlyStopping()
    stopped = None
    best = []
    for epoch in range(200):
        loss = 1.0 - 0.05 * epoch if epoch <= 10 else 1.0
        if es.step(epoch, loss):
            best.append(epoch)
        if es.stop:
            stopped = epoch
            break
    assert best == list(range(11))
    assert stopped == 51        # counter reaches 20 at epoch 30, but epoch must exceed 50


def test_early_stopping_counts_from_the_last_best():
    es = mil.EarlyStopping(patience=3, stop_epoch=0)
    assert es.step(0, 1.0)
    assert not es.step(1, 2.0) and not es.step(2, 2.0)
    assert es.step(3, 1.0)          # equal loss: a new best, counter reset
    assert es.counter == 0
    assert not es.step(4, 1.5) and not es.step(5, 1.5) and not es.stop
    assert not es.step(6, 1.5)
    assert es.stop


def _bags(n=24, d=16, tiles=20, seed=0):
    rng = np.random.default_rng(seed)
    labels, data = {}, {}
    for i in range(n):
        sid = f"s{i:02d}"
        y = i % 2
        x = rng.normal(size=(tiles, d)).astype(np.float16)
        if y:
            x[:3, 0] += 2
        labels[sid] = y
        data[sid] = torch.from_numpy(x)
    return mil.Bags({"phikon_raw": data}), labels


def test_train_fold_learns_and_is_deterministic():
    bags, labels = _bags()
    ids = sorted(labels)
    fit, val = ids[:18], ids[18:]
    logs = []
    state, hist = mil.train_fold(ARM, bags, labels, fit, val, 0, torch.device("cpu"), max_epochs=30, log=logs.append)
    assert len(hist) == 30 and [r["epoch"] for r in hist] == list(range(30))
    assert hist[-1]["val_loss"] < hist[0]["val_loss"]
    assert len(logs) == 3 and all("train loss" in line for line in logs)
    best = [r for r in hist if r["best"]][-1]
    model = mil.ABMIL(16)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        losses = [torch.nn.functional.binary_cross_entropy_with_logits(
            model(bags.infer(ARM, s).float())[0], torch.tensor(float(labels[s]))).item() for s in val]
    assert np.mean(losses) == pytest.approx(best["val_loss"], abs=1e-5)
    _, hist2 = mil.train_fold(ARM, bags, labels, fit, val, 0, torch.device("cpu"), max_epochs=30, log=lambda s: None)
    assert hist2 == hist


def _root(tmp_path, n=30, extra=()):
    paths = Paths(tmp_path)
    rng = np.random.default_rng(1)
    recs = []
    for i in range(n):
        sid = f"s{i:02d}"
        y = i % 2
        x = rng.normal(size=(12, 16))
        if y:
            x[:3, 0] += 2
        feats = {"phikon_raw": x}
        for name in extra:
            feats[name] = rng.normal(size=(4, 12, 16) if name == "phikon_hed" else (12, 16))
        store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.arange(24).reshape(12, 2),
                          tile_size0=224.0, mpp0=0.5, features=feats,
                          thumbnail=np.zeros((4, 4, 3), np.uint8), tissue_mask=np.ones((4, 4), bool),
                          attrs={"mask_method": MASK_METHOD})
        recs.append(manifest.SlideRecord(sid, "c16", "train", (i // 2) % 2, sid, f"k/{sid}", 1, "x",
                                         "micro" if y else "negative"))
    recs.append(manifest.SlideRecord("test_1", "c16", "test", 0, "test_1", "k/t", 1, "x", ""))
    manifest.write_records(paths.manifest, recs)
    return paths


def test_train_arm_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo, "git_head", lambda root: "abc123")
    paths = _root(tmp_path)
    labels, centres = mil.c16_train_labels(paths), mil.c16_train_centres(paths)
    bags = mil.Bags.load(paths, "c16", sorted(labels), ["phikon_raw"])
    logs = []
    th = mil.train_arm(paths, ARM, bags, labels, centres, torch.device("cpu"), max_epochs=5, log=logs.append)
    out = paths.runs / "T"
    assert sorted(p.name for p in out.glob("fold?.pt")) == [f"fold{k}.pt" for k in range(5)]
    ck = torch.load(out / "fold0.pt", weights_only=False)
    assert {"state_dict", "arm", "fold", "best_epoch", "epochs_run", "code_commit", "torch", "seed"} <= set(ck)
    assert ck["code_commit"] == "abc123" and ck["epochs_run"] == 5
    oof = list(csv.DictReader(open(out / "oof.csv")))
    assert [r["slide_id"] for r in oof] == sorted(labels) and "test_1" not in {r["slide_id"] for r in oof}
    folds = list(csv.DictReader(open(out / "folds.csv")))
    assert sorted(r["slide_id"] for r in folds) == sorted(labels)
    p = np.array([float(r["prob"]) for r in oof])
    y = np.array([labels[r["slide_id"]] for r in oof])
    t = json.loads((out / "thresholds.json").read_text())
    assert t == json.loads(json.dumps(th))
    pos = p[y == 1]
    assert t["triage"] in pos and (pos >= t["triage"]).sum() >= int(np.ceil(0.95 * len(pos)))
    assert t["n_pos"] == 15 and t["n_neg"] == 15 and len(t["per_fold"]) == 5 and t["arm"] == "T"
    assert not any(s in (out / "thresholds.json").read_text() for s in labels)
    assert (out / "history_fold0.csv").exists()
    assert sum("fold" in line and "best epoch" in line for line in logs) == 5
    mil.ARMS["T"] = ARM
    try:
        models = mil.load_fold_models(paths, "T")
    finally:
        del mil.ARMS["T"]
    assert len(models) == 5 and all(not m.training for m in models)


def test_train_arm_writes_the_thresholds_the_frozen_chain_check_recomputes(tmp_path, monkeypatch):
    from camelyon_mil import evaluate
    monkeypatch.setattr(gitinfo, "git_head", lambda root: "abc123")
    paths = _root(tmp_path)
    labels, centres = mil.c16_train_labels(paths), mil.c16_train_centres(paths)
    bags = mil.Bags.load(paths, "c16", sorted(labels), ["phikon_raw"])
    mil.train_arm(paths, ARM, bags, labels, centres, torch.device("cpu"), max_epochs=2, log=lambda s: None)
    evaluate._check_thresholds(paths, "T", labels)                  # exactly what train_arm wrote
    flipped = labels | {"s01": 1 - labels["s01"]}
    with pytest.raises(evaluate.EvaluationError, match="runs/T/thresholds.json: .* is not what runs/T/oof.csv"):
        evaluate._check_thresholds(paths, "T", flipped)


def test_train_version_pins_the_hed_convention():
    arm = mil.ARMS["M"]
    bags = mil.Bags({"phikon_raw": {"s": torch.zeros(3, 4, dtype=torch.float16)},
                     "phikon_hed": {"s": torch.zeros(3, 4, dtype=torch.float16)}})
    with pytest.raises(AssertionError):
        bags.train_version(arm, "s", 1)


def test_cm_train_refuses_an_existing_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    (tmp_path / "runs" / "A-raw").mkdir(parents=True)
    assert cli.main(["train", "--arm", "A-raw", "--device", "cpu"]) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and "--force" in err


def test_train_arms_loads_once_and_drops_after_the_last_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo, "git_head", lambda root: "abc123")
    paths = _root(tmp_path)
    small = {"A-raw": mil.Arm("A-raw", ("phikon_raw",), "phikon_raw", "attention", in_dim=16),
             "B-mean": mil.Arm("B-mean", ("phikon_raw",), "phikon_raw", "mean", in_dim=16)}
    monkeypatch.setattr(mil, "ARMS", small)
    loads = []
    real = mil.Bags.load.__func__
    monkeypatch.setattr(mil.Bags, "load", classmethod(lambda cls, p, d, ids, f: loads.append(list(f)) or
                                                      real(cls, p, d, ids, f)))
    mil.train_arms(paths, ["A-raw", "B-mean"], torch.device("cpu"), 2, log=lambda s: None)
    assert loads == [["phikon_raw"]]
    assert (paths.runs / "A-raw" / "oof.csv").exists() and (paths.runs / "B-mean" / "oof.csv").exists()


def test_prob_from_logit_does_not_saturate():
    p20, p25 = mil.prob_from_logit(20.0), mil.prob_from_logit(25.0)
    assert p20 < p25 < 1.0
    assert mil.prob_from_logit(0.0) == 0.5 and mil.prob_from_logit(-30.0) > 0.0


def test_train_fold_version_draw_order(monkeypatch):
    arm = mil.Arm("V", ("phikon_raw", "phikon_hed"), "phikon_raw", "attention", in_dim=16)
    bags, labels = _bags(n=8, tiles=5)
    hed = {s: torch.randn(4, 5, 16).half() for s in labels}
    bags.add(mil.Bags({"phikon_hed": hed}))
    used = []
    real = mil.Bags.train_version
    monkeypatch.setattr(mil.Bags, "train_version",
                        lambda self, a, sid, v: (used.append((sid, v)), real(self, a, sid, v))[1])
    ids = sorted(labels)
    fit, val = ids[:6], ids[6:]
    mil.train_fold(arm, bags, labels, fit, val, 3, torch.device("cpu"), max_epochs=3, log=lambda s: None)
    expect = []
    for epoch in range(3):
        rng = np.random.default_rng([mil.MASTER_SEED, 3, epoch])
        order = [fit[j] for j in rng.permutation(len(fit))]
        expect += [(sid, int(rng.integers(0, 5))) for sid in order]
    assert used == expect
    assert {v for _, v in used} > {0}


def test_train_arms_drops_features_after_the_last_arm_that_needs_them(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo, "git_head", lambda root: "abc123")
    paths = _root(tmp_path, extra=("phikon_hed", "phikon_macenko"))
    two = ("phikon_raw", "phikon_hed")
    small = {"M": mil.Arm("M", two, "phikon_raw", "attention", in_dim=16),
             "A-raw": mil.Arm("A-raw", ("phikon_raw",), "phikon_raw", "attention", in_dim=16),
             "A-mac": mil.Arm("A-mac", ("phikon_macenko",), "phikon_macenko", "attention", in_dim=16),
             "B-mean": mil.Arm("B-mean", two, "phikon_raw", "mean", in_dim=16)}
    monkeypatch.setattr(mil, "ARMS", small)
    during, holder = {}, []
    real = mil.train_arm

    def spy(paths, arm, bags, *a, **k):
        holder.append(bags)
        during[arm.name] = bags.features()
        return real(paths, arm, bags, *a, **k)

    monkeypatch.setattr(mil, "train_arm", spy)
    mil.train_arms(paths, ["A-mac", "A-raw", "B-mean", "M"], torch.device("cpu"), 1, log=lambda s: None)
    assert list(during) == ["M", "B-mean", "A-raw", "A-mac"]
    assert during["M"] == during["B-mean"] == {"phikon_raw", "phikon_hed"}
    assert during["A-raw"] == {"phikon_raw"}
    assert during["A-mac"] == {"phikon_macenko"}
    assert holder[0].features() == set()


@pytest.mark.parametrize("argv", [["--max-epochs", "0"], ["--device", "mps"]])
def test_cm_train_rejects_bad_options(tmp_path, monkeypatch, capsys, argv):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert cli.main(["train", "--arm", "A-raw", *argv]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1
