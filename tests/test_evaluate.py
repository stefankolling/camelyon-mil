"""The stamp-2 gate, the readers of the test labels and the SAP's analyses, on synthetic roots under tmp_path (a real
`git init` repo for the gate; synthetic predictions and labels)."""
import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from helpers import ARMS, c16_labels, copy_root, evaluation_root, git, make_stamp2
from scipy.special import expit

from camelyon_mil import evaluate, features, stats
from camelyon_mil.config import BOOT_SEED, H1_ANCHOR, H2_ANCHOR, H2_CENTRES, TEST_116, project_paths
from camelyon_mil.split import patient_positive

build = evaluation_root


def predictions(paths, arm, s, stage) -> dict[str, tuple[float, float]]:
    with open(paths.runs / "predictions" / f"{arm}.csv", newline="") as f:
        return {r["slide_id"]: (float(r["logit"]), float(r["prob"])) for r in csv.DictReader(f)
                if r["set"] == s and r["stage"] == stage}


def c16_truth(paths, arm="M"):
    with open(paths.sealed / "c16_test_labels.csv", newline="") as f:
        lab = {r["slide_id"]: int(r["class"] != "negative") for r in csv.DictReader(f)}
    pred = predictions(paths, arm, "c16-test", "unadapted")
    ids = sorted(pred)
    return ids, np.array([lab[s] for s in ids]), np.array([pred[s][0] for s in ids])


def c17_truth(paths, arm="M"):
    with open(paths.sealed / "c17_labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    slide = {r["slide_id"]: r["stage"] for r in rows if r["level"] == "slide"}
    patient = {r["slide_id"]: r["stage"] for r in rows if r["level"] == "patient"}
    with open(paths.docs_data / "c17_split.csv", newline="") as f:
        centre = {r["patient_id"]: int(r["center"]) for r in csv.DictReader(f)}
    pred = predictions(paths, arm, "c17-held", "unadapted")
    ids = sorted(pred)
    pat = np.array([s[:11] for s in ids])
    return dict(ids=ids, patient=pat, centre=np.array([centre[p] for p in pat]),
                y=np.array([int(slide[s] in ("micro", "macro")) for s in ids]), eta=np.array([pred[s][0] for s in ids]),
                patient_stage=patient)


# --- frozen_files -------------------------------------------------------------------------------------------------

def test_frozen_files_lists_exactly_the_models_thresholds_adaptation_files_and_predictions(tmp_path):
    paths = build(tmp_path, make_stamp=False)
    (paths.runs / "M" / "history_fold0.csv").write_text("x")
    (paths.runs / "M" / "folds.csv").write_text("x")
    (paths.runs / "predictions" / "M.csv.tmp").write_text("x")
    want = []
    for arm in ARMS:
        want += [f"runs/{arm}/{n}" for n in [*(f"fold{k}.pt" for k in range(5)), *(f"ft_fold{k}.pt" for k in range(5)),
                                             "thresholds.json", "recal.json", "ft_recal.json",
                                             "recal_per_hospital.json", "oof.csv"]]
        want += [f"runs/predictions/{arm}.csv", f"runs/predictions/{arm}.json"]
    assert evaluate.frozen_files(paths) == sorted(want)
    assert "uv.lock" not in evaluate.frozen_files(paths)


# --- check_stamp2 -------------------------------------------------------------------------------------------------

def test_check_stamp2_passes_on_a_clean_stamp(tmp_path):
    paths = build(tmp_path)
    info = evaluate.check_stamp2(paths)
    head = git(paths.root, "rev-parse", "HEAD").stdout.strip()
    assert info["stamp_commit"] == head and info["code_changed"] is False and info["diffstat"] == ""


def test_check_stamp2_fails_without_the_ots_proof(tmp_path):
    paths = build(tmp_path)
    (paths.root / "stamps" / "stamp2" / "MANIFEST.txt.ots").unlink()
    with pytest.raises(evaluate.EvaluationError, match="OpenTimestamps"):
        evaluate.check_stamp2(paths)


def test_check_stamp2_fails_without_a_stamp(tmp_path):
    paths = build(tmp_path, make_stamp=False)
    with pytest.raises(evaluate.EvaluationError, match="no stamp 2"):
        evaluate.check_stamp2(paths)


def test_check_stamp2_fails_on_a_changed_model(tmp_path):
    paths = build(tmp_path)
    (paths.runs / "M" / "fold0.pt").write_bytes(b"retrained")
    with pytest.raises(evaluate.EvaluationError, match="runs/M/fold0.pt: changed since the stamp"):
        evaluate.check_stamp2(paths)


def test_check_stamp2_fails_on_an_unstamped_extra_fold(tmp_path):
    paths = build(tmp_path)
    (paths.runs / "M" / "fold5.pt").write_bytes(b"extra")
    with pytest.raises(evaluate.EvaluationError, match="not stamped: runs/M/fold5.pt"):
        evaluate.check_stamp2(paths)


def test_check_stamp2_fails_when_an_arm_is_missing(tmp_path):
    paths = build(tmp_path, arms=[a for a in ARMS if a != "B-r50"])     # stamped without B-r50
    with pytest.raises(evaluate.EvaluationError, match="runs/B-r50/fold0.pt: missing"):
        evaluate.check_stamp2(paths)


def test_check_stamp2_fails_on_a_file_stamped_but_no_longer_frozen(tmp_path):
    paths = build(tmp_path)
    (paths.runs / "M" / "oof.csv").unlink()
    with pytest.raises(evaluate.EvaluationError, match="runs/M/oof.csv: missing"):
        evaluate.check_stamp2(paths)


def test_changed_evaluation_code_fails_the_gate_unless_allowed_and_recorded(tmp_path):
    paths = build(tmp_path)
    f = paths.root / "src" / "camelyon_mil" / "evaluate.py"
    f.write_text(f.read_text() + "# changed\n")
    with pytest.raises(evaluate.EvaluationError, match="evaluation code changed"):
        evaluate.check_stamp2(paths)
    with pytest.raises(evaluate.EvaluationError, match="reason"):
        evaluate.check_stamp2(paths, allow_code_change=" ")
    info = evaluate.check_stamp2(paths, allow_code_change="a typo in a comment")
    assert info["code_changed"] is True and info["reason"] == "a typo in a comment"
    assert "evaluate.py" in info["diffstat"] and info["changes"] == ["src/camelyon_mil/evaluate.py"]


@pytest.mark.parametrize("module", ["config", "stats", "store"])
def test_the_gate_compares_the_running_code_byte_for_byte(tmp_path, module):
    # the root's working tree equals its commit, but the code running differs from the committed copy
    paths = build(tmp_path, make_stamp=False)
    rel = f"src/camelyon_mil/{module}.py"
    (paths.root / rel).write_bytes((paths.root / rel).read_bytes() + b"\n")
    git(paths.root, "commit", "-qam", "a byte more")
    make_stamp2(paths)
    assert git(paths.root, "status", "--porcelain", "--", "src").stdout == ""
    with pytest.raises(evaluate.EvaluationError, match=rf"code changed.*{module}.py \(the running module\)"):
        evaluate.check_stamp2(paths)
    info = evaluate.check_stamp2(paths, allow_code_change="a trailing newline")
    assert info["code_changed"] is True and info["changes"] == [f"{rel} (the running module)"]
    assert f"{rel}: the running module" in info["diffstat"] and "sha256" in info["diffstat"]


def test_an_untracked_module_fails_the_gate_and_other_untracked_files_are_recorded(tmp_path):
    paths = build(tmp_path)
    (paths.root / "src" / "camelyon_mil" / "notes.txt").write_text("not code")
    assert evaluate.check_stamp2(paths)["code_changed"] is False
    res = evaluate.run(paths, n_boot=5)
    assert "?? src/camelyon_mil/notes.txt" in res["changes_since_stamp"].splitlines()
    (paths.root / "src" / "camelyon_mil" / "sub").mkdir()
    (paths.root / "src" / "camelyon_mil" / "sub" / "extra.py").write_text("x = 1\n")
    with pytest.raises(evaluate.EvaluationError, match=r"sub/extra.py \(untracked\)"):
        evaluate.check_stamp2(paths)
    info = evaluate.check_stamp2(paths, allow_code_change="a scratch module")
    assert info["changes"] == ["src/camelyon_mil/sub/extra.py (untracked)"]


def _package_imports(module: str) -> set[str]:
    """The camelyon_mil modules a module imports: from camelyon_mil import x, from camelyon_mil.x import ..., import
    camelyon_mil.x, from . import x, from .x import ...; at any depth of the module (functions included)."""
    tree = ast.parse((Path(evaluate.__file__).parent / f"{module}.py").read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if (node.level == 1 and not mod) or (node.level == 0 and mod == "camelyon_mil"):
                found |= {a.name for a in node.names}
            elif node.level == 1:
                found.add(mod.split(".")[0])
            elif node.level == 0 and mod.startswith("camelyon_mil."):
                found.add(mod.split(".")[1])
            else:
                assert node.level == 0, f"{module}: a relative import above the package"
        elif isinstance(node, ast.Import):
            found |= {a.name.split(".")[1] for a in node.names if a.name.startswith("camelyon_mil.")}
    return found


def test_the_gate_covers_every_module_the_evaluation_imports():
    seen, todo = set(), ["evaluate"]
    while todo:
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo += sorted(_package_imports(m))
    gated = {Path(rel).stem for rel in evaluate.EVAL_CODE}
    assert seen <= gated, f"not gated: {sorted(seen - gated)}"
    assert seen == gated                                         # and nothing gated that the evaluation does not run
    assert not gated & {"cli", "__init__", "explain", "report"}
    assert all(evaluate.running_file(rel).name == Path(rel).name for rel in evaluate.EVAL_CODE)


def test_the_gate_needs_the_evaluation_code_in_the_stamp_commit(tmp_path):
    paths = build(tmp_path, make_stamp=False)
    git(paths.root, "rm", "-q", "--cached", "src/camelyon_mil/stats.py")
    git(paths.root, "commit", "-qm", "drop stats")
    make_stamp2(paths)
    with pytest.raises(evaluate.EvaluationError, match="not in the stamp's commit"):
        evaluate.check_stamp2(paths)


# --- the labels stay closed before the gate -----------------------------------------------------------------------

def test_run_on_a_failing_gate_raises_before_any_label_file_is_needed(tmp_path):
    paths = build(tmp_path, make_stamp=False, labels=False)
    assert not paths.sealed.exists()
    with pytest.raises(evaluate.EvaluationError, match="no stamp 2"):
        evaluate.run(paths, n_boot=5)
    assert not (paths.runs / "results").exists()


def test_the_label_readers_refuse_before_the_gate_without_opening_the_files(tmp_path):
    paths = project_paths(tmp_path)
    (paths.sealed / "c16_test_labels.csv").mkdir(parents=True)     # opening it would raise IsADirectoryError
    (paths.sealed / "c17_labels.csv").mkdir(parents=True)
    with pytest.raises(evaluate.EvaluationError, match="check_stamp2"):
        evaluate.read_c16_test_labels(paths)
    with pytest.raises(evaluate.EvaluationError, match="check_stamp2"):
        evaluate.read_c17_labels(paths)


def test_the_label_readers_after_the_gate(tmp_path):
    paths = build(tmp_path)
    evaluate.check_stamp2(paths)
    c16 = evaluate.read_c16_test_labels(paths)
    assert len(c16) == 129 and {v[1] for v in c16.values()} == {"negative", "micro", "macro"}
    assert all(y == int(cls != "negative") for y, cls, _ in c16.values())
    slides, patients = evaluate.read_c17_labels(paths)
    assert len(slides) == 5 * 4 * 5 and len(patients) == 20
    assert slides["patient_000_node_0"] == "macro" and patients["patient_000"] == "pN1"


# --- the vectorised statistics equal stats on the resampled arrays ------------------------------------------------

def test_auc_and_rates_from_counts_equal_stats_on_the_resampled_arrays():
    rng = np.random.default_rng(3)
    y = (rng.random(60) < 0.4).astype(int)
    s = np.round(rng.normal(size=60) + y, 1)                 # ties
    s[:3] = [np.inf, -np.inf, np.inf]
    idx = stats.stratified_indices(y, 50, 1)
    counts = evaluate._counts(idx, len(y))
    got = evaluate._auc_draws(counts, y, s)
    want = [stats.auc(y[i], s[i]) for i in idx]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    p = expit(np.clip(s, -50, 50))
    sens = evaluate._rate_draws(counts[:, y == 1], p[y == 1] >= 0.6)
    spec = evaluate._rate_draws(counts[:, y == 0], p[y == 0] < 0.6)
    np.testing.assert_allclose(sens, [stats.sens_spec(y[i], p[i], 0.6)[0] for i in idx], atol=1e-12)
    np.testing.assert_allclose(spec, [stats.sens_spec(y[i], p[i], 0.6)[1] for i in idx], atol=1e-12)
    one_class = evaluate._counts([np.flatnonzero(y == 0)], len(y))
    assert np.isnan(evaluate._auc_draws(one_class, y, s)[0])


def test_calibration_from_counts_equals_stats_calibration_on_the_resampled_arrays():
    rng = np.random.default_rng(5)
    n = 40
    lp = rng.normal(0.0, 20.0, size=n)                       # |lp| > 20 for some: no clipping (deviations entry 8)
    p = expit(lp)
    y = (rng.random(n) < expit(0.3 * lp)).astype(int)
    order = np.argsort(lp)
    y[order[:12]], y[order[-12:]] = 0, 1
    assert (np.abs(lp) > 20).sum() >= 3
    draws = [rng.integers(0, n, size=n) for _ in range(60)]
    draws += [np.r_[order[:12], order[-12:]], order[-12:], np.flatnonzero(y == 1), order[[0, 1, -1]]]
    counts = evaluate._counts(draws, n)
    got = evaluate._calibration_from_counts(counts, y, lp, p, block=7)
    for k in ("intercept", "slope", "brier"):
        want = np.array([stats.calibration(y[i], lp[i], p[i])[k] for i in draws])
        assert np.array_equal(np.isnan(got[k]), np.isnan(want)), k
        np.testing.assert_allclose(got[k][~np.isnan(want)], want[~np.isnan(want)], rtol=0, atol=1e-8)
    assert np.isnan(got["slope"][60]) and not np.isnan(got["intercept"][60])    # separated: only the slope is nan
    assert np.isnan(got["intercept"][61]) and np.isnan(got["intercept"][62])    # one class
    from test_stats import _statsmodels_calibration
    defined = [k for k in range(60) if not np.isnan(got["slope"][k])][:5]
    assert len(defined) >= 3
    for k in defined:                                    # and an independent fit (statsmodels) on the linear predictor
        np.testing.assert_allclose((got["intercept"][k], got["slope"][k]),
                                   _statsmodels_calibration(y[draws[k]], lp[draws[k]]), rtol=0, atol=1e-6)


# --- the end-to-end run -------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    paths = build(tmp_path_factory.mktemp("e2e"))
    return paths, evaluate.run(paths, n_boot=200)


def test_h1_is_the_auc_of_m_on_c16_test_with_its_bootstrap_and_delong(e2e):
    paths, res = e2e
    ids, y, eta = c16_truth(paths)
    h1 = res["h1"]
    assert h1["auc"]["point"] == stats.auc(y, eta)
    boot = stats.bootstrap(stats.auc, stats.stratified_indices(y, 200, BOOT_SEED), y, eta)
    assert (h1["auc"]["lo"], h1["auc"]["hi"]) == (boot.lo, boot.hi)
    assert h1["met"] is (boot.lo > H1_ANCHOR) and h1["met"] is True and h1["anchor"] == H1_ANCHOR
    assert tuple(h1["delong"][k] for k in ("point", "lo", "hi")) == stats.delong(y, eta)
    assert h1["n"] == 129 and h1["n_pos"] == 49 and h1["n_neg"] == 80


def test_h2_is_decided_when_h1_is_met_and_uses_only_centres_1_3_4(e2e):
    paths, res = e2e
    t = c17_truth(paths)
    h2m = np.isin(t["centre"], H2_CENTRES)
    h2 = res["h2"]
    assert h2["status"] == "tested" and h2["met"] is (h2["auc"]["lo"] > H2_ANCHOR)
    assert h2["auc"]["point"] == stats.auc(t["y"][h2m], t["eta"][h2m])
    assert h2["auc"]["point"] != stats.auc(t["y"], t["eta"])               # centres 0 and 2 rank the wrong way
    assert h2["n"] == int(h2m.sum()) and h2["n_patients"] == len(set(t["patient"][h2m]))
    sl = res["slide_level"]["M"]["unadapted"]
    assert sl["c17-h2"]["n"] == int(h2m.sum()) and sl["c17-h2"]["auc"]["point"] == h2["auc"]["point"]
    # the slide-level bootstrap beside it ignores patients: stratified by class on the C17-H2 slides
    yb, eb = t["y"][h2m], t["eta"][h2m]
    boot = stats.bootstrap(stats.auc, stats.stratified_indices(yb, 200, BOOT_SEED), yb, eb)
    assert (h2["slide_bootstrap"]["lo"], h2["slide_bootstrap"]["hi"]) == (boot.lo, boot.hi)
    # the patient bootstrap: C17-held's draw restricted to the C17-H2 slides
    draw = stats.cluster_indices(t["patient"], t["centre"], 200, BOOT_SEED)
    vals = np.array([stats.auc(t["y"][i[h2m[i]]], t["eta"][i[h2m[i]]]) for i in draw])
    assert (h2["auc"]["lo"], h2["auc"]["hi"]) == pytest.approx(stats.percentile_ci(vals[~np.isnan(vals)]), abs=1e-12)
    assert h2["auc"]["n_undefined"] == int(np.isnan(vals).sum())
    assert h2["auc"]["lo"] < h2["auc"]["hi"]


def test_the_patient_score_is_the_max_of_the_node_scores(e2e):
    paths, res = e2e
    t = c17_truth(paths)
    pats = sorted(set(t["patient"]))
    mx = np.array([t["eta"][t["patient"] == p].max() for p in pats])
    mean = np.array([t["eta"][t["patient"] == p].mean() for p in pats])
    yp = np.array([int(patient_positive(t["patient_stage"][p])) for p in pats])
    got = res["patient_level"]["M"]["unadapted"]["c17-held"]
    assert got["auc"]["point"] == stats.auc(yp, mx) and stats.auc(yp, mx) != stats.auc(yp, mean)
    assert got["n"] == len(pats)
    h2p = np.array([int(p[8:]) // 20 in H2_CENTRES for p in pats])            # patient_<centre * 20 + j>
    assert res["patient_level"]["M"]["unadapted"]["c17-h2"]["auc"]["point"] == stats.auc(yp[h2p], mx[h2p])
    t_triage = json.loads((paths.runs / "M" / "thresholds.json").read_text())["triage"]
    assert got["sens_triage"]["point"] == pytest.approx(np.mean(expit(mx[yp == 1]) >= t_triage))


def test_every_arm_difference_uses_the_same_resamples(e2e):
    paths, res = e2e
    ids, y, e_m = c16_truth(paths, "M")
    _, _, e_a = c16_truth(paths, "A-raw")
    draw = stats.stratified_indices(y, 200, BOOT_SEED)
    diffs = [stats.auc(y[i], e_m[i]) - stats.auc(y[i], e_a[i]) for i in draw]
    got = res["arms"]["M minus A-raw"]["unadapted"]["c16-test"]["auc"]
    assert got["point"] == pytest.approx(stats.auc(y, e_m) - stats.auc(y, e_a), abs=1e-15)
    assert (got["lo"], got["hi"]) == pytest.approx(stats.percentile_ci(diffs), abs=1e-12)
    t, ta = c17_truth(paths, "A-mac"), c17_truth(paths, "M")
    h2m = np.isin(t["centre"], H2_CENTRES)
    draw17 = stats.cluster_indices(t["patient"], t["centre"], 200, BOOT_SEED)
    d17 = np.array([stats.auc(t["y"][j], t["eta"][j]) - stats.auc(t["y"][j], ta["eta"][j])
                    for j in (i[h2m[i]] for i in draw17)])
    got17 = res["arms"]["A-mac minus M"]["unadapted"]["c17-h2"]["auc"]
    assert (got17["lo"], got17["hi"]) == pytest.approx(stats.percentile_ci(d17[~np.isnan(d17)]), abs=1e-12)
    assert got17["n_undefined"] == int(np.isnan(d17).sum())
    assert set(res["arms"]) >= {"M minus A-raw", "A-mac minus A-raw", "A-mac minus M", "M minus B-mean",
                                "A-raw minus B-r50", *ARMS}


def test_test_116_is_left_out_with_its_own_draw(e2e):
    paths, res = e2e
    ids, y, eta = c16_truth(paths)
    keep = np.array([s != TEST_116 for s in ids])
    r = res["test_116"]
    assert r["n"] == 128
    boot = stats.bootstrap(stats.auc, stats.stratified_indices(y[keep], 200, BOOT_SEED), y[keep], eta[keep])
    assert (r["auc"]["point"], r["auc"]["lo"], r["auc"]["hi"]) == (boot.point, boot.lo, boot.hi)


def test_no_technical_failures_is_recorded(e2e):
    _, res = e2e
    assert res["worst_case"] == "no technical failures"
    assert res["counts"]["c16-test"]["failed"] == 0 and res["counts"]["c17-held"]["failed"] == 0


def test_every_descriptive_analysis_is_there(e2e):
    paths, res = e2e
    sl = res["slide_level"]
    for arm in ARMS:
        assert set(sl[arm]) == {"unadapted", "recalibrated", "fine-tuned"}
        assert set(sl[arm]["unadapted"]) == {"c16-test", "c16-test-centre0", "c16-test-centre1", "c17-held", "c17-h2",
                                             *(f"c17-held-centre{c}" for c in range(5))}
        assert set(sl[arm]["recalibrated"]) == set(sl[arm]["unadapted"]) - {"c16-test", "c16-test-centre0",
                                                                             "c16-test-centre1"}
        for stat in ("auc", "sens_triage", "spec_triage", "sens_flagging", "spec_flagging", "intercept", "slope",
                     "brier"):
            assert {"point", "lo", "hi", "n_undefined", "flagged"} <= set(sl[arm]["unadapted"]["c16-test"][stat])
        assert {"sens_triage_micro", "sens_triage_macro"} <= set(sl[arm]["fine-tuned"]["c17-held"])
        assert set(res["adaptation"][arm]) == {"recalibrated minus unadapted", "fine-tuned minus unadapted",
                                               "fine-tuned minus recalibrated"}
        assert set(res["patient_level"][arm]) == {"unadapted", "recalibrated", "fine-tuned"}
        assert set(res["patient_level"][arm]["fine-tuned"]) == {"c17-held", "c17-h2",
                                                                *(f"c17-held-centre{c}" for c in range(5))}
    # the thresholds per stage: recalibrated from recal.json
    t = c17_truth(paths)
    pred = predictions(paths, "M", "c17-held", "recalibrated")
    p = np.array([pred[s][1] for s in t["ids"]])
    eta = 0.2 + 0.8 * np.array([pred[s][0] for s in t["ids"]])          # M's recal.json: a 0.2, b 0.8
    assert sl["M"]["recalibrated"]["c17-held"]["sens_triage"]["point"] == stats.sens_spec(t["y"], p, 0.35)[0]
    cal = stats.calibration(t["y"], eta, p)
    assert sl["M"]["recalibrated"]["c17-held"]["intercept"]["point"] == cal["intercept"]
    assert sl["M"]["recalibrated"]["c17-held"]["slope"]["point"] == cal["slope"]
    assert sl["M"]["recalibrated"]["c17-held"]["brier"]["point"] == float(np.mean((p - t["y"]) ** 2))
    # recalibration cannot change the AUC
    diff = res["adaptation"]["M"]["recalibrated minus unadapted"]["c17-held"]["auc"]
    assert (diff["point"], diff["lo"], diff["hi"]) == (0.0, 0.0, 0.0)
    assert res["recalibration_method"]["M"] == {"recalibrated": "ml", "fine-tuned": "firth"}
    assert res["deviations"][0]["sap_section"] == "§6.6 (2) and (3)"
    itc = res["itc_positive_slide"]["M"]
    assert set(itc) == {"unadapted", "recalibrated", "fine-tuned"}
    y_itc = np.array([int(s in ("itc", "micro", "macro")) for s in
                      (evaluate_slide_stages(paths)[i] for i in t["ids"])])
    assert itc["unadapted"]["c17-held"]["auc"]["point"] == stats.auc(y_itc, t["eta"])
    assert set(res["itc_positive_patient"]["M"]) == {"unadapted", "recalibrated", "fine-tuned"}
    ph = res["per_hospital_recalibration"]
    assert ph["fallback_centres"] == {"recalibrated": [2], "fine-tuned": [4]}
    assert set(ph["M"]["recalibrated"]) == {"c17-held", *(f"c17-held-centre{c}" for c in range(5))}
    hm = res["hospital_mapping"]["M"]["unadapted"]
    assert set(hm) == {"c17-held-centres134", "c17-held-centres034", "c17-held-centres014"}
    m034 = np.isin(t["centre"], (0, 3, 4))
    assert hm["c17-held-centres034"]["auc"]["point"] == stats.auc(t["y"][m034], t["eta"][m034])
    assert res["n_boot"] == 200 and res["n_boot_override"] is True and res["stamp"]["code_changed"] is False
    assert res["changes_since_stamp"] == ""
    # no probability of the synthetic scores saturates: no tie for the linear predictor to break
    assert res["probability_ties"]["M"]["unadapted"] == {
        "c16-test": {"n": 129, "prob_1": 0, "prob_0": 0, "ties_broken": 0},
        "c17-held": {"n": 75, "prob_1": 0, "prob_0": 0, "ties_broken": 0}}
    assert set(res["probability_ties"]["A-mac"]["fine-tuned"]) == {"c17-held"}


def test_the_tie_count_finds_saturated_probabilities_whose_logits_differ():
    eta = np.array([40.0, 50.0, 40.0, 1.0, -800.0, -900.0])
    p = expit(eta)
    assert evaluate._saturated(eta, p) == {"n": 6, "prob_1": 3, "prob_0": 2, "ties_broken": 5}
    eta = np.array([40.0, 40.0, 1.0])
    assert evaluate._saturated(eta, expit(eta)) == {"n": 3, "prob_1": 2, "prob_0": 0, "ties_broken": 0}


def evaluate_slide_stages(paths):
    with open(paths.sealed / "c17_labels.csv", newline="") as f:
        return {r["slide_id"]: r["stage"] for r in csv.DictReader(f) if r["level"] == "slide"}


def test_the_result_files(e2e):
    paths, res = e2e
    out = paths.runs / "results"
    saved = json.loads((out / "results.json").read_text())
    assert saved["h1"] == json.loads(json.dumps(res["h1"]))
    tables = {p.name for p in (out / "tables").glob("*.csv")}
    assert {"hypotheses.csv", "slide_level.csv", "patient_level.csv", "adaptation.csv", "adaptation_appendix.csv",
            "arms.csv", "counts.csv", "roc_curves.csv", "calibration_curves.csv"} <= tables
    # §7.3 (5): M's adaptation rows in adaptation.csv, the other arms' in the appendix table
    with open(out / "tables" / "adaptation.csv", newline="") as f:
        main = list(csv.DictReader(f))
    with open(out / "tables" / "adaptation_appendix.csv", newline="") as f:
        appendix = list(csv.DictReader(f))
    assert {r["arm"] for r in main} == {"M"} and {r["arm"] for r in appendix} == set(ARMS) - {"M"}
    assert len(main) == 3 * 2 * len(evaluate.ADAPT_STATS) and len(appendix) == 4 * len(main)
    started = (out / "STARTED").read_text()
    assert f"stamp commit: {res['stamp']['stamp_commit']}" in started
    assert f"code commit: {res['code_commit']}" in started
    assert started.startswith(f"started: {res['started']}")
    with open(out / "tables" / "slide_level.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if (r["arm"], r["stage"], r["set"], r["statistic"]) == ("M", "unadapted", "c16-test",
                                                                                         "auc"))
    assert float(row["point"]) == res["h1"]["auc"]["point"] and row["analysis"] == "slide_level"
    with open(out / "tables" / "calibration_curves.csv", newline="") as f:
        curve = [r for r in csv.DictReader(f) if (r["arm"], r["stage"], r["set"]) == ("M", "unadapted", "c16-test")]
    assert len(curve) == 101 and float(curve[0]["p"]) == 0.0 and float(curve[-1]["p"]) == 1.0
    with open(out / "tables" / "roc_curves.csv", newline="") as f:
        roc = list(csv.DictReader(f))
    assert {r["level"] for r in roc} == {"slide", "patient"}
    m16 = [r for r in roc if (r["arm"], r["stage"], r["set"], r["level"]) == ("M", "unadapted", "c16-test", "slide")]
    fpr, tpr = np.array([float(r["fpr"]) for r in m16]), np.array([float(r["tpr"]) for r in m16])
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
    assert np.trapezoid(tpr, fpr) == pytest.approx(res["h1"]["auc"]["point"], abs=1e-12)


def test_h2_is_not_tested_when_h1_fails(tmp_path):
    paths = build(tmp_path, c16_strength=0.0)                  # random C16-test scores
    res = evaluate.run(paths, n_boot=40)
    assert res["h1"]["met"] is False
    assert res["h2"]["status"] == "not tested" and res["h2"]["met"] is None and res["h2"]["label"] == "descriptive"
    assert res["h2"]["auc"]["point"] is not None


def test_the_worst_case_scores_a_failed_positive_lowest(tmp_path):
    positive = next(s for s, (cls, _) in c16_labels()[0].items() if cls == "macro")
    paths = build(tmp_path, drop=(positive,))
    res = evaluate.run(paths, n_boot=40)
    assert res["counts"]["c16-test"]["failed"] == 1 and res["h1"]["n"] == 128
    worst = res["worst_case"]["h1"]
    assert worst["n"] == 129 and worst["auc"]["point"] < res["h1"]["auc"]["point"]
    _, y, eta = c16_truth(paths)
    assert res["h1"]["auc"]["point"] == stats.auc(y, eta)
    assert worst["auc"]["point"] == stats.auc(np.r_[y, 1], np.r_[eta, -np.inf])
    assert res["worst_case"]["h2"]["n"] == res["h2"]["n"]                       # no C17 failure


def held_out_patients(paths) -> dict[str, tuple[int, int]]:
    """patient_id → (positive, centre) of every held-out patient, from the synthetic split and labels."""
    with open(paths.docs_data / "c17_split.csv", newline="") as f:
        held = {r["patient_id"]: int(r["center"]) for r in csv.DictReader(f) if r["role"] == "held-out"}
    with open(paths.sealed / "c17_labels.csv", newline="") as f:
        stage = {r["slide_id"]: r["stage"] for r in csv.DictReader(f) if r["level"] == "patient"}
    return {p: (int(patient_positive(stage[p])), c) for p, c in sorted(held.items())}


@pytest.mark.parametrize("drop", [
    ("patient_000_node_2",),                        # the review's case: a negative node of a positive patient
    ("patient_060_node_2", "patient_081_node_0"),   # H2 centres 3 and 4: a negative node and a macro node
], ids=["review", "h2"])
def test_a_failed_c17_node_leaves_the_patient_their_other_nodes_and_the_worst_case_is_never_better(tmp_path, drop):
    paths = build(tmp_path, drop=drop)
    res = evaluate.run(paths, n_boot=40)
    failed_patients = {s[:11] for s in drop}
    h2_failed = {p for p in failed_patients if int(p[8:]) // 20 in H2_CENTRES}
    for set_name, n in (("c17-held", len(failed_patients)), ("c17-h2", len(h2_failed))):
        c = res["counts"][set_name]
        assert c["patients_with_a_failed_node"] == n and c["patients_without_a_scored_node"] == 0
    assert res["counts"]["c17-held"]["failed"] == len(drop)
    # the main analysis: the patient keeps their other nodes; the patient score is the max of the scored nodes
    t = c17_truth(paths)
    pats = sorted(set(t["patient"]))
    assert failed_patients <= set(pats) and len(pats) == 15
    for p in failed_patients:
        assert (t["patient"] == p).sum() == 5 - sum(s[:11] == p for s in drop)
    mx = np.array([t["eta"][t["patient"] == p].max() for p in pats])
    truth = held_out_patients(paths)
    yp = np.array([truth[p][0] for p in pats])
    h2p = np.array([truth[p][1] in H2_CENTRES for p in pats])
    main = res["patient_level"]["M"]["unadapted"]
    assert main["c17-held"]["auc"]["point"] == stats.auc(yp, mx)
    # the worst case: a patient with a failed node is misclassified, whatever their other nodes score (deviation 2)
    worst_score = np.array([(-np.inf if y else np.inf) if p in failed_patients else s
                            for p, y, s in zip(pats, yp, mx, strict=True)])
    wp = res["worst_case"]["patient_level"]
    for set_name, k in (("c17-held", np.ones(len(pats), bool)), ("c17-h2", h2p)):
        assert wp[set_name]["auc"]["point"] == stats.auc(yp[k], worst_score[k])
        assert wp[set_name]["auc"]["point"] <= main[set_name]["auc"]["point"]
        assert wp[set_name]["sens_triage"]["point"] <= main[set_name]["sens_triage"]["point"]
        assert wp[set_name]["spec_triage"]["point"] <= main[set_name]["spec_triage"]["point"]
        assert wp[set_name]["patients_with_a_failed_node"] == int(np.isin(pats, list(failed_patients))[k].sum())
    # H2 at slide level: the failed slides misclassified, never better than the main analysis
    wh2 = res["worst_case"]["h2"]
    assert wh2["n"] == res["h2"]["n"] + sum(int(s[8:11]) // 20 in H2_CENTRES for s in drop)
    assert wh2["n_failed"] == wh2["n"] - res["h2"]["n"]
    assert wh2["auc"]["point"] <= res["h2"]["auc"]["point"]
    assert res["worst_case"]["h1"]["n_failed"] == 0


def test_a_run_that_reached_the_labels_counts_as_a_run(tmp_path):
    paths = build(tmp_path)
    labels = paths.sealed / "c17_labels.csv"
    full = labels.read_text()
    labels.write_text("".join(line for line in full.splitlines(keepends=True)
                              if not line.startswith("patient_000,patient,")))
    with pytest.raises(evaluate.EvaluationError, match="without a patient-level stage"):
        evaluate.run(paths, n_boot=5)
    out = paths.runs / "results"
    assert (out / "STARTED").is_file() and not (out / "results.json").exists()
    with pytest.raises(evaluate.EvaluationError, match="runs/results/STARTED exists.*--force"):
        evaluate.run(paths, n_boot=5)
    labels.write_text(full)
    res = evaluate.run(paths, n_boot=5, rerun_reason="a patient row was missing from the labels file")
    assert res["rerun"] is True and res["rerun_reason"] == "a patient row was missing from the labels file"
    kept = paths.root / res["previous_results"]
    assert (kept / "STARTED").is_file() and not (kept / "results.json").exists()
    row = res["deviations"][-1]
    assert row["sap_section"] == "§3.6" and "not finished" in row["consequence"]
    assert (out / "STARTED").is_file() and (out / "results.json").is_file()


def _patient_worst_case(paths, drop):
    """By hand: every held-out patient's (positive, centre, main score, worst-case score). The main score is the max
    of the scored nodes (nan without one); the worst case misclassifies a patient with a failed node (deviation 2)."""
    t = c17_truth(paths)
    failed = {s[:11] for s in drop}
    rows = {}
    for p, (y, c) in held_out_patients(paths).items():
        k = t["patient"] == p
        main = t["eta"][k].max() if k.any() else np.nan
        rows[p] = (y, c, main, (-np.inf if y else np.inf) if p in failed else main)
    return rows


def test_a_failed_node_of_a_negative_patient_makes_that_patient_a_false_positive_in_the_worst_case(tmp_path):
    drop = ("patient_020_node_1",)                        # centre 1 (H2), a negative patient (pN0)
    paths = build(tmp_path, drop=drop)
    res = evaluate.run(paths, n_boot=40)
    rows = _patient_worst_case(paths, drop)
    assert rows["patient_020"][0] == 0 and rows["patient_020"][1] in H2_CENTRES
    assert rows["patient_020"][3] == np.inf and np.isfinite(rows["patient_020"][2])    # kept 4 nodes in the main
    t_triage = json.loads((paths.runs / "M" / "thresholds.json").read_text())["triage"]
    main, worst = res["patient_level"]["M"]["unadapted"], res["worst_case"]["patient_level"]
    for set_name, keep in (("c17-held", lambda c: True), ("c17-h2", lambda c: c in H2_CENTRES)):
        sel = [r for r in rows.values() if keep(r[1])]
        y = np.array([r[0] for r in sel])
        s_main, s_worst = np.array([r[2] for r in sel]), np.array([r[3] for r in sel])
        w, m = worst[set_name], main[set_name]
        assert w["patients_with_a_failed_node"] == 1 and w["n"] == m["n"] == len(sel)
        assert m["auc"]["point"] == stats.auc(y, s_main)
        assert w["auc"]["point"] == stats.auc(y, s_worst) < stats.auc(y, s_main)      # +inf: above every positive
        assert w["auc"]["point"] <= m["auc"]["point"]
        # specificity at triage: the patient counts as flagged (probability 1), a false positive
        assert expit(s_worst[[r is rows["patient_020"] for r in sel]]) == 1.0
        assert w["spec_triage"]["point"] == pytest.approx(np.mean(expit(s_worst[y == 0]) < t_triage), abs=1e-15)
        assert w["spec_triage"]["point"] <= m["spec_triage"]["point"]


def test_a_positive_patient_with_every_node_failed_leaves_the_main_analysis_and_is_missed_in_the_worst_case(tmp_path):
    drop = tuple(f"patient_022_node_{n}" for n in range(5))   # centre 1 (H2), a positive patient (pN1)
    paths = build(tmp_path, drop=drop)
    res = evaluate.run(paths, n_boot=40)
    rows = _patient_worst_case(paths, drop)
    assert rows["patient_022"][0] == 1 and np.isnan(rows["patient_022"][2]) and rows["patient_022"][3] == -np.inf
    for set_name in ("c17-held", "c17-h2"):
        c = res["counts"][set_name]
        assert c["patients_without_a_scored_node"] == 1 and c["patients_with_a_failed_node"] == 1
        assert c["patients_scored"] == c["patients"] - 1 and c["failed"] == 5
    main, worst = res["patient_level"]["M"]["unadapted"], res["worst_case"]["patient_level"]
    for set_name, keep in (("c17-held", lambda c: True), ("c17-h2", lambda c: c in H2_CENTRES)):
        sel = [r for r in rows.values() if keep(r[1])]
        scored = [r for r in sel if np.isfinite(r[2])]
        assert main[set_name]["n"] == len(scored) == len(sel) - 1          # the main analysis drops the patient
        assert main[set_name]["auc"]["point"] == stats.auc(np.array([r[0] for r in scored]),
                                                           np.array([r[2] for r in scored]))
        w = worst[set_name]
        assert w["n"] == len(sel) and w["n_pos"] == main[set_name]["n_pos"] + 1   # the worst case keeps it, missed
        assert w["patients_with_a_failed_node"] == 1 and w["n_failed"] == 5
        assert w["auc"]["point"] == stats.auc(np.array([r[0] for r in sel]), np.array([r[3] for r in sel]))
        assert w["auc"]["point"] <= main[set_name]["auc"]["point"]
        assert w["sens_triage"]["point"] <= main[set_name]["sens_triage"]["point"]
    assert res["worst_case"]["h2"]["n"] == res["h2"]["n"] + 5
    assert res["worst_case"]["h2"]["auc"]["point"] <= res["h2"]["auc"]["point"]


# --- the frozen chain (check_frozen; deviations entries 6, 7, 9) ---------------------------------------------------

def _predictions_rows(paths, arm):
    with open(paths.runs / "predictions" / f"{arm}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _write_predictions(paths, arm, rows):
    with open(paths.runs / "predictions" / f"{arm}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_check_frozen_passes_on_the_consistent_chain(frozen_chain):
    assert evaluate.check_frozen(frozen_chain) == []


def test_check_frozen_opens_no_sealed_label(frozen_chain, tmp_path):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    for name in ("c16_test_labels.csv", "c17_labels.csv"):
        (paths.sealed / name).unlink()
        (paths.sealed / name).mkdir()                       # opening it would raise IsADirectoryError
    assert evaluate.check_frozen(paths) == []
    assert not paths.manifest.resolve().is_relative_to(paths.sealed.resolve())


def test_check_frozen_refuses_a_tampered_thresholds_json(frozen_chain, tmp_path):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    f = paths.runs / "M" / "thresholds.json"
    th = json.loads(f.read_text())
    th["triage"] = float(np.nextafter(th["triage"], 0))     # one float below: still refused
    f.write_text(json.dumps(th))
    problems = evaluate.check_frozen(paths)
    assert problems == ["runs/M/thresholds.json: triage is not what runs/M/oof.csv and the CAMELYON16 training labels "
                        "give (SAP §6.5)"]
    assert repr(th["triage"]) not in problems[0]


def test_check_frozen_refuses_a_recal_json_from_another_fit(frozen_chain, tmp_path):
    from camelyon_mil import adapt
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    rows = [r for r in _predictions_rows(paths, "A-raw") if (r["set"], r["stage"]) == ("c17-adapt", "unadapted")]
    labels = {r["slide_id"]: r["y"] for r in adapt.read_adaptation_labels(paths)}
    other = adapt.recalibrate([float(r["logit"]) for r in rows[1:]], [labels[r["slide_id"]] for r in rows[1:]])
    f = paths.runs / "A-raw" / "recal.json"
    rec = json.loads(f.read_text())
    f.write_text(json.dumps(rec | {k: other[k] for k in ("a", "b", "triage", "flagging")}))
    # the predictions follow the new a, b, so the files agree with one another but not with the refit
    pred = _predictions_rows(paths, "A-raw")
    for r in pred:
        if r["stage"] == "recalibrated":
            r["prob"] = repr(float(expit(other["a"] + other["b"] * float(r["logit"]))))
    _write_predictions(paths, "A-raw", pred)
    assert evaluate.check_frozen(paths) == [
        "runs/A-raw/recal.json: a or b is not the fit to the c17-adapt logits of runs/predictions/A-raw.csv and the "
        "adaptation labels (SAP §6.6)"]
    f.write_text(json.dumps(rec | {"n_used": rec["n_used"] - 1}))
    _write_predictions(paths, "A-raw", _predictions_rows(frozen_chain, "A-raw"))
    assert evaluate.check_frozen(paths) == [
        "runs/A-raw/recal.json: n_used, n_failed, failed_by_stage or macenko_fallback is not what "
        "runs/predictions/A-raw.csv and .json record for c17-adapt (deviations 6, 7)"]


def test_check_frozen_refuses_an_ft_recal_json_with_another_method(frozen_chain, tmp_path):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    f = paths.runs / "B-mean" / "ft_recal.json"
    rec = json.loads(f.read_text())
    f.write_text(json.dumps(rec | {"method": "ml" if rec["method"] == "firth" else "firth"}))
    assert evaluate.check_frozen(paths) == [
        "runs/B-mean/ft_recal.json: its method, thresholds or class counts are not those of the refit on the "
        "c17-adapt logits of runs/predictions/B-mean.csv (SAP §6.6)"]


@pytest.mark.parametrize("arm, s, stage, models", [("B-r50", "c16-test", "unadapted", "fold"),
                                                   ("A-mac", "c17-held", "fine-tuned", "ft_fold"),
                                                   ("A-mac", "c16-test", "unadapted", "fold")])
def test_the_spot_rescore_refuses_an_edited_predictions_row(frozen_chain, tmp_path, arm, s, stage, models):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    rows = _predictions_rows(paths, arm)
    first = min(r["slide_id"] for r in rows if r["set"] == s)
    recal = {"fine-tuned": json.loads((paths.runs / arm / "ft_recal.json").read_text())}
    for r in rows:
        if (r["set"], r["stage"], r["slide_id"]) == (s, stage, first):
            z = float(r["logit"]) + 1e-6
            r["logit"] = repr(z)
            eta = z if stage == "unadapted" else recal[stage]["a"] + recal[stage]["b"] * z
            r["prob"] = repr(float(expit(eta)))             # the row stays self-consistent: only the re-score sees it
    _write_predictions(paths, arm, rows)
    assert evaluate.check_frozen(paths) == [
        f"runs/{arm}/{models}*.pt: re-scoring the first {s} slide on the CPU does not give its {stage} row of "
        f"runs/predictions/{arm}.csv"]


def test_the_spot_rescore_respects_the_macenko_fallback(frozen_chain):
    from conftest import CHAIN_MACENKO
    rows = _predictions_rows(frozen_chain, "A-mac")
    firsts = {s: min(r["slide_id"] for r in rows if r["set"] == s) for s in ("c16-test", "c17-held", "c17-adapt")}
    assert set(firsts.values()) <= set(CHAIN_MACENKO)             # every set's spot slide took the fallback
    assert CHAIN_MACENKO[firsts["c17-held"]] == "failed-no-dataset"   # without the fallback: no features to read
    arms = evaluate.load_frozen(frozen_chain)
    files = {ds: features.feature_files(frozen_chain, ds) for ds in ("c16", "c17")}
    evaluate._check_rescore(frozen_chain, arms["A-mac"], files)


def test_load_frozen_refuses_a_companion_that_is_not_the_predictions(tmp_path):
    paths = build(tmp_path, make_stamp=False)
    f = paths.runs / "predictions" / "B-mean.json"
    c = json.loads(f.read_text())
    c["sets"]["c17-held"]["scored"] -= 1
    f.write_text(json.dumps(c))
    with pytest.raises(evaluate.EvaluationError, match="runs/predictions/B-mean.json: the c17-held counts are not"):
        evaluate.load_frozen(paths)
    c["sets"]["c17-held"]["scored"] += 1
    c["sets"]["c17-held"]["macenko_fallback"] = 1                    # B-mean is not scored on Macenko features
    f.write_text(json.dumps(c))
    with pytest.raises(evaluate.EvaluationError, match="Macenko fallback count that is impossible for arm B-mean"):
        evaluate.load_frozen(paths)
    f.unlink()
    assert "runs/predictions/B-mean.json: missing" in evaluate.check_frozen(paths)


def test_load_frozen_refuses_a_recalibrated_logit_that_is_not_the_unadapted_one(tmp_path):
    paths = build(tmp_path, make_stamp=False)
    rows = _predictions_rows(paths, "M")
    r = next(r for r in rows if (r["set"], r["stage"]) == ("c17-held", "recalibrated"))
    z = float(r["logit"]) + 1e-9
    r["logit"], r["prob"] = repr(z), repr(float(expit(0.2 + 0.8 * z)))
    _write_predictions(paths, "M", rows)
    with pytest.raises(evaluate.EvaluationError, match="recalibrated row's logit is not its unadapted logit"):
        evaluate.load_frozen(paths)


def test_the_chain_runs_through_the_evaluation_with_its_failures_and_fallbacks(frozen_chain, tmp_path):
    from conftest import CHAIN_FAILURES
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    res = evaluate.run(paths, n_boot=20)
    assert res["macenko_fallback"]["A-mac"] == {"c16-test": 1, "c17-held": 2, "c17-adapt": 1}
    assert {s for a in ARMS if a != "A-mac" for s, n in res["macenko_fallback"][a].items() if n} == set()
    tf = res["technical_failures"]
    assert tf["c16-test"]["failed_by_stage"] == {"download": 1, "extract": 0} and tf["c16-test"]["failed"] == 1
    assert tf["c17-held"]["failed_by_stage"] == {"download": 0, "extract": 1}
    assert tf["c17-adapt"]["failed_by_stage"] == {"download": 0, "extract": 1}
    assert res["counts"]["c16-test"]["failed"] == 1 and res["counts"]["c17-held"]["failed"] == 1
    for a in ARMS:
        for stage in ("recalibrated", "fine-tuned"):
            r = res["recalibration"][a][stage]
            assert (r["n_used"], r["n_failed"], r["macenko_fallback"]) == (24, 1, 1 if a == "A-mac" else 0)
    assert res["worst_case"] != "no technical failures" and len(CHAIN_FAILURES) == 3


def test_the_evaluation_refuses_failures_the_predictions_did_not_record(tmp_path):
    paths = build(tmp_path, drop={"test_005": "download"}, make_stamp=False)
    f = paths.runs / "predictions" / "M.json"
    c = json.loads(f.read_text())
    c["sets"]["c16-test"] |= {"slides": 130, "failed": 2, "failed_by_stage": {"download": 2, "extract": 0}}
    f.write_text(json.dumps(c))
    for a in ARMS:                                                   # every arm records the same, as predict would
        (paths.runs / "predictions" / f"{a}.json").write_text(json.dumps(c | {"arm": a}))
    make_stamp2(paths)
    with pytest.raises(evaluate.EvaluationError, match="c16-test slides without a prediction are not the technical"):
        evaluate.run(paths, n_boot=5)


def test_the_evaluation_records_the_fallbacks_and_failures_of_synthetic_predictions(tmp_path):
    paths = build(tmp_path, drop={"test_005": "download", "patient_041_node_1": "extract"},
                  macenko_fallback={"c17-held": 2, "c16-test": 1})
    res = evaluate.run(paths, n_boot=5)
    assert res["macenko_fallback"]["A-mac"] == {"c16-test": 1, "c17-held": 2, "c17-adapt": 0}
    assert res["macenko_fallback"]["M"] == {"c16-test": 0, "c17-held": 0, "c17-adapt": 0}
    assert res["technical_failures"]["c16-test"]["failed_by_stage"] == {"download": 1, "extract": 0}
    assert res["technical_failures"]["c17-held"]["failed_by_stage"] == {"download": 0, "extract": 1}
