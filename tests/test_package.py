"""`cm package` (the release): release/model-m/ from a synthetic fold set, results and thresholds under tmp_path.
inference.py is loaded by file path, and in a subprocess, to prove it stands alone."""
import ast
import importlib.util
import json
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from camelyon_mil import cli, evaluate, mil, package
from camelyon_mil.config import PHIKON_REVISION, Paths

N_FOLDS = 3          # the real run has 5; three keep the test fast and prove the general case
THRESH = {"triage": 0.31, "flagging": 0.77}
RECAL = {"a": -0.42, "b": 1.37, "method": "logistic", "triage": 0.5, "flagging": 0.9, "n_pos": 34, "n_neg": 90,
         "n_used": 124, "n_failed": 1, "failed_by_stage": {"download": 0, "extract": 1}, "macenko_fallback": 0}
ITC = {"n": 375, "n_pos": 172, "n_neg": 203, "auc": {"point": 0.8123, "lo": 0.7711, "hi": 0.8555, "n_undefined": 0,
                                                         "flagged": False}}
GATE = {"stamp_commit": "c0ffee1234567890c0ffee1234567890c0ffee12", "stamp_created": "x", "code_changed": False,
        "reason": None, "changes": [], "diffstat": ""}


def _est(point, lo, hi, n=129, pos=49):
    return {"point": point, "lo": lo, "hi": hi, "n_undefined": 0, "flagged": False, "n": n, "n_pos": pos,
            "n_neg": n - pos}


def results_json(h1_met=True, h2_status="tested", h2_met=True):
    def cell(auc, n, pos):
        return {"n": n, "n_pos": pos, "n_neg": n - pos, "auc": _est(*auc),
                "sens_triage": _est(0.951, 0.9, 0.99, n, pos), "spec_triage": _est(0.5, 0.4, 0.6, n, pos)}
    return {
        "stamp": dict(GATE),
        "h1": {"hypothesis": "H1", "anchor": 0.884, "n": 129, "n_pos": 49, "n_neg": 80,
               "auc": _est(0.9512, 0.9123, 0.9811), "met": h1_met},
        "h2": {"hypothesis": "H2", "anchor": 0.810, "status": h2_status,
               "met": h2_met if h2_status == "tested" else None,
               "centres": [1, 3, 4], "n": 225, "n_pos": 72, "n_neg": 153, "n_patients": 45,
               "auc": _est(0.8333, 0.7611, 0.8999, 225, 72)},
        "itc_positive_slide": {"M": {"unadapted": {"c17-held": ITC}}},
        "slide_level": {"M": {"unadapted": {
            "c16-test": cell((0.9512, 0.9123, 0.9811, 129, 49), 129, 49),
            "c17-held": cell((0.8444, 0.8011, 0.8822, 375, 142), 375, 142),
            "c17-h2": cell((0.8333, 0.7611, 0.8999, 225, 72), 225, 72)}}},
    }


def write_split(paths, per_centre=(5, 15), centres=range(5)):
    """docs/data/c17_split.csv: per centre, per_centre[0] adaptation and per_centre[1] held-out patients."""
    rows = ["patient_id,center,role,note"]
    for c in centres:
        for j in range(sum(per_centre)):
            rows.append(f"patient_{c * 20 + j:03d},{c},{'adaptation' if j < per_centre[0] else 'held-out'},")
    paths.docs_data.mkdir(parents=True, exist_ok=True)
    (paths.docs_data / "c17_split.csv").write_text("\n".join(rows) + "\n")


def make_root(tmp_path, results=None):
    """A synthetic root: n fold models in runs/M (the real checkpoint format), thresholds, recal, the CAMELYON17
    split, optional results."""
    paths = Paths(tmp_path / "root")
    write_split(paths)
    d = paths.runs / "M"
    d.mkdir(parents=True)
    for k in range(N_FOLDS):
        torch.manual_seed(k)
        m = mil.ABMIL(1024, "attention")
        for p in m.parameters():                       # non-zero biases so the contributions carry a bias share
            p.data += 0.05 * torch.randn_like(p)
        ck = {"state_dict": m.state_dict(), "arm": "M", "fold": k, "code_commit": "f01dc0de" * 5}
        torch.save(ck, d / f"fold{k}.pt")
    (d / "thresholds.json").write_text(json.dumps({"arm": "M", **THRESH, "n_pos": 111, "n_neg": 159}))
    (d / "recal.json").write_text(json.dumps(RECAL))
    if results is not None:
        (paths.runs / "results").mkdir()
        (paths.runs / "results" / "results.json").write_text(json.dumps(results))
    return paths


@pytest.fixture
def gate_ok(monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))


@pytest.fixture
def built(tmp_path, gate_ok):
    paths = make_root(tmp_path, results_json())
    out = package.run(paths, tmp_path / "out" / "model-m")
    return paths, out


def load_inference(out):
    spec = importlib.util.spec_from_file_location("model_m_inference", out / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_folder_holds_the_weights_config_card_and_inference(built):
    paths, out = built
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted([*(f"fold{k}.safetensors" for k in range(N_FOLDS)), "config.json", "README.md",
                            "inference.py"])
    assert not (paths.root / "release").exists()


def test_the_safetensors_round_trip_gives_the_same_logits(built):
    paths, out = built
    inf = load_inference(out)
    orig = mil.load_fold_models(paths, "M")
    loaded = inf.load_model_m(out)
    assert len(loaded) == len(orig) == N_FOLDS and all(not m.training for m in loaded)
    h = torch.randn(11, 1024)
    for a, b in zip(orig, loaded, strict=True):
        assert abs(float(a(h)[0].detach()) - float(b(h)[0].detach())) < 1e-6
    prob, _ = inf.score(loaded, h.numpy())
    assert abs(prob - mil.prob_from_logit(float(mil.ensemble_logit(orig, h)))) < 1e-6


def test_the_contributions_equal_the_repos_and_sum_to_the_logit(built):
    paths, out = built
    inf = load_inference(out)
    orig = mil.load_fold_models(paths, "M")
    models = inf.load_model_m(out)
    h = torch.randn(9, 1024)
    prob, contrib = inf.score(models, h.numpy())
    ref = mil.ensemble_contributions(orig, h).numpy()
    assert contrib.shape == (9,)
    assert np.abs(contrib - ref).max() < 1e-6
    logit = float(mil.ensemble_logit(orig, h))
    assert abs(float(contrib.sum()) - logit) < 1e-5
    assert isinstance(prob, float) and abs(prob - 1 / (1 + np.exp(-logit))) < 1e-6


def test_the_inference_file_stands_alone(built, tmp_path):
    _, out = built
    src = (out / "inference.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+camelyon_mil", src, re.M)
    imported = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            imported |= {n.name.split(".")[0] for n in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "json", "math", "pathlib", "numpy", "torch", "safetensors"}
    np.save(tmp_path / "h.npy", np.random.default_rng(0).normal(size=(5, 1024)).astype("float16"))
    code = ("import sys, importlib.util, numpy as np\n"
            "spec = importlib.util.spec_from_file_location('inf', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(m)\n"
            "models = m.load_model_m(sys.argv[2]); p, c = m.score(models, np.load(sys.argv[3]))\n"
            "assert 'camelyon_mil' not in sys.modules\n"
            "print(round(p, 6), c.shape[0])\n")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(out / "inference.py"), str(out), str(tmp_path / "h.npy")],
                       capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[1] == "5"


def test_triage_is_prob_at_or_above_the_threshold(built):
    _, out = built
    inf = load_inference(out)
    cfg = json.loads((out / "config.json").read_text())
    assert inf.triage(0.31, cfg) is True and inf.triage(0.3099, cfg) is False and inf.triage(0.9, cfg) is True


def test_config_holds_the_architecture_encoder_tiles_thresholds_recalibration_and_commits(built):
    _, out = built
    cfg = json.loads((out / "config.json").read_text())
    rc = cfg["recalibration"]
    assert cfg["thresholds"]["triage"] == THRESH["triage"] and cfg["thresholds"]["flagging"] == THRESH["flagging"]
    assert "95 %" in cfg["thresholds"]["rule"]
    assert cfg["recalibration"] == {"a": RECAL["a"], "b": RECAL["b"], "method": "logistic", "optional": True,
                                    "fitted_on": "124 of the 125 CAMELYON17 adaptation slides (25 patients, centres "
                                                 "0–4; 1 technical failure left out)",
                                    "n_used": 124, "n_failed": 1,
                                    "thresholds": {"triage": 0.5, "flagging": 0.9, "rule": rc["thresholds"]["rule"]}}
    assert cfg["thresholds"]["set_on"] == {"training_slides": 270, "tumour": 111, "normal": 159}
    assert cfg["stamp2_commit"] == GATE["stamp_commit"] and cfg["code_commit"] == "f01dc0de" * 5
    a = cfg["architecture"]
    assert (a["in_dim"], a["hidden_dim"], a["attention_dim"], a["dropout"]) == (1024, 512, 256, 0.25)
    assert a["weights"] == [f"fold{k}.safetensors" for k in range(N_FOLDS)] and a["gated"] is True
    assert cfg["encoder"]["model"] == "owkin/phikon-v2" and cfg["encoder"]["revision"] == PHIKON_REVISION
    t = cfg["tiles"]
    assert (t["size_um"], t["target_mpp"], t["size_px"], t["min_tissue_fraction"]) == (112.0, 0.5, 224, 0.25)
    assert t["mask_method"].startswith("clam_sat8")
    assert cfg["ensemble"]["rule"].startswith("mean of the fold logits")


def test_the_model_card_has_the_front_matter_licences_and_statements(built):
    _, out = built
    md = (out / "README.md").read_text()
    head = md.split("---")[1]
    assert "license: cc-by-nc-4.0" in head and "library_name: pytorch" in head
    for tag in ("pathology", "histology", "multiple-instance-learning", "camelyon"):
        assert tag in head
    assert "Stefan Kolling" in md and not re.search(r"\S+@\S+\.\w", md)
    assert "not a medical device" in md and "research" in md.lower()
    assert "owkin/phikon-v2" in md and "non-commercial" in md and "not gated" in md
    assert "HF_TOKEN" not in md and "gated model" not in md.lower()
    assert "physician" in md and "not a pathologist" in md
    for limit in ("one seed", "ITC", "hospital mapping", "demographic"):
        assert limit.lower() in md.lower(), limit
    assert not re.search(r"\b(he|she|his|her|him)\b", md, re.I)


def test_the_model_card_renders_the_numbers_from_results_json(built):
    _, out = built
    md = (out / "README.md").read_text()
    assert "0.951 (0.912–0.981)" in md and "n = 129" in md
    assert "0.833 (0.761–0.900)" in md and "225" in md
    assert "0.844 (0.801–0.882)" in md and "375" in md
    assert "H1: met" in md and "H2: met" in md
    assert "Not yet evaluated" not in md


def test_a_missing_results_json_gives_not_yet_evaluated_and_no_number(tmp_path, gate_ok):
    paths = make_root(tmp_path, None)
    out = package.run(paths, tmp_path / "o")
    md = (out / "README.md").read_text()
    assert "Not yet evaluated" in md
    body = md.split("## Evaluation")[1].split("\n## ")[0]
    assert not re.search(r"\d\.\d{3}", body)


def test_h1_not_met_is_said_plainly_and_h2_is_not_tested(tmp_path, gate_ok):
    paths = make_root(tmp_path, results_json(h1_met=False, h2_status="not tested"))
    md = (package.run(paths, tmp_path / "o") / "README.md").read_text()
    assert "H1: not met" in md and "H2: not tested" in md
    assert "H2: met" not in md


def test_the_gate_refuses_without_stamp_two_and_writes_nothing(tmp_path):
    paths = make_root(tmp_path, results_json())
    out = tmp_path / "out"
    with pytest.raises(evaluate.EvaluationError, match="no stamp 2"):
        package.run(paths, out)
    assert not out.exists()


def test_cm_package_builds_under_the_root_and_reports_a_refusal(tmp_path, monkeypatch, capsys):
    paths = make_root(tmp_path, results_json())
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["package"]) == 1
    assert "cm package: no stamp 2" in capsys.readouterr().err
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    assert cli.main(["package"]) == 0
    assert (paths.root / "release" / "model-m" / "fold0.safetensors").is_file()


def test_recalibrate_is_the_sigmoid_of_a_plus_b_logit_in_float64_and_score_can_return_the_logit(built):
    paths, out = built
    inf = load_inference(out)
    cfg = json.loads((out / "config.json").read_text())
    for logit in (-40.0, -1.3, 0.0, 2.2, 35.0):
        want = 1 / (1 + np.exp(-(np.float64(RECAL["a"]) + np.float64(RECAL["b"]) * np.float64(logit))))
        got = inf.recalibrate(logit, cfg)
        assert isinstance(got, float) and abs(got - float(want)) < 1e-12
    models = inf.load_model_m(out)
    h = torch.randn(6, 1024).numpy()
    prob, contrib, logit = inf.score(models, h, return_logit=True)
    assert len(inf.score(models, h)) == 2
    assert abs(float(contrib.sum()) - logit) < 1e-5 and abs(prob - 1 / (1 + np.exp(-logit))) < 1e-12


def test_the_card_states_time_stamped_not_registered_itc_recal_thresholds_anchors_and_augmentation(built):
    _, out = built
    md = (out / "README.md").read_text()
    assert "pre-registered" not in md and "time-stamped before any test result" in md
    assert "not registered in a trial registry" in md
    assert "sensitivity analysis with ITC counted positive (SAP §7.4)" in md and "0.812 (0.771–0.856)" in md
    assert "triage 0.5, flagging 0.9" in md and "recalibrate(logit, config)" in md
    assert "above 0.884" in md and "above 0.810" in md and "mean AUC of the 11 pathologists" in md
    assert "centre-to-hospital mapping: see Limitations" in md
    assert "may be lower" in md
    assert "perturbed in HED colour space before feature extraction" in md and "HED stain augmentation of the" not in md


def test_a_bad_checkpoint_leaves_the_old_release_intact(tmp_path, gate_ok):
    paths = make_root(tmp_path, results_json())
    out = package.run(paths, tmp_path / "o")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    ck = torch.load(paths.runs / "M" / "fold1.pt", weights_only=False)
    ck["state_dict"].pop("classifier.bias")
    torch.save(ck, paths.runs / "M" / "fold1.pt")
    with pytest.raises(RuntimeError):
        package.run(paths, tmp_path / "o")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


@pytest.mark.parametrize("commit", [None, ""])
def test_a_checkpoint_without_a_code_commit_is_rejected(tmp_path, gate_ok, commit):
    paths = make_root(tmp_path, results_json())
    ck = torch.load(paths.runs / "M" / "fold0.pt", weights_only=False)
    ck["code_commit"] = commit
    torch.save(ck, paths.runs / "M" / "fold0.pt")
    with pytest.raises(ValueError, match="code commit"):
        package.run(paths, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_the_recalibration_counts_come_from_recal_json_and_the_split(tmp_path, gate_ok):
    paths = make_root(tmp_path, results_json())
    rec = json.loads((paths.runs / "M" / "recal.json").read_text())
    (paths.runs / "M" / "recal.json").write_text(json.dumps(rec | {"n_used": 60, "n_failed": 0}))
    write_split(paths, per_centre=(4, 16), centres=(0, 2, 4))
    out = package.run(paths, tmp_path / "o")
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["recalibration"]["fitted_on"] == "60 CAMELYON17 adaptation slides (12 patients, centres 0, 2, 4)"
    md = (out / "README.md").read_text()
    assert "**Recalibration only:** 60 CAMELYON17 adaptation slides (12 patients, centres 0, 2, 4)." in md
    assert "125" not in md and "25 patients" not in md
    src = (out / "inference.py").read_text()
    assert "125" not in src and 'config["recalibration"]["fitted_on"]' in src


def test_a_recal_json_without_its_counts_is_refused(tmp_path, gate_ok):
    paths = make_root(tmp_path, results_json())
    rec = json.loads((paths.runs / "M" / "recal.json").read_text())
    rec.pop("n_used")
    (paths.runs / "M" / "recal.json").write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="recal.json records no n_used"):
        package.run(paths, tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_the_card_says_the_test_slides_were_processed_with_their_labels_withheld(built):
    _, out = built
    md = (out / "README.md").read_text()
    for claim in ("unopened", "unseen", "never seen"):
        assert claim not in md.lower(), claim
    assert ("Their slides were processed like the others (features extracted, thumbnails checked), but their labels "
            "were withheld from the author and from training until the models and their predictions were frozen and "
            "time-stamped (OpenTimestamps). The one exception is the split code: it read the CAMELYON17 node status "
            "to stratify the split, and only aggregate class counts were shown.") in md


def test_the_anchors_carry_their_source_and_the_h2_anchor_is_a_benchmark_for_camelyon17(built):
    _, out = built
    md = (out / "README.md").read_text()
    h1 = next(ln for ln in md.splitlines() if ln.startswith("**H1"))
    h2 = next(ln for ln in md.splitlines() if ln.startswith("**H2"))
    assert "0.884, the AUC of the best of the 11 pathologists reading under time pressure, measured on the " \
           "CAMELYON16 test slides (Ehteshami Bejnordi et al., JAMA 2017)" in h1
    assert "0.810, the panel mean" in h2 and "measured on the CAMELYON16 test slides" in h2
    assert "reading under time pressure (the same panel as the H1 anchor)" in h2
    assert "a pathologist without a time limit reached an AUC of 0.966 in the same study" in h2
    assert "a benchmark, not a measurement in these hospitals (SAP §2.2)" in h2


def test_the_card_defines_a_contribution_with_its_bias_share(built):
    _, out = built
    md = (out / "README.md").read_text()
    assert "its attention weight × (the output weights · its hidden vector + the output bias)" in md
    assert "attention share of the output bias" in md
