"""Localisation, the deletion test and the error-review sheets (SAP §7.7), and `cm explain-eval`, on synthetic roots."""
import csv
import io
import json
import re
import urllib.error

import numpy as np
import pytest
import torch
from helpers import FakeResp, evaluation_root
from PIL import Image

from camelyon_mil import cli, evaluate, explain, manifest, mil, predict, qc, store
from camelyon_mil.config import DELETION_RATIO_MIN_RANDOM, MASK_METHOD, NOT_EXHAUSTIVELY_ANNOTATED, project_paths
from camelyon_mil.features import FeatureSetError, failures_csv
from camelyon_mil.predict import HEADER

CLASSES = {"test_001": (1, "macro", 0), "test_002": (1, "micro", 0), "test_003": (0, "negative", 1),
           "test_004": (0, "negative", 1), "test_005": (1, "macro", 1)}
PROB = {"test_001": 0.9, "test_002": 0.1, "test_003": 0.9, "test_004": 0.1, "test_005": 0.8}   # triage 0.5
SIZES = {"test_001": 30, "test_002": 30, "test_003": 30, "test_004": 30, "test_005": 15}


def _xml(polygons) -> str:
    """polygons: [(group, [(x, y), ...])] as ASAP writes them."""
    out = ['<?xml version="1.0"?><ASAP_Annotations><Annotations>']
    for j, (group, pts) in enumerate(polygons):
        cs = "".join(f'<Coordinate Order="{i}" X="{x}" Y="{y}"/>' for i, (x, y) in enumerate(pts))
        out.append(f'<Annotation Name="a{j}" Type="Polygon" PartOfGroup="{group}"><Coordinates>{cs}</Coordinates>'
                   "</Annotation>")
    out.append("</Annotations></ASAP_Annotations>")
    return "".join(out)


def _square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _jpeg(v) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (int(v) % 256, 90, 160)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _write_h5(path, feats):
    n = len(feats)
    coords = np.stack([np.arange(n) % 5 * 224, np.arange(n) // 5 * 224], 1)
    store.write_slide(path, coords0=coords, tile_size0=224.0, mpp0=0.5, features={"phikon_raw": feats},
                      thumbnail=np.full((40, 80, 3), 200, np.uint8), tissue_mask=np.ones((40, 80), bool),
                      attrs={"mask_mpp": 16.0, "mask_method": MASK_METHOD},
                      tiles_jpeg=[_jpeg(i * 7) for i in range(n)])


def _driven_state():
    """An ABMIL (uniform attention) whose logit is the mean of ReLU(feature 0)."""
    m = mil.ABMIL(1024, "attention")
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.fc[0].weight[0, 0] = 1.0
        m.classifier.weight[0, 0] = 1.0
    return {"state_dict": m.state_dict()}


def _eval_root(tmp_path, monkeypatch):
    """Five CAMELYON16 test slides, three tiles of each driving model M's logit, predictions and the triage."""
    paths = project_paths(tmp_path / "repo")
    recs = [manifest.SlideRecord(s, "c16", "test", 1, s, f"k/{s}", 1, "m", "") for s in CLASSES]
    manifest.write_records(paths.manifest, recs)
    for s, n in SIZES.items():
        f = np.zeros((n, 1024), np.float16)
        f[[0, 1, 2], 0] = 10.0
        _write_h5(paths.features / "c16" / f"{s}.h5", f)
    (paths.runs / "M").mkdir(parents=True)
    for k in range(5):
        torch.save(_driven_state(), paths.runs / "M" / f"fold{k}.pt")
    (paths.runs / "M" / "thresholds.json").write_text(json.dumps({"triage": 0.5, "flagging": 0.9}))
    (paths.runs / "predictions").mkdir()
    with open(paths.runs / "predictions" / "M.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for s, p in PROB.items():
            w.writerow([s, "c16-test", "unadapted", repr(float(np.log(p / (1 - p)))), repr(p), ""])
            w.writerow([s, "c16-test", "recalibrated", "0.0", "0.5", ""])    # other stages are never used
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {})
    monkeypatch.setattr(evaluate, "read_c16_test_labels", lambda p: dict(CLASSES))
    return paths


def _put_xml(paths, sid, polygons):
    d = explain.test_annotation_dir(paths)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.xml").write_text(_xml(polygons))


def test_the_annotation_key_takes_test_ids_only():
    assert explain.c16_test_annotation_key("test_001") == "CAMELYON16/annotations/test_001.xml"
    for bad in ("tumor_001", "normal_001", "test_1", "test_0001", "test_001.xml", "../test_001", "patient_004_node_1"):
        with pytest.raises(qc.AnnotationRefused):
            explain.c16_test_annotation_key(bad)


def test_read_test_annotation_checks_the_gate_before_the_file(tmp_path):
    paths = evaluation_root(tmp_path, make_stamp=False)
    with pytest.raises(evaluate.EvaluationError):
        explain.read_test_annotation(paths, tmp_path / "does" / "not" / "exist" / "test_001.xml")


def test_read_test_annotation_reads_groups_and_refuses_other_files(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {})
    paths = project_paths(tmp_path / "repo")
    f = tmp_path / "test_007.xml"
    f.write_text(_xml([("Tumor", _square(0, 0, 10, 10)), ("_1", _square(0, 0, 5, 5)),
                       ("Exclusion", _square(1, 1, 2, 2)), ("_2", _square(3, 3, 4, 4))]))
    ann = explain.read_test_annotation(paths, f)
    assert len(ann.tumour) == 2 and len(ann.exclusion) == 2
    train = tmp_path / "tumor_001.xml"
    train.write_text(_xml([("Tumor", _square(0, 0, 10, 10))]))
    with pytest.raises(qc.AnnotationRefused):
        explain.read_test_annotation(paths, train)
    with pytest.raises(qc.AnnotationRefused):                 # qc's own reader still refuses a test slide
        qc.read_annotation(f)


def test_tile_fractions_of_a_square_over_two_tiles():
    ann = qc.Annotation([np.array(_square(0, 0, 448, 224), float)], [])
    coords = np.stack([np.arange(5) * 224, np.zeros(5)], 1)
    tum, exc = explain.tile_tumour_fractions(ann, coords, 224.0, 0.5)
    assert tum[:2] == pytest.approx([1.0, 1.0], abs=0.02) and tum[2:] == pytest.approx([0, 0, 0], abs=0.02)
    assert (exc == 0).all()


def test_an_exclusion_inside_a_tile_lowers_its_tumour_fraction_by_its_share():
    ann = qc.Annotation([np.array(_square(0, 0, 448, 224), float)],
                        [np.array(_square(224 + 64, 64, 224 + 160, 160), float)])    # 96 x 96 of tile 1: 18.4 %
    coords = np.stack([np.arange(3) * 224, np.zeros(3)], 1)
    tum, exc = explain.tile_tumour_fractions(ann, coords, 224.0, 0.5)
    # a polygon edge is accurate to one 8 µm raster pixel (1/14 of a tile), hence the tolerance
    assert tum[0] == pytest.approx(1.0, abs=0.02) and tum[1] == pytest.approx(1 - 96**2 / 224**2, abs=0.08)
    assert exc[1] == pytest.approx(96**2 / 224**2, abs=0.08) and exc[0] == pytest.approx(0, abs=0.02)


def _contrib_npz(paths, sid, contrib, n):
    d = paths.runs / "explain" / "contrib"
    d.mkdir(parents=True, exist_ok=True)
    coords = np.stack([np.arange(n) % 5 * 224, np.arange(n) // 5 * 224], 1)
    np.savez(d / f"{sid}.npz", coords0=coords, tile_size0=224.0, mpp0=0.5, mask_mpp=16.0,
             contrib=np.asarray(contrib, float), attn=np.asarray(contrib, float), logit=float(np.sum(contrib)))


def test_localisation_is_auc_one_when_contributions_follow_the_tumour(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    n = 10
    _put_xml(paths, "test_001", [("Tumor", _square(0, 0, 672, 224)),
                                 ("Exclusion", _square(224 * 4, 224, 224 * 5, 448))])
    frac = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], float)
    _contrib_npz(paths, "test_001", frac + 0.01 * np.arange(n)[::-1] / n, n)        # excluded tile 9 stays out
    _put_xml(paths, "test_002", [("Tumor", _square(9000, 9000, 9500, 9500))])           # no tumour tile
    _contrib_npz(paths, "test_002", np.arange(n), n)
    _contrib_npz(paths, "test_005", np.arange(n), n)                                    # no annotation file
    res = explain.localisation(paths, paths.runs / "explain" / "localisation.csv")
    with open(paths.runs / "explain" / "localisation.csv", newline="") as f:
        rows = {r["slide_id"]: r for r in csv.DictReader(f)}
    assert float(rows["test_001"]["auc"]) == 1.0
    assert rows["test_002"]["auc"] == "" and rows["test_002"]["note"] == "no tumour tile"
    assert "test_005" not in rows and "test_003" not in rows
    assert res["no_tumour_tile"] == ["test_002"] and res["annotation_missing"] == ["test_005"]
    assert res["n_positive"] == 3 and res["n_scored"] == 1
    assert res["median"] == 1.0 and res["q1"] == 1.0 and res["q3"] == 1.0


def test_localisation_leaves_excluded_tiles_out(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    n = 10
    # tile 3 is tumour-free but half inside an exclusion; it has the highest contribution and would hurt the AUC
    _put_xml(paths, "test_001", [("Tumor", _square(0, 0, 448, 224)), ("Exclusion", _square(672, 0, 672 + 224, 224))])
    contrib = np.array([0.9, 0.8, 0.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    _contrib_npz(paths, "test_001", contrib, n)
    res = explain.localisation(paths, paths.runs / "explain" / "localisation.csv")
    assert res["median"] == 1.0
    with open(paths.runs / "explain" / "localisation.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["n_excluded"]) == 1 and int(row["n_tumour"]) == 2


def test_the_subset_logit_equals_the_ensemble_logit_on_the_remaining_tiles():
    torch.manual_seed(0)
    models = [mil.ABMIL(32, "attention") for _ in range(3)]
    h = torch.randn(17, 32).half()
    removal = explain._Removal(models, h)
    keep = np.ones(17, bool)
    keep[[2, 5, 11]] = False
    assert removal.logit(keep) == pytest.approx(float(mil.ensemble_logit(models, h[torch.from_numpy(keep)])), abs=1e-5)
    assert removal.logit(np.ones(17, bool)) == pytest.approx(float(mil.ensemble_logit(models, h)), abs=1e-5)


def test_the_deletion_test_drops_the_logit_more_for_top_tiles_than_random(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    res = explain.deletion_test(paths, paths.runs / "explain" / "deletion.csv")
    assert res["n_slides"] == 2                                    # the true positives: test_001 and test_005
    assert res["min_random_for_ratio"] == DELETION_RATIO_MIN_RANDOM
    for name in ("top1", "top5", "top1pct", "top5pct"):
        c = res["conditions"][name]
        assert c["median_top_drop"] > c["median_random_drop"] + 0.05
        assert c["difference"] == pytest.approx(c["median_top_drop"] - c["median_random_drop"])
        # deviations entry 10: the ratio only where the median random drop exceeds the cutoff
        assert (c["ratio"] is None) == (c["median_random_drop"] <= DELETION_RATIO_MIN_RANDOM)
    # both branches occur on this root: removing one random tile barely moves the logit, 1 % of them does
    assert res["conditions"]["top1"]["ratio"] is None
    assert res["conditions"]["top1"]["ratio_note"] == "not defined (random drop ≈ 0)"
    c = res["conditions"]["top1pct"]
    assert c["ratio"] == pytest.approx(c["median_top_drop"] / c["median_random_drop"]) and c["ratio_note"] == ""
    c = res["conditions"]["top20"]                                 # test_005 has 15 tiles: skipped
    assert c["n_slides"] == 1 and c["n_skipped"] == 1
    with open(paths.runs / "explain" / "deletion.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not r["note"]:
            assert float(r["difference"]) == pytest.approx(float(r["top_drop"]) - float(r["random_drop"]))
    skipped = [r for r in rows if r["note"]]
    assert [(r["slide_id"], r["condition"]) for r in skipped] == [("test_005", "top20")]
    top1 = next(r for r in rows if r["slide_id"] == "test_001" and r["condition"] == "top1")
    assert float(top1["top_drop"]) == pytest.approx(1.0 - 20 / 29, abs=1e-4)


def test_the_deletion_baseline_is_deterministic(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    a = explain.deletion_test(paths, paths.runs / "explain" / "d1.csv")
    b = explain.deletion_test(paths, paths.runs / "explain" / "d2.csv")
    assert a == b
    assert (paths.runs / "explain" / "d1.csv").read_text() == (paths.runs / "explain" / "d2.csv").read_text()


def test_error_review_sheets_one_png_per_error_and_an_empty_category_csv(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    out = paths.runs / "explain" / "error_review"
    assert explain.error_review_sheets(paths, out) == out
    assert sorted(p.name for p in out.glob("*.png")) == ["test_002.png", "test_003.png"]      # FN and FP only
    with open(out / "error_review.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["slide_id", "error", "category", "note"]
    assert [(r["slide_id"], r["error"], r["category"], r["note"]) for r in rows] == [
        ("test_002", "FN", "", ""), ("test_003", "FP", "", "")]
    assert Image.open(out / "test_002.png").size[0] > 200


def test_a_rerun_keeps_the_authors_categories(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    out = paths.runs / "explain" / "error_review"
    explain.error_review_sheets(paths, out)
    text = (out / "error_review.csv").read_text().replace("test_003,FP,,", "test_003,FP,artefact,a fold")
    (out / "error_review.csv").write_text(text)
    explain.error_review_sheets(paths, out)
    assert "test_003,FP,artefact,a fold" in (out / "error_review.csv").read_text()


def _opener(missing=("test_005",)):
    calls = []

    def fake(url, timeout):
        calls.append(url)
        sid = url.rsplit("/", 1)[1][:-4]
        if sid in missing:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return FakeResp(_xml([("Tumor", _square(0, 0, 672, 224))]).encode())
    fake.calls = calls
    return fake


def test_run_eval_downloads_the_positives_records_a_404_and_writes_explain_json(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    opener = _opener()
    res = explain.run_eval(paths, urlopen=opener)
    assert sorted(u.rsplit("/", 1)[1] for u in opener.calls) == ["test_001.xml", "test_002.xml", "test_005.xml"]
    assert all(u.split("/")[-2] == "annotations" for u in opener.calls)
    ann = explain.test_annotation_dir(paths)
    assert sorted(p.name for p in ann.glob("*.xml")) == ["test_001.xml", "test_002.xml"]
    base = paths.runs / "explain"
    assert (base / "localisation.csv").exists() and (base / "deletion.csv").exists()
    assert (base / "error_review" / "error_review.csv").exists()
    j = json.loads((base / "explain.json").read_text())
    assert j["annotation_missing"] == ["test_005"] and j["not_exhaustively_annotated"] == ["test_114"]
    assert j["technical_failures"] == [] and j["annotation_unreadable"] == {}
    assert set(j) >= {"localisation", "deletion", "error_review", "no_tumour_tile"}
    assert j["error_review"] == {"false_negatives": 1, "false_positives": 1}
    assert res == j
    again = _opener(missing=())
    explain.run_eval(paths, urlopen=again)
    assert sorted(u.rsplit("/", 1)[1] for u in again.calls) == ["test_005.xml"]       # existing files stay


def test_cm_explain_eval_refuses_before_the_gate(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path, make_stamp=False)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-eval"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm explain-eval: ") and err.count("\n") == 1
    assert not (paths.runs / "explain").exists() and not (paths.qc / "annotations_test").exists()


def test_cm_explain_eval_prints_counts_only(tmp_path, monkeypatch, capsys):
    paths = _eval_root(tmp_path, monkeypatch)
    monkeypatch.setattr(explain, "run_eval", lambda p, urlopen=None: {
        "localisation": {"n_positive": 3, "n_scored": 2, "median": 0.8, "q1": 0.7, "q3": 0.9,
                         "no_tumour_tile": ["test_002"], "annotation_missing": ["test_005"]},
        "deletion": {"n_slides": 2}, "error_review": {"false_negatives": 1, "false_positives": 1}})
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-eval"]) == 0
    out = capsys.readouterr().out
    assert "median 0.800" in out and "test_00" not in out and "tumor_" not in out


def test_explain_py_never_names_the_hidden_directory():
    assert "sealed" not in explain.__loader__.get_source("camelyon_mil.explain").lower()


def test_every_public_check_gates_before_it_touches_a_file(tmp_path):
    paths = evaluation_root(tmp_path, make_stamp=False)
    for call in (lambda: explain.localisation(paths, tmp_path / "l.csv"),
                 lambda: explain.deletion_test(paths, tmp_path / "d.csv"),
                 lambda: explain.error_review_sheets(paths, tmp_path / "sheets")):
        with pytest.raises(evaluate.EvaluationError):
            call()
    assert not (paths.qc / "annotations_test").exists() and not (tmp_path / "l.csv").exists()
    assert not (tmp_path / "sheets").exists()


def test_the_subset_logit_survives_attention_scores_that_underflow_the_full_softmax():
    m = mil.ABMIL(8, "attention")
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.fc[0].weight[0, 0] = 1.0
        m.fc[0].weight[1, 1] = 1.0
        m.attention_a[0].weight[0, 0] = 1.0
        m.attention_b[0].bias[0] = 10.0
        m.attention_c.weight[0, 0] = 2000.0
        m.classifier.weight[0, 1] = 1.0
    h = torch.zeros(12, 8)
    h[0, 0] = 10.0                                    # the one tile that holds all of the attention
    h[:, 1] = torch.arange(12.0)
    removal = explain._Removal([m], h)
    keep = np.ones(12, bool)
    keep[0] = False                                   # w[keep] is 0 everywhere in the full softmax
    got = removal.logit(keep)
    assert np.isfinite(got)
    assert got == pytest.approx(float(mil.ensemble_logit([m], h[1:])), abs=1e-5)


def test_ratio_is_none_when_the_random_median_is_zero_and_the_csv_keeps_both(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    res = explain.deletion_test(paths, paths.runs / "explain" / "deletion.csv")
    assert all(c["ratio"] is None or c["median_random_drop"] != 0 for c in res["conditions"].values())
    with open(paths.runs / "explain" / "deletion.csv", newline="") as f:
        assert all(r["top_drop"] and r["random_drop"] for r in csv.DictReader(f) if not r["note"])


def test_predictions_and_labels_must_cover_the_same_slides(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    lines = (paths.runs / "predictions" / "M.csv").read_text().splitlines()
    kept = [x for x in lines if not x.startswith("test_004,")]
    (paths.runs / "predictions" / "M.csv").write_text("\n".join(kept) + "\n")
    with pytest.raises(evaluate.EvaluationError, match="1 without a prediction"):
        explain.error_review_sheets(paths, paths.runs / "explain" / "error_review")
    with pytest.raises(evaluate.EvaluationError, match="do not cover the same slides"):
        explain.deletion_test(paths, paths.runs / "explain" / "d.csv")


def test_a_categorised_row_that_is_no_longer_an_error_is_kept_with_a_note(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    out = paths.runs / "explain" / "error_review"
    explain.error_review_sheets(paths, out)
    stale = ("slide_id,error,category,note\ntest_002,FN,,\ntest_003,FP,,\n"
             "test_004,FP,artefact,a fold\ntest_001,FN,,\n")
    (out / "error_review.csv").write_text(stale)
    for _ in range(2):                                           # a second rerun must not prefix twice
        explain.error_review_sheets(paths, out)
        with open(out / "error_review.csv", newline="") as f:
            rows = {r["slide_id"]: r for r in csv.DictReader(f)}
        assert sorted(rows) == ["test_002", "test_003", "test_004"]      # the uncategorised stale test_001 is gone
        assert rows["test_004"]["category"] == "artefact"
        assert rows["test_004"]["note"] == "no longer an error at this threshold; a fold"


@pytest.mark.parametrize("code", [403, 404])
def test_a_403_or_404_is_a_missing_annotation_with_its_status(tmp_path, monkeypatch, code):
    paths = _eval_root(tmp_path, monkeypatch)

    def fake(url, timeout):
        if url.endswith("test_005.xml"):
            raise urllib.error.HTTPError(url, code, "x", None, None)
        return FakeResp(_xml([("Tumor", _square(0, 0, 672, 224))]).encode())
    res = explain.run_eval(paths, urlopen=fake)
    assert res["annotation_missing"] == ["test_005"] and res["annotation_http_status"] == {"test_005": code}


def test_another_http_error_aborts(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)

    def fake(url, timeout):
        raise urllib.error.HTTPError(url, 500, "boom", None, None)
    with pytest.raises(urllib.error.HTTPError):
        explain.run_eval(paths, urlopen=fake)


@pytest.mark.parametrize("exc", [FileNotFoundError("x/normal_001.h5"), qc.AnnotationError("tumor_002.xml: not XML"),
                                 urllib.error.HTTPError("http://u/tumor_003.xml", 500, "boom", None, None),
                                 FeatureSetError("data/features/c16: normal_004.h5 is incomplete; test_001.h5 too")])
def test_cm_explain_eval_reports_expected_failures_in_one_line(tmp_path, monkeypatch, capsys, exc):
    paths = _eval_root(tmp_path, monkeypatch)

    def boom(p, urlopen=None):
        raise exc
    monkeypatch.setattr(explain, "run_eval", boom)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-eval"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm explain-eval: ") and err.count("\n") == 1
    assert "normal_" not in err and "tumor_" not in err and "Traceback" not in err



def test_deletion_summary_gives_the_difference_and_leaves_the_ratio_out_at_or_below_the_cutoff():
    def rows(cond, pairs, skipped=0):
        return ([{"condition": cond, "top_drop": t, "random_drop": r, "note": ""} for t, r in pairs]
                + [{"condition": cond, "top_drop": "", "random_drop": "", "note": "k >= n tiles: skipped"}] * skipped)
    out = explain.deletion_summary(rows("top1", [(2.0, 0.004), (1.0, -0.02), (3.0, 0.009)])
                                   + rows("top5", [(2.0, 0.5), (4.0, 0.3)], skipped=1)
                                   + rows("top20", [(1.0, DELETION_RATIO_MIN_RANDOM)]))
    t1 = out["top1"]
    assert t1["median_top_drop"] == 2.0 and t1["median_random_drop"] == 0.004
    assert t1["difference"] == pytest.approx(1.996) and t1["ratio"] is None
    assert t1["ratio_note"] == explain.RATIO_NOT_DEFINED == "not defined (random drop ≈ 0)"
    t5 = out["top5"]
    assert t5["n_slides"] == 2 and t5["n_skipped"] == 1 and t5["ratio"] == pytest.approx(3.0 / 0.4)
    assert out["top20"]["ratio"] is None                             # exactly at the cutoff: not above it
    assert out["top1pct"]["n_slides"] == 0 and out["top1pct"]["ratio"] is None
    assert out["top1pct"]["ratio_note"] == ""                        # nothing measured, nothing to explain


def test_the_report_says_not_defined_for_a_random_drop_below_the_cutoff(tmp_path, monkeypatch):
    from camelyon_mil import report
    paths = _eval_root(tmp_path, monkeypatch)
    explain.write_contributions(paths)
    res = explain.deletion_test(paths, paths.runs / "explain" / "deletion.csv")
    assert res["conditions"]["top1"]["median_random_drop"] <= DELETION_RATIO_MIN_RANDOM    # the case is real
    ctx = report.Ctx(paths, {}, None, tmp_path)
    lines = report._deletion_lines(ctx, {"deletion": explain._clean(res)}, [])
    row = next(ln for ln in lines if ln.startswith("| top1 |"))
    assert row.endswith("| not defined (random drop ≈ 0) |")
    assert re.search(r"\| top1pct \| .* \| \d+\.\d\d \|$", next(ln for ln in lines if ln.startswith("| top1pct |")))


def test_a_scored_test_114_is_reported_separately_and_kept_out_of_the_median(tmp_path, monkeypatch):
    assert NOT_EXHAUSTIVELY_ANNOTATED == ("test_114",)
    monkeypatch.setitem(CLASSES, "test_114", (1, "macro", 0))
    monkeypatch.setitem(PROB, "test_114", 0.9)
    monkeypatch.setitem(SIZES, "test_114", 10)
    paths = _eval_root(tmp_path, monkeypatch)
    n = 10
    tumour = [("Tumor", _square(0, 0, 672, 224))]                        # tiles 0-2
    _put_xml(paths, "test_001", tumour)
    _contrib_npz(paths, "test_001", np.array([3, 2, 1, 0, 0, 0, 0, 0, 0, 0], float), n)          # AUC 1
    _put_xml(paths, "test_114", tumour)
    _contrib_npz(paths, "test_114", np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], float), n)          # AUC 0
    res = explain.localisation(paths, paths.runs / "explain" / "localisation.csv")
    assert res["separate"] == {"test_114": 0.0}
    assert res["n_scored"] == 1 and res["median"] == 1.0 and res["q1"] == 1.0     # test_114 is not in the median
    with open(paths.runs / "explain" / "localisation.csv", newline="") as f:
        rows = {r["slide_id"]: r for r in csv.DictReader(f)}
    assert float(rows["test_114"]["auc"]) == 0.0 and "deviations entry 12" in rows["test_114"]["note"]


def test_an_annotation_with_an_unknown_group_is_recorded_and_skipped(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)

    def fake(url, timeout):
        group = "Gleason 3" if url.endswith("test_002.xml") else "Tumor"
        return FakeResp(_xml([(group, _square(0, 0, 672, 224))]).encode())
    res = explain.run_eval(paths, urlopen=fake)
    assert list(res["annotation_unreadable"]) == ["test_002"]
    assert "Gleason 3" in res["annotation_unreadable"]["test_002"]
    assert res["localisation"]["n_scored"] == 2                      # test_001 and test_005 still scored
    j = json.loads((paths.runs / "explain" / "explain.json").read_text())
    assert j["annotation_unreadable"] == res["annotation_unreadable"]


def _fail_test_slide(paths, sid, recorded):
    """sid becomes a recorded technical failure: no feature file, a row in failures-c16.csv, no prediction, and the
    predictions' companion recording `recorded` c16-test failures."""
    (paths.features / "c16" / f"{sid}.h5").unlink()
    failures_csv(paths, "c16").parent.mkdir(parents=True, exist_ok=True)
    failures_csv(paths, "c16").write_text(f"slide_id,stage,error,time\n{sid},extract,'no tissue',t\n")
    pred = paths.runs / "predictions" / "M.csv"
    pred.write_text("".join(ln for ln in pred.read_text().splitlines(True) if not ln.startswith(f"{sid},")))
    predict.companion_path(paths, "M").write_text(json.dumps(
        {"sets": {"c16-test": {"slides": 5, "scored": 5 - recorded, "failed": recorded}}}))


def test_a_c16_test_technical_failure_is_left_out_and_reported(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    _fail_test_slide(paths, "test_002", recorded=1)                     # a positive, the false negative
    res = explain.run_eval(paths, urlopen=_opener())
    assert res["technical_failures"] == ["test_002"]
    assert res["localisation"]["technical_failure"] == ["test_002"] and res["localisation"]["n_positive"] == 3
    assert res["error_review"] == {"false_negatives": 0, "false_positives": 1}
    assert not (paths.runs / "explain" / "contrib" / "test_002.npz").exists()


def test_a_missing_prediction_the_companion_does_not_record_is_refused(tmp_path, monkeypatch):
    paths = _eval_root(tmp_path, monkeypatch)
    _fail_test_slide(paths, "test_002", recorded=2)
    with pytest.raises(evaluate.EvaluationError, match="1 without a prediction.*2 technical failure"):
        explain._errors(paths)
    predict.companion_path(paths, "M").write_text("{ nope")
    with pytest.raises(evaluate.EvaluationError, match="not valid JSON"):
        explain._errors(paths)


def test_cm_explain_eval_prints_n_a_for_a_median_of_nothing(tmp_path, monkeypatch, capsys):
    paths = _eval_root(tmp_path, monkeypatch)
    monkeypatch.setattr(explain, "run_eval", lambda p, urlopen=None: {
        "localisation": {"n_positive": 3, "n_scored": 0, "median": None, "q1": None, "q3": None, "separate": {},
                         "no_tumour_tile": [], "annotation_missing": ["test_001", "test_002", "test_005"],
                         "annotation_unreadable": {}, "technical_failure": []},
        "deletion": {"n_slides": 0}, "error_review": {"false_negatives": 0, "false_positives": 0},
        "technical_failures": []})
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-eval"]) == 0
    out = capsys.readouterr().out
    assert "0 of 3 positive slides in the median, tile AUC median n/a (IQR n/a to n/a)" in out
