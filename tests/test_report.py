"""`cm report` (SAP §8): the figures and docs/results.md, from the result files, on synthetic roots under tmp_path.
The main fixture runs the real evaluate.run, so a drift between the writer and the reader of results.json fails here."""
import csv
import json
import re
import shutil
from pathlib import Path

import pytest
from helpers import evaluation_root
from PIL import Image

from camelyon_mil import cli, evaluate, report
from camelyon_mil.config import project_paths

_REPO = Path(__file__).resolve().parents[1]

FIGURES = [*report.FIGURES, *(f"example_{r}_{k}.png" for r in report.EXAMPLE_ROLES for k in ("map", "gallery"))]


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _explain_files(paths):
    """What explain.py writes under runs/explain/, by hand, for the slides model M gets right and wrong."""
    with open(paths.sealed / "c16_test_labels.csv", newline="") as f:
        y = {r["slide_id"]: int(r["class"] != "negative") for r in csv.DictReader(f)}
    with open(paths.runs / "predictions" / "M.csv", newline="") as f:
        prob = {r["slide_id"]: float(r["prob"]) for r in csv.DictReader(f) if r["set"] == "c16-test"}
    t = json.loads((paths.runs / "M" / "thresholds.json").read_text())["triage"]
    tp = sorted(s for s in prob if y[s] and prob[s] >= t)
    fn = sorted(s for s in prob if y[s] and prob[s] < t)
    fp = sorted(s for s in prob if not y[s] and prob[s] >= t)
    base = paths.runs / "explain"
    _write(base / "deletion.csv", ["slide_id", "condition", "n_tiles", "k", "top_drop", "random_drop", "note"],
           [[s, "top1", 50, 1, 1.5, 0.2, ""] for s in tp])
    _write(base / "error_review" / "error_review.csv", ["slide_id", "error", "category", "note"],
           [[s, "FN", "artefact" if i == 0 else "", ""] for i, s in enumerate(fn)]
           + [[s, "FP", "other", ""] for s in fp])
    _write(base / "localisation.csv", ["slide_id", "class", "n_tiles", "n_tumour", "n_excluded", "auc", "note"], [])
    _write(base / "clusters.csv", ["cluster", "slide_id", "tile_index", "distance"],
           [[i % 3, tp[i % len(tp)], i, 0.1] for i in range(9)])
    cond = {n: {"n_slides": len(tp), "n_skipped": 0, "median_top_drop": 2.0 - 0.3 * i, "median_random_drop": 0.2,
                "ratio": 10.0 - i} for i, n in enumerate(["top1", "top5", "top20", "top1pct", "top5pct"])}
    (base / "explain.json").write_text(json.dumps({
        "localisation": {"n_positive": 49, "n_scored": 47, "median": 0.8, "q1": 0.7, "q3": 0.9,
                         "no_tumour_tile": ["test_002"], "annotation_missing": ["test_003"]},
        "deletion": {"n_slides": len(tp), "conditions": cond},
        "error_review": {"false_negatives": len(fn), "false_positives": len(fp)},
        "not_exhaustively_annotated": [], "annotation_missing": ["test_003"],
        "annotation_http_status": {"test_003": 404}, "no_tumour_tile": ["test_002"]}))
    for s in {*tp, *fn, *fp}:
        for d in ("maps", "galleries"):
            (base / d).mkdir(exist_ok=True)
            Image.new("RGB", (20, 20), (200, 30, 30)).save(base / d / f"{s}.png")
    return tp, fn, fp


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    paths = evaluation_root(tmp_path_factory.mktemp("report"), c16_strength=1.5)
    evaluate.run(paths, n_boot=40)
    tp, fn, fp = _explain_files(paths)
    return paths, (tp, fn, fp)


@pytest.fixture
def root(e2e, tmp_path):
    """A fresh copy of the evaluated root, with the gate stubbed (the copy's git state is not the stamp's)."""
    dest = tmp_path / "copy"
    shutil.copytree(e2e[0].root, dest)
    shutil.rmtree(dest / "docs" / "figures", ignore_errors=True)
    (dest / "docs" / "results.md").unlink(missing_ok=True)
    return project_paths(dest)


def test_cm_report_writes_every_figure_and_the_document_from_the_real_results_shape(e2e, monkeypatch, capsys):
    paths, (tp, fn, fp) = e2e
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["report"]) == 0                       # the real gate passes on the evaluated root
    for name in FIGURES:
        png = paths.root / "docs" / "figures" / name
        assert png.stat().st_size > 0, name
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for name in report.FIGURES:
        with Image.open(paths.root / "docs" / "figures" / name) as im:
            assert round(im.info["dpi"][0]) == 150
    assert "wrote" in capsys.readouterr().out
    md = (paths.root / "docs" / "results.md").read_text()
    res = json.loads((paths.runs / "results" / "results.json").read_text())
    commit = res["stamp"]["stamp_commit"]
    assert md.startswith("# Results") and "Do not edit" in md and commit in md.split("\n\n")[1]
    assert re.search(r"\*\*H1: (met|not met)\.\*\*", md) and "## 13. Deviations" in md
    for title in ("Flow of slides and patients", "Set characteristics", "H1 and H2", "Operating points", "Calibration",
                  "Patient level", "Per hospital", "Adaptation", "Arms", "Tumour size", "Sensitivity analyses",
                  "Explainability", "Deviations", "Software"):
        assert re.search(rf"^## \d+\. {title}$", md, re.M), title
    assert "Not run" not in md


def test_the_examples_are_the_highest_scoring_slides_of_each_kind(e2e, tmp_path):
    paths, (tp, fn, fp) = e2e
    ctx = report.Ctx(paths, {}, None, tmp_path)
    ex = report.example_slides(ctx)
    with open(paths.runs / "predictions" / "M.csv", newline="") as f:
        logit = {r["slide_id"]: float(r["logit"]) for r in csv.DictReader(f) if r["set"] == "c16-test"}
    assert [ex["tp1"], ex["tp2"]] == sorted(tp, key=lambda s: -logit[s])[:2]
    assert ex["fn"] == max(fn, key=lambda s: logit[s]) and ex["fp"] == max(fp, key=lambda s: logit[s])


def test_estimates_have_three_decimals_the_interval_n_and_the_dagger():
    assert report.est({"point": 0.9123, "lo": 0.8712, "hi": 0.9471, "flagged": False}) == "0.912 (0.871–0.947)"
    assert report.est({"point": 0.9123, "lo": 0.8712, "hi": 0.9471, "flagged": True}) == "0.912 (0.871–0.947)†"
    assert report.est({"point": -0.0381, "lo": -0.5421, "hi": 0.2}) == "−0.038 (−0.542–0.200)"
    assert report.est({"point": None}) == "n/a" and report.est(None) == "n/a"
    assert report.n_text({"n": 129, "n_pos": 49, "n_neg": 80}) == "129 (49 pos, 80 neg)"


def test_a_flagged_interval_carries_the_dagger_and_the_footnote(root, monkeypatch):
    res_path = root.runs / "results" / "results.json"
    res = json.loads(res_path.read_text())
    res["h1"]["auc"]["flagged"] = True
    res_path.write_text(json.dumps(res))
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert re.search(r"\*\*H1: .*\n\n.*0\.\d{3} \(0\.\d{3}–[01]\.\d{3}\)†", md) or "†" in md.split("## 3.")[1]
    assert "† More than 1 % of the bootstrap resamples" in md


def test_without_h1_met_h2_is_reported_as_not_tested_and_descriptive(root, monkeypatch):
    res_path = root.runs / "results" / "results.json"
    res = json.loads(res_path.read_text())
    res["h1"]["met"] = False
    res["h2"].update(status="not tested", met=None, label="descriptive")
    res_path.write_text(json.dumps(res))
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert "**H1: not met.**" in md and "**H2: not tested (H1 not met); descriptive only.**" in md


def test_the_deviations_section_lists_every_row_the_firth_arms_and_the_changes(root, monkeypatch):
    res_path = root.runs / "results" / "results.json"
    res = json.loads(res_path.read_text())
    res["changes_since_stamp"] = " src/camelyon_mil/report.py | 2 +-"
    res["deviations"].append({"date": "2026-12-23", "sap_section": "§1 (Stamps)", "change": "the code differs",
                              "reason": "a typo", "decided_before": "", "consequence": "none"})
    res_path.write_text(json.dumps(res))
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    dev = md.split("## 13. Deviations")[1].split("## 14.")[0]
    assert len(res["deviations"]) >= 2 and all(d["change"][:30] in dev for d in res["deviations"])
    arms = res["recalibration_method"]
    assert arms["M"]["fine-tuned"] == "firth"
    assert re.search(r"- M: triggered for the fine-tuned fit", dev) and "- A-raw: not triggered" in dev
    assert "Changes since stamp 2" in dev and "src/camelyon_mil/report.py" in dev


def test_a_missing_explain_directory_leaves_its_section_out_with_the_reason(root, monkeypatch):
    shutil.rmtree(root.runs / "explain")
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    res = report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert re.search(r"## 12\. Explainability\n\nNot run: runs/explain/explain.json is missing", md)
    assert "deletion.png" not in res["figures"] and not (root.root / "docs" / "figures" / "deletion.png").exists()
    assert "roc_c16_test.png" in res["figures"] and "## 3. H1 and H2" in md


def test_a_missing_table_leaves_its_figure_out_and_a_missing_results_file_every_result_section(root, monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    (root.runs / "results" / "tables" / "roc_curves.csv").unlink()
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert "*Figure `roc_c16_test.png`: not run (runs/results/tables/roc_curves.csv is missing).*" in md
    assert not (root.root / "docs" / "figures" / "roc_c16_test.png").exists()
    (root.runs / "results" / "results.json").unlink()
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert md.count("Not run: runs/results/results.json is missing") >= 10 and "`abc`" in md


def test_the_gate_refuses_without_stamp_two_and_writes_nothing(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path, make_stamp=False)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["report"]) == 1
    assert "cm report: no stamp 2" in capsys.readouterr().err
    assert not (paths.root / "docs" / "results.md").exists() and not (paths.root / "docs" / "figures").exists()


def test_the_document_names_no_training_slide_and_no_case_number_and_the_author_is_not_gendered(e2e):
    md = (e2e[0].root / "docs" / "results.md").read_text() if (e2e[0].root / "docs" / "results.md").exists() else ""
    if not md:
        report.run(e2e[0])
        md = (e2e[0].root / "docs" / "results.md").read_text()
    assert not re.search(r"\b(normal|tumor)_\d{3}\b", md) and not re.search(r"case (number|no)", md, re.I)
    assert not re.search(r"\b(he|she|his|her|him)\b", md, re.I)
    assert "a physician, not a pathologist" in md or "a physician but not a pathologist" in md
    assert set(re.findall(r"example_\w+\.png", md)) <= set(FIGURES)
    for sid in re.findall(r"`(test_\d+)`", md):
        assert re.fullmatch(r"test_\d{3}", sid)


def test_an_example_without_a_slide_is_left_out_with_the_reason(root, monkeypatch):
    path = root.runs / "explain" / "error_review" / "error_review.csv"
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["error"] != "FP"]
    _write(path, ["slide_id", "error", "category", "note"],
           [[r["slide_id"], r["error"], r["category"], r["note"]] for r in rows])
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert "highest-scoring false positive: not run" in md
    assert not (root.root / "docs" / "figures" / "example_fp_map.png").exists()
    assert (root.root / "docs" / "figures" / "example_fn_map.png").exists()


def test_the_data_validation_counts_and_scanner_table_come_from_the_validation_document(root, monkeypatch):
    shutil.copyfile(_REPO / "docs" / "data-validation.md", root.root / "docs" / "data-validation.md")
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    md = (root.root / "docs" / "results.md").read_text()
    assert "- CAMELYON16, " in md and "feature files" in md and "**Scanners per centre**" in md
    assert "| c16 | 0 | 245 |" in md and "Data validation: not run" not in md


def _patch_res(root, fn):
    path = root.runs / "results" / "results.json"
    res = json.loads(path.read_text())
    fn(res)
    path.write_text(json.dumps(res))
    return res


def _run(root, monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {"stamp_commit": "abc"})
    report.run(root)
    return (root.root / "docs" / "results.md").read_text()


def test_the_firth_block_belongs_to_deviation_one_even_when_another_row_mentions_firth(root, monkeypatch):
    def add(res):
        res["deviations"][0]["sap_section"] = "§6.6 (2) and (3)"
        res["deviations"].append({"date": "2026-12-23", "sap_section": "§7.3", "change": "Firth also used elsewhere",
                                  "reason": "r", "decided_before": "", "consequence": "c"})
    _patch_res(root, add)
    dev = _run(root, monkeypatch).split("## 13. Deviations")[1].split("## 14.")[0]
    assert dev.count("penalised likelihood), per arm") == 1 and "**Deviation 1 (Firth's" in dev


def test_the_firth_block_falls_back_to_the_first_row(root, monkeypatch):
    _patch_res(root, lambda res: res["deviations"][0].update(sap_section="§9"))
    assert "**Deviation 1 (Firth's" in _run(root, monkeypatch)


def test_a_malformed_section_is_reported_unreadable_and_the_rest_of_the_report_is_written(root, monkeypatch):
    def break_it(res):
        del res["h1"]["met"]
        del res["counts"]["c16-test"]["scored"]
        del res["arms"]
        res["deviations"][0].pop("change")
        res["worst_case"] = 7                       # a shape no section expects
    _patch_res(root, break_it)
    ex = root.runs / "explain" / "explain.json"
    j = json.loads(ex.read_text())
    del j["deletion"]
    ex.write_text(json.dumps(j))
    (root.runs / "explain" / "clusters.csv").write_text("cluster,slide\n0,test_001\n")
    md = _run(root, monkeypatch)
    assert "Unreadable: runs/results/results.json lacks h1.met" in md
    assert "Unreadable: runs/results/results.json (counts) lacks scored" in md
    assert "Unreadable: runs/results/results.json lacks arms" in md
    assert "Unreadable: runs/explain/explain.json lacks deletion" in md
    assert "Unreadable: runs/explain/clusters.csv lacks slide_id" in md
    for title in ("Operating points", "Patient level", "Software"):
        sec = md.split(f". {title}\n")[1].split("\n## ")[0]
        assert "Unreadable" not in sec and "Not run" not in sec
    assert "## 12. Explainability" in md and "Error review" in md           # the other parts of the section stay


def test_a_results_file_that_is_not_json_is_unreadable_not_not_run(root, monkeypatch):
    (root.runs / "results" / "results.json").write_text("{ nope")
    md = _run(root, monkeypatch)
    assert md.count("Unreadable: runs/results/results.json is not valid JSON") >= 10
    assert "Not run: runs/results" not in md


def test_h2_follows_h1s_decision_and_prints_the_files_own_status(root, monkeypatch):
    _patch_res(root, lambda res: res["h1"].update(met=True) or res["h2"].update(status="tested", met=False))
    md = _run(root, monkeypatch)
    assert "**H1: met.**" in md and "**H2: not met.**" in md and "Status in results.json: tested." in md
    _patch_res(root, lambda res: res["h2"].update(status="not tested"))
    assert "Status in results.json: not tested." in _run(root, monkeypatch)
    _patch_res(root, lambda res: res["h1"].update(met=None))
    assert "Unreadable: runs/results/results.json lacks h1.met" in _run(root, monkeypatch)


def test_the_flag_fraction_comes_from_results_json_and_every_flag_mark_is_explained(root, monkeypatch):
    def flag(res):
        res["constants"]["UNDEFINED_FLAG_FRACTION"] = 0.05
        for e in res["slide_level"]["M"]["unadapted"].values():
            e["auc"]["flagged"] = True
    _patch_res(root, flag)
    md = _run(root, monkeypatch)
    assert "† More than 5 % of the bootstrap resamples" in md and "More than 1 %" not in md
    for fig in ("roc_c16_test", "roc_c17_h2", "calibration_c17", "forest_hospitals", "forest_adaptation",
                "forest_arms"):
        line = next(ln for ln in md.splitlines() if f"figures/{fig}.png" in ln)
        assert "Flagged estimates are marked: † flagged: more than 5 % of resamples undefined" in line, fig


def test_figure_text_is_at_least_8_pt_and_a_flagged_forest_names_its_mark(root, monkeypatch):
    from matplotlib.text import Text

    sizes, legends = [], []
    real_save = report._save

    def spy(fig, path):
        sizes.extend((path.name, t.get_fontsize()) for t in fig.findobj(Text) if t.get_text() and t.get_visible())
        legends.extend((path.name, t.get_text()) for t in fig.findobj(Text) if t.get_text().startswith("† flagged"))
        real_save(fig, path)
    monkeypatch.setattr(report, "_save", spy)
    _patch_res(root, lambda res: res["arms"]["M minus A-raw"]["unadapted"]["c16-test"]["auc"].update(flagged=True))
    _run(root, monkeypatch)
    assert sizes and min(s for _, s in sizes) >= 8, sorted(set(sizes), key=lambda t: t[1])[:3]
    assert ("forest_arms.png", report.Ctx.flag_short.fget(report.Ctx(root, {}, json.loads(
        (root.runs / "results" / "results.json").read_text()), root.root / "docs"))) in legends


def test_the_adaptation_figure_is_sized_to_read_at_full_size(root, monkeypatch):
    _run(root, monkeypatch)
    with Image.open(root.root / "docs" / "figures" / "forest_adaptation.png") as im:
        assert im.size[0] >= 1700 and im.size[1] >= 1400


def test_the_clusters_figure_is_copied_and_linked(root, monkeypatch):
    Image.new("RGB", (30, 30), (1, 2, 3)).save(root.runs / "explain" / "clusters.png")
    md = _run(root, monkeypatch)
    assert (root.root / "docs" / "figures" / "clusters.png").stat().st_size > 0 and "](figures/clusters.png)" in md
    (root.runs / "explain" / "clusters.png").unlink()
    assert "Cluster example tiles: not run" in _run(root, monkeypatch)


def test_the_software_section_names_its_machine_and_reads_the_sap_resample_count(root, monkeypatch):
    md = _run(root, monkeypatch)
    sec = md.split(". Software\n")[1]
    assert "software on the machine that ran `cm report`" in sec
    _patch_res(root, lambda res: res.update(software={"python": "3.12.16", "numpy": "2.5.5"}, n_boot=5))
    sec = _run(root, monkeypatch).split(". Software\n")[1]
    assert "- python: 3.12.16" in sec and "not the SAP's 10,000" in sec and "machine that ran" not in sec


def test_the_report_reads_what_the_real_explain_writers_produce(tmp_path, monkeypatch):
    """explain.run_eval and explain.run on the synthetic roots of test_explain_eval, then the report: a change of a
    column or key in deletion.csv, localisation.csv, error_review.csv, clusters.csv or explain.json fails here."""
    import numpy as np
    import test_explain_eval as tee

    rng = np.random.default_rng(0)
    write = tee._write_h5
    monkeypatch.setattr(tee, "_write_h5", lambda p, f: write(p, (f + rng.normal(0, 0.1, f.shape)).astype(np.float16)))
    for s in tee.SIZES:
        monkeypatch.setitem(tee.SIZES, s, 300)             # enough top-1 % tiles for the 8 clusters
    paths = tee._eval_root(tmp_path, monkeypatch)
    from camelyon_mil import explain
    explain.run_eval(paths, urlopen=tee._opener())
    explain.run(paths)
    res = report.run(paths)
    md = (paths.root / "docs" / "results.md").read_text()
    sec = md.split("## 12. Explainability")[1].split("## 13.")[0]
    assert "Unreadable" not in sec and "Not run" not in sec.replace("Not run: runs/results", "")
    assert "Localisation." in sec and "Deletion test." in sec and "Error review." in sec
    assert {"deletion.png", "clusters.png", "example_tp1_map.png", "example_fp_gallery.png",
            "example_fn_map.png"} <= set(res["figures"])
    for sid in ("test_001", "test_005"):
        assert sid in sec                                   # the true positives, as examples
    assert re.search(r"\| top1 \| 2 \|", sec)
