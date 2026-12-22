import csv
import json
import subprocess

import h5py
import pytest

from camelyon_mil import config, gitinfo, glass, hospitals, validation
from camelyon_mil.overlap import MIN_SCORE

GIT = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *GIT, *args], check=True, capture_output=True)


def _h5(path, **attrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = True
        for k, v in {"mask_method": config.MASK_METHOD, **attrs}.items():
            f.attrs[k] = json.dumps(v)


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_hanley_mcneil_reproduces_the_spec():
    assert validation.hanley_mcneil_halfwidth(0.95, 49, 80) == pytest.approx(0.0441, abs=5e-4)    # spec: ±0.045
    assert validation.hanley_mcneil_halfwidth(0.95, 98, 160) < validation.hanley_mcneil_halfwidth(0.95, 49, 80)


def test_gitinfo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-qm", "x")
    assert len(gitinfo.git_head(tmp_path)) == 40 and gitinfo.tracked_changes(tmp_path) == []
    (tmp_path / "b.txt").write_text("untracked")
    assert gitinfo.tracked_changes(tmp_path) == []
    assert gitinfo.is_tracked(tmp_path, "a.txt") and not gitinfo.is_tracked(tmp_path, "b.txt")
    (tmp_path / "a.txt").write_text("2")
    assert gitinfo.tracked_changes(tmp_path)


def test_a_report_without_inputs_names_the_commands(tmp_path):
    text = validation.build_report(config.project_paths(tmp_path))
    assert text.startswith("# Data validation\n") and "not run yet: `cm metadata`" in text
    for cmd in ("cm probe --set c17", "cm qc-hospitals", "cm qc-overlap", "cm qc-glass", "cm qc-tumour",
                "cm qc-tissue", "cm split", "cm qc-cases", "cm qc-contact --set c17"):
        assert f"`{cmd}`" in text, cmd


def test_a_full_report_shows_each_checks_numbers(tmp_path):
    paths = config.project_paths(tmp_path)
    _h5(paths.features / "c16" / "normal_001.h5", fetch="whole", md5_verified=True)
    _h5(paths.features / "c16" / "normal_002.h5", fetch="range", md5_verified=False)
    share = {f + "_share": 1.0 for f in hospitals.FIELDS}
    _csv(paths.qc / "hospital_centres.csv",
         [{"dataset": d, "center": c, "slides": 2, **dict.fromkeys(hospitals.FIELDS, m), **share}
          for d, c, m in (("c16", 0, "3D Histech"), ("c17", 3, "Philips"))])
    _csv(paths.qc / "hospital_matches.csv", [{"c17_center": 3, "c16_center": 0, "fields_equal": 0, "differ": "vendor"}])
    _csv(paths.docs_data / "hospital-mapping.csv",
         [{"dataset": "c17", "center": 3, "hospital": "Rijnstate", "in_c16": "no", "basis": "scanner"}])
    _csv(paths.qc / "overlap_candidates.csv", [{"kind": "c16-c17", "a": "normal_001", "b": "patient_060_node_1",
                                                "coarse": 0.95, "score": 0.93}])
    _csv(paths.qc / "overlap_nearest.csv",
         [{"c17_slide": "patient_060_node_1", "patient_id": "patient_060", "nearest_c16": "normal_001",
           "coarse_c16": 0.95, "score_c16": 0.93, "nearest_c17": "patient_061_node_0", "coarse_c17": 0.5,
           "score_c17": 0.31},
          {"c17_slide": "patient_061_node_0", "patient_id": "patient_061", "nearest_c16": "normal_002",
           "coarse_c16": 0.6, "score_c16": 0.41, "nearest_c17": "patient_060_node_1", "coarse_c17": 0.5,
           "score_c17": 0.31}])
    _csv(paths.docs_data / "c17_duplicates.csv",
         [{"c17_slide": "patient_060_node_1", "patient_id": "patient_060", "other_slide": "normal_001",
           "score": 0.93, "decision": "duplicate", "note": ""}])
    _csv(paths.docs_data / "c17_split.csv",
         [{"patient_id": "patient_060", "center": 3, "role": "excluded", "note": "duplicate of normal_001"},
          {"patient_id": "patient_061", "center": 3, "role": "held-out", "note": ""}])
    _csv(paths.qc / "tumour_coverage.csv",
         [{"slide_id": "tumor_001", "mask_method": "m", "lesions": 7, "tumour_mm2": 1, "pct_in_mask": 100,
           "pct_in_tiles": 99.3, "lesions_missed": 0, "lesions_unmeasured": 0, "lesions_excluded": 1,
           "lesions_excluded_missed": 0}])
    _csv(paths.qc / "tissue_dice.csv",
         [{"slide_id": "normal_001", "mask_method": "m", "dice": 0.9, "precision": 0.95, "recall": 0.85},
          {"slide_id": "normal_002", "mask_method": "m", "dice": 0.7, "precision": 0.9, "recall": 0.6}])
    _csv(paths.qc / "glass.csv",
         [{**dict.fromkeys(glass.COLUMNS, ""), "dataset": "c16", "slide_id": "test_116", "center": 1, "glass": 0.133,
           "mask_fraction": 0.998, "flagged": True, "tinted": True, "guard_threshold": 0.164,
           "guard_mask_fraction": 0.31, "recall": 0.99, "guard_recall": 0.8}])
    _csv(paths.meta / "c17_split_counts.csv",
         [{"center": 3, "role": "held-out", "patients": 15, "patients_positive": 6, "slides": 75,
           "slides_negative": 55, "slides_itc": 5, "slides_micro": 5, "slides_macro": 10},
          {"center": 3, "role": "excluded", "patients": 1, "patients_positive": "", "slides": 5,
           "slides_negative": "", "slides_itc": "", "slides_micro": "", "slides_macro": ""}])
    text = validation.build_report(paths)
    assert "| range | no | 1 |" in text and "| whole | yes | 1 |" in text
    assert "Rijnstate" in text and "c16-c17 1" in text and "duplicates: 1" in text
    assert f"score at 64 µm/px ≥ {MIN_SCORE}" in text
    assert "best CAMELYON16 fine score: max 0.930, median 0.670, over 2 slides" in text
    assert "excluded from the held-out set: patient_060" in text
    assert "7 lesions" in text and "0 missed" in text and "dice median 0.800" in text
    assert "c16: 1 of 1 slides flagged" in text
    assert f"{validation.hanley_mcneil_halfwidth(0.95, 15, 60):.3f}" in text and "centres 3" in text
    assert f"{validation.hanley_mcneil_halfwidth(0.95, 49, 80):.3f}" in text


def test_write_report(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "x").write_text("x")
    _git(tmp_path, "add", "x")
    _git(tmp_path, "commit", "-qm", "x")
    out = validation.write_report(config.project_paths(tmp_path))
    first, second = out.read_text().splitlines()[:2]
    assert out == tmp_path / "docs" / "data-validation.md" and first == "# Data validation"
    assert "`cm data-report`" in second and gitinfo.git_head(tmp_path) in second


def _centres(paths, **share):
    _csv(paths.qc / "hospital_centres.csv",
         [{"dataset": "c16", "center": 0, "slides": 60, **dict.fromkeys(hospitals.FIELDS, "x"),
           **{f + "_share": 1.0 for f in hospitals.FIELDS}, **share}])


def test_the_hospital_shares_are_whole_percentages(tmp_path):
    paths = config.project_paths(tmp_path)
    _centres(paths, manufacturer_share=59 / 60, tile_share=0.5)
    text = validation.build_report(paths)
    assert "| 98 % |" in text and "| 50 % |" in text and "| 100 % |" in text and "0.98333" not in text


def _coverage(paths, *rows):
    base = {"mask_method": "m", "lesions": 2, "tumour_mm2": 1, "pct_in_mask": 100, "pct_in_tiles": 99.3,
            "lesions_missed": 0, "lesions_unmeasured": 0, "lesions_excluded": 1, "lesions_excluded_missed": 1}
    _csv(paths.qc / "tumour_coverage.csv", [{"slide_id": f"tumor_00{k}", **base, **r} for k, r in enumerate(rows, 1)])


def test_the_tumour_coverage_skips_a_slide_without_annotated_area_and_reports_the_excluded_missed(tmp_path):
    paths = config.project_paths(tmp_path)
    _coverage(paths, {"pct_in_tiles": "nan"}, {"pct_in_tiles": 97.5}, {"pct_in_tiles": 99.0})
    text = validation.build_report(paths)
    assert "6 lesions on 3 CAMELYON16" in text
    assert "3 wholly inside exclusions (3 of them touched by no kept tile)" in text
    assert "Least tumour area in kept tiles: 97.5 % (tumor_002)" in text
    _coverage(paths, {"pct_in_tiles": "nan"})
    assert "Least tumour area" not in validation.build_report(paths)


def test_the_header_flags_uncommitted_changes_to_tracked_files_but_not_the_reports_own(tmp_path):
    _git(tmp_path, "init", "-q")
    for name in ("a.txt", "docs/data-validation.md"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("1")
        _git(tmp_path, "add", name)
    _git(tmp_path, "commit", "-qm", "x")
    paths = config.project_paths(tmp_path)
    assert "uncommitted" not in validation.build_report(paths)
    (tmp_path / "docs" / "data-validation.md").write_text("2")
    assert "uncommitted" not in validation.build_report(paths)
    (tmp_path / "a.txt").write_text("2")
    assert "at git commit " in (text := validation.build_report(paths))
    assert ", with uncommitted changes to 1 tracked files. Do not edit" in text


def test_the_overlap_text_states_the_constants_it_runs_with(tmp_path, monkeypatch):
    paths = config.project_paths(tmp_path)
    _csv(paths.qc / "overlap_candidates.csv", [{"kind": "c16-c17", "a": "a", "b": "b", "coarse": 0.9, "score": 0.9}])
    monkeypatch.setattr(validation, "REFINE_TOP", 5)
    monkeypatch.setattr(validation, "REFINE_MIN", 0.6)
    monkeypatch.setattr(validation, "MIN_SCORE", 0.3)
    text = validation.build_report(paths)
    assert "coarse registration score is ≥ 0.60" in text and "among the 5 best in each group" in text
    assert "a CAMELYON16 test slide's pairs to CAMELYON16 training slides" in text
    assert "score at 64 µm/px ≥ 0.30" in text
    assert "perceptual" not in text and "best 3" not in text


def test_the_case_number_paragraph_comes_from_the_files(tmp_path):
    paths = config.project_paths(tmp_path)
    _csv(paths.qc / "case_counts.csv", [{"measure": m, "value": v} for m, v in [
        ("slides c16-train", 270), ("slides c16-test", 129), ("slides c17", 500), ("with case c16-train", 269),
        ("with case c16-test", 129), ("with case c17", 0), ("repeated c16-train", 0), ("repeated c16-test", 0),
        ("repeated train-test", 1), ("repeated c16-c17", 0), ("shared test", 1)]])
    _csv(paths.qc / "case_numbers.csv", [{"test_slide": "test_116", "center": 1, "shares_with": "c16-train"}])
    text = validation.build_report(paths)
    assert ("398 of 399 CAMELYON16 slides carry one; CAMELYON17: 0 of 500. Cases repeated within train: 0; within "
            "test: 0; across train and test: 1; across CAMELYON16 and CAMELYON17: 0. CAMELYON16 test slides sharing "
            "a case with another slide: test_116 (with c16-train); handled in `docs/SAP.md` §3.2.") in text
    assert "not run yet: `cm qc-cases`" not in text
    (paths.qc / "case_numbers.csv").write_text("test_slide,center,shares_with\n")            # no test slide shares one
    assert "with another slide: none." in validation.build_report(paths)


def test_the_contact_sheets_present_are_listed(tmp_path):
    paths = config.project_paths(tmp_path)
    for name in ("contact_sheet_c16.png", "contact_sheet_c17_2.png", "contact_sheet_c17_10.png",
                 "contact_sheet_c17_1.png"):
        (paths.qc / name).parent.mkdir(parents=True, exist_ok=True)
        (paths.qc / name).write_bytes(b"")
    text = validation.build_report(paths)
    assert ("CAMELYON16: `data/qc/contact_sheet_c16.png`; CAMELYON17: `data/qc/contact_sheet_c17_1.png`, "
            "`data/qc/contact_sheet_c17_2.png`, `data/qc/contact_sheet_c17_10.png`.") in text
