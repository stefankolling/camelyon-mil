import csv
import json

import pytest

from camelyon_mil import cases, cli, config

DERIV = 'use-BigTIFF=1,sourceFilename="{name}"'


def _probe(paths, dataset, sid, center, case=None, text=None):
    meta = {"vendor": "philips"}
    if case is not None or text is not None:
        meta["philips.DICOM_DERIVATION_DESCRIPTION"] = text or DERIV.format(name=f"{case} - 2011-05-02 10.00.00.1111")
    d = paths.qc / "probe" / dataset
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.json").write_text(json.dumps({"slide_id": sid, "dataset": dataset, "center": center,
                                               "metadata": meta}))


@pytest.fixture
def paths(tmp_path):
    p = config.project_paths(tmp_path)
    _probe(p, "c16", "normal_001", 0, "AB12-34567")
    _probe(p, "c16", "normal_002", 0, "AB12-34567")           # a repeat within train
    _probe(p, "c16", "tumor_001", 1, "CD99_1234")
    _probe(p, "c16", "tumor_002", 1)                          # no case number
    _probe(p, "c16", "test_001", 0, "AB12-34567")             # shares with train (and a repeat of it)
    _probe(p, "c16", "test_002", 1, "EF55-12345")
    _probe(p, "c16", "test_003", 1, "EF55-12345")             # shares with test_002: within test
    _probe(p, "c16", "test_004", 0, "ZZ10-99999")             # unique
    _probe(p, "c16", "test_005", 1, "CD99_1234")              # train case again, and a c17 slide has it too
    _probe(p, "c17", "patient_000_node_0", 0, "CD99_1234")
    _probe(p, "c17", "patient_001_node_0", 0)
    return p


def test_the_pattern_reads_the_case_number_after_the_source_file_name_only():
    assert cases.case_number({"metadata": {"k": 'x sourceFilename="ab12-345 - 2011"'}}) == "AB12-345"
    assert cases.case_number({"metadata": {"k": 'sourceFilename = "17_00123 - x"'}}) == "17_00123"
    assert cases.case_number({"metadata": {"k": "AB12-345 without the key"}}) is None
    assert cases.case_number({"metadata": {"k": 12}}) is None and cases.case_number({}) is None


def test_the_counts_are_per_group_and_per_kind_of_repeat(paths):
    s = cases.run(paths)
    assert s["slides"] == {"c16-train": 4, "c16-test": 5, "c17": 2}
    assert s["with_case"] == {"c16-train": 3, "c16-test": 5, "c17": 1}
    assert s["repeated"] == {"c16-train": 1, "c16-test": 1, "train-test": 2, "c16-c17": 1}
    assert s["shared_test"] == 4


def test_the_table_lists_the_test_slides_that_share_a_case_by_group_never_by_id_or_number(paths):
    cases.run(paths)
    text = (paths.qc / "case_numbers.csv").read_text()
    rows = list(csv.DictReader(text.splitlines()))
    assert [r["test_slide"] for r in rows] == ["test_001", "test_002", "test_003", "test_005"]
    assert {r["test_slide"]: r["shares_with"] for r in rows}["test_005"] == "c16-train;c17"
    counts = (paths.qc / "case_counts.csv").read_text()
    for forbidden in ("normal_", "tumor_", "patient_", "AB12", "CD99", "EF55", "ZZ10", "34567"):
        assert forbidden not in text + counts


def test_cm_qc_cases_prints_counts_only(paths, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["qc-cases"]) == 0
    out = capsys.readouterr().out
    assert "c16-test 5 of 5" in out and "across train and test: 2" in out and "4 CAMELYON16 test slides" in out
    for forbidden in ("normal_", "tumor_", "patient_", "test_0", "AB12", "CD99", "EF55", "ZZ10"):
        assert forbidden not in out
