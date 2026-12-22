import csv

import numpy as np
import pytest

from camelyon_mil import config, manifest, split
from camelyon_mil.manifest import SlideRecord

DUP_HEADER = "c17_slide,patient_id,other_slide,score,decision,note\n"


def _patients(n_pos_per_centre=(8, 9, 10, 4, 0)):
    out = []
    for c, n_pos in enumerate(n_pos_per_centre):
        for k in range(20):
            out.append((f"patient_{20 * c + k:03d}", c, k < n_pos))
    return out


def test_stage_to_node_status():
    assert split.patient_positive("pN1mi") and split.patient_positive("pN2")
    assert not split.patient_positive("pN0") and not split.patient_positive("pN0(i+)")    # ITC is node-negative
    with pytest.raises(split.SplitError):
        split.patient_positive("pNx")


@pytest.mark.parametrize("sizes, want", [({False: 12, True: 8}, {False: 3, True: 2}),
                                         ({False: 11, True: 9}, {False: 3, True: 2}),
                                         ({False: 16, True: 4}, {False: 4, True: 1}),
                                         ({False: 20}, {False: 5})])
def test_allocate_is_proportional_by_largest_remainder(sizes, want):
    assert split.allocate(sizes, 5, np.random.default_rng(0)) == want


def test_a_tie_is_broken_at_random_but_the_total_holds():
    seen = {split.allocate({False: 10, True: 10}, 5, np.random.default_rng(s))[True] for s in range(40)}
    assert seen == {2, 3}
    with pytest.raises(split.SplitError):
        split.allocate({False: 3}, 5, np.random.default_rng(0))


def test_each_centre_gives_five_patients_stratified_and_the_rest_are_held_out():
    pts = _patients()                                    # positives per centre: 8, 9, 10, 4, 0 of 20
    roles = split.split_patients(pts, seed=7)
    assert set(roles) == {p for p, _, _ in pts} and set(roles.values()) == {"adaptation", "held-out"}
    want_pos = {8: {2}, 9: {2}, 10: {2, 3}, 4: {1}, 0: {0}}         # 10 of 20 is a tie: 2 or 3
    for c in range(5):
        mine = [(p, pos) for p, cc, pos in pts if cc == c]
        assert sum(roles[p] == "adaptation" for p, _ in mine) == 5
        n_pos = sum(pos for _, pos in mine)
        assert sum(pos for p, pos in mine if roles[p] == "adaptation") in want_pos[n_pos]


def test_the_split_depends_on_the_seed_only_never_on_input_order():
    pts = _patients()
    shuffled = [pts[i] for i in np.random.default_rng(1).permutation(len(pts))]
    assert split.split_patients(pts, seed=7) == split.split_patients(shuffled, seed=7)
    assert split.split_patients(pts, seed=7) != split.split_patients(pts, seed=8)


def test_a_held_out_duplicate_is_excluded_and_an_adaptation_one_keeps_its_role():
    roles = {"patient_001": "held-out", "patient_002": "adaptation", "patient_003": "held-out"}
    dup = {"patient_001": "duplicate of tumor_010 (patient_001_node_2)",
           "patient_002": "duplicate of normal_020 (patient_002_node_0)"}
    got = split.apply_duplicates(roles, dup)
    assert got["patient_001"] == ("excluded", dup["patient_001"])
    assert got["patient_002"] == ("adaptation", dup["patient_002"])
    assert got["patient_003"] == ("held-out", "")


def test_read_duplicates(tmp_path):
    p = tmp_path / "d.csv"
    with pytest.raises(split.SplitError, match="missing"):
        split.read_duplicates(p)
    p.write_text(DUP_HEADER)
    assert split.read_duplicates(p) == {}
    p.write_text(DUP_HEADER
                 + "patient_001_node_2,patient_001,tumor_010,0.62,duplicate,\n"
                 + "patient_004_node_0,patient_004,normal_020,0.31,distinct,\n")
    assert split.read_duplicates(p) == {"patient_001": "duplicate of tumor_010 (patient_001_node_2)"}
    p.write_text(DUP_HEADER + "patient_001_node_2,patient_001,x,0.62,maybe,\n")
    with pytest.raises(split.SplitError, match="maybe"):
        split.read_duplicates(p)


def _project(tmp_path, seed=7):
    """A manifest of 100 patients × 5 nodes, their labels, and one confirmed duplicate of a held-out patient."""
    paths = config.project_paths(tmp_path)
    pts = _patients()
    recs, labels = [], []
    for pid, c, pos in pts:
        labels.append({"slide_id": pid, "level": "patient", "stage": "pN1" if pos else "pN0", "center": str(c)})
        for n in range(5):
            sid = f"{pid}_node_{n}"
            recs.append(SlideRecord(sid, "c17", "labelled", c, pid, f"CAMELYON17/images/{sid}.tif", 1, "", ""))
            stage = "macro" if pos and n == 0 else ("itc" if not pos and n == 1 else "negative")
            labels.append({"slide_id": sid, "level": "slide", "stage": stage, "center": str(c)})
    manifest.write_records(paths.manifest, recs)
    manifest.write_dicts(paths.sealed / "c17_labels.csv", labels)
    held = sorted(p for p, r in split.split_patients(pts, seed=seed).items() if r == "held-out")[0]
    dup = paths.docs_data / "c17_duplicates.csv"
    dup.parent.mkdir(parents=True)
    dup.write_text(DUP_HEADER + f"{held}_node_3,{held},tumor_010,0.62,duplicate,\n")
    return paths, held


def test_run_writes_the_split_without_labels_and_the_counts(tmp_path):
    paths, held = _project(tmp_path)
    rows = split.run(paths, seed=7)
    text = (paths.docs_data / "c17_split.csv").read_text()
    assert len(rows) == 100 and text.count("\n") == 101
    for leak in ("pN", "macro", "micro", "itc", "negative"):
        assert leak not in text, leak
    roles = {r["patient_id"]: r for r in rows}
    assert roles[held]["role"] == "excluded" and "tumor_010" in roles[held]["note"]
    for c in range(5):
        assert sum(r["role"] == "adaptation" for r in rows if r["center"] == c) == 5
    with open(paths.meta / "c17_adaptation_labels.csv") as f:
        adapt = list(csv.DictReader(f))
    assert len(adapt) == 125
    assert {a["patient_id"] for a in adapt} == {p for p, r in roles.items() if r["role"] == "adaptation"}
    with open(paths.meta / "c17_split_counts.csv") as f:
        counts = list(csv.DictReader(f))
    assert sum(int(c["slides"]) for c in counts) == 500 and sum(int(c["patients"]) for c in counts) == 100
    excluded = [c for c in counts if c["role"] == "excluded"]
    assert sum(int(c["patients"]) for c in excluded) == 1
    cols = ["patients_positive", "slides_negative", "slides_itc", "slides_micro", "slides_macro"]
    assert all(c[k] == "" for c in excluded for k in cols)                                   # no label
    assert all(c[k] != "" for c in counts if c["role"] != "excluded" for k in cols)


def test_the_split_is_drawn_once(tmp_path):
    paths, _ = _project(tmp_path)
    split.run(paths, seed=7)
    before = (paths.docs_data / "c17_split.csv").read_bytes()
    split.run(paths, seed=7)
    assert (paths.docs_data / "c17_split.csv").read_bytes() == before      # the same inputs: left as it is
    (paths.docs_data / "c17_duplicates.csv").write_text(DUP_HEADER)
    with pytest.raises(split.SplitError, match="would change"):
        split.run(paths, seed=7)


def _dup(paths, *rows):
    (paths.docs_data / "c17_duplicates.csv").write_text(DUP_HEADER + "".join(r + "\n" for r in rows))


def test_a_sheet_naming_an_unknown_patient_is_refused(tmp_path):
    paths, _ = _project(tmp_path)
    _dup(paths, "patient_999_node_1,patient_999,tumor_010,0.62,duplicate,")
    with pytest.raises(split.SplitError, match="patient_999"):
        split.run(paths, seed=7)
    _dup(paths, "patient_001_node_1,patient_001,patient_998_node_2,0.62,duplicate,")      # the other side unknown
    with pytest.raises(split.SplitError, match="patient_998"):
        split.run(paths, seed=7)
    assert not (paths.docs_data / "c17_split.csv").exists()


def test_a_slide_that_is_not_its_patients_is_refused(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(DUP_HEADER + "patient_002_node_1,patient_001,tumor_010,0.62,duplicate,\n")
    with pytest.raises(split.SplitError, match="does not belong"):
        split.read_duplicates(p)
    p.write_text(DUP_HEADER + "patient_0011_node_1,patient_001,tumor_010,0.62,duplicate,\n")
    with pytest.raises(split.SplitError, match="does not belong"):
        split.read_duplicates(p)


def test_a_c17_c17_duplicate_notes_both_patients_and_a_c16_one_only_the_row(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(DUP_HEADER + "patient_001_node_2,patient_001,patient_042_node_0,0.62,duplicate,\n")
    got = split.read_duplicates(p)
    assert got == {"patient_001": "duplicate of patient_042_node_0 (patient_001_node_2)",
                   "patient_042": "duplicate of patient_001_node_2 (patient_042_node_0)"}
    p.write_text(DUP_HEADER + "patient_001_node_2,patient_001,tumor_010,0.62,duplicate,\n")
    assert set(split.read_duplicates(p)) == {"patient_001"}


@pytest.mark.parametrize("held_side", [0, 1])
def test_a_c17_c17_duplicate_excludes_the_held_out_side(tmp_path, held_side):
    paths, _ = _project(tmp_path)
    roles = split.split_patients(_patients(), seed=7)
    held = sorted(p for p, r in roles.items() if r == "held-out")
    adapt = sorted(p for p, r in roles.items() if r == "adaptation")
    a, b = (held[0], adapt[0]) if held_side == 0 else (adapt[0], held[0])
    _dup(paths, f"{a}_node_1,{a},{b}_node_2,0.62,duplicate,")
    rows = {r["patient_id"]: r for r in split.run(paths, seed=7)}
    assert rows[held[0]]["role"] == "excluded" and rows[adapt[0]]["role"] == "adaptation"
    assert rows[a]["note"] and rows[b]["note"]


def test_a_missing_or_blank_decision_is_a_split_error(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(DUP_HEADER + "patient_001_node_2,patient_001,tumor_010,0.62,,\n")
    with pytest.raises(split.SplitError, match="decision must be"):
        split.read_duplicates(p)
    p.write_text(DUP_HEADER + "patient_001_node_2,patient_001,tumor_010\n")           # a short row: None
    with pytest.raises(split.SplitError, match="decision must be"):
        split.read_duplicates(p)


def test_missing_labels_file_is_a_split_error(tmp_path):
    paths, _ = _project(tmp_path)
    (paths.sealed / "c17_labels.csv").unlink()
    with pytest.raises(split.SplitError, match="missing"):
        split.run(paths, seed=7)


def _relabel(paths, edit):
    path = paths.sealed / "c17_labels.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    manifest.write_dicts(path, edit(rows))


def test_labels_that_do_not_match_the_manifest_are_refused(tmp_path):
    paths, _ = _project(tmp_path)
    _relabel(paths, lambda rows: rows[:-1])
    with pytest.raises(split.SplitError, match="different patients or slides"):
        split.run(paths, seed=7)


def test_an_unknown_slide_stage_is_refused_without_naming_a_patient(tmp_path):
    paths, _ = _project(tmp_path)

    def edit(rows):
        next(r for r in rows if r["level"] == "slide")["stage"] = "weird"
        return rows
    _relabel(paths, edit)
    with pytest.raises(split.SplitError, match="weird") as e:
        split.run(paths, seed=7)
    assert "patient_" not in str(e.value)
