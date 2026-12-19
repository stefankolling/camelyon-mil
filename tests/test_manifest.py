import csv

from camelyon_mil import manifest
from camelyon_mil.config import project_paths


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fixture_files(tmp_path):
    listing = _write(tmp_path / "bucket.csv", "key,size\n"
                     "CAMELYON16/images/normal_001.tif,10\nCAMELYON16/images/tumor_001.tif,20\n"
                     "CAMELYON16/images/test_001.tif,30\n"
                     + "".join(f"CAMELYON17/images/patient_000_node_{i}.tif,{40 + i}\n" for i in range(5)))
    reference = _write(tmp_path / "ref.csv", "image,type,class,center\n"
                       "normal_001.tif,normal,negative,0\ntumor_001.tif,tumor,micro,1\n"
                       "test_001.tif,tumor,macro,1\n")
    stages = _write(tmp_path / "stages.csv", "patient,stage,center\npatient_000.zip,pN1mi,3\n"
                    + "".join(f"patient_000_node_{i}.tif,{'micro' if i == 2 else 'negative'},3\n"
                              for i in range(5)))
    c16 = _write(tmp_path / "c16.md5", "aa *images/normal_001.tif\nbb *images/tumor_001.tif\n"
                 "cc *images/test_001.tif\ndd *README.md\n")
    c17 = _write(tmp_path / "c17.md5", "".join(f"e{i} *images/patient_000_node_{i}.tif\n" for i in range(5)))
    return listing, reference, stages, c16, c17


def test_parse_checksums_strips_binary_marker():
    assert manifest.parse_checksums("aa *images/x.tif\n\nbb  README.md\n") == {
        "images/x.tif": "aa", "README.md": "bb"}


def test_build_seals_test_labels_and_separates_c17_labels(tmp_path):
    records, sealed, c17 = manifest.build(*_fixture_files(tmp_path))
    by_id = {r.slide_id: r for r in records}
    assert by_id["normal_001"].label == "negative" and by_id["normal_001"].subset == "train"
    assert by_id["tumor_001"].md5 == "bb" and by_id["tumor_001"].size == 20 and by_id["tumor_001"].center == 1
    assert by_id["test_001"].subset == "test" and by_id["test_001"].label == ""
    assert sealed == [{"slide_id": "test_001", "class": "macro", "center": "1"}]
    node = by_id["patient_000_node_2"]
    assert (node.dataset, node.subset, node.patient_id, node.label, node.md5) == (
        "c17", "labelled", "patient_000", "", "e2")
    assert {"slide_id": "patient_000", "level": "patient", "stage": "pN1mi", "center": "3"} in c17
    assert {"slide_id": "patient_000_node_2", "level": "slide", "stage": "micro", "center": "3"} in c17


def test_records_round_trip(tmp_path):
    records, _, _ = manifest.build(*_fixture_files(tmp_path))
    manifest.write_records(tmp_path / "m.csv", records)
    assert manifest.read_records(tmp_path / "m.csv") == records


def _complete_records():
    recs, labels = [], []
    def c16(sid, subset, label, center=0):
        recs.append(manifest.SlideRecord(sid, "c16", subset, center, sid, f"k/{sid}", 1, "m", label))
    for i in range(159):
        c16(f"normal_{i:03d}", "train", "negative")
    for i in range(53):
        c16(f"tumor_{i:03d}", "train", "micro")
    for i in range(53, 111):
        c16(f"tumor_{i + 1:03d}", "train", "macro")
    for i in range(1, 130):
        c16(f"test_{i + 1 if i >= 49 else i:03d}", "test", "")
    stages = ["negative"] * 318 + ["itc"] * 36 + ["micro"] * 59 + ["macro"] * 87
    for p in range(100):
        for n in range(5):
            sid = f"patient_{p:03d}_node_{n}"
            recs.append(manifest.SlideRecord(sid, "c17", "labelled", p // 20, f"patient_{p:03d}", "k", 1, "m", ""))
            labels.append({"slide_id": sid, "level": "slide", "stage": stages[p * 5 + n], "center": str(p // 20)})
    return recs, labels


def test_check_counts_accepts_the_documented_numbers():
    recs, labels = _complete_records()
    assert manifest.check_counts(recs, labels) == []


def test_check_counts_reports_a_missing_slide():
    recs, labels = _complete_records()
    problems = manifest.check_counts([r for r in recs if r.slide_id != "normal_000"], labels)
    assert any("negative" in p for p in problems)


def test_build_and_write_creates_the_three_files(tmp_path):
    paths = project_paths(tmp_path)
    listing, reference, stages, c16, c17 = _fixture_files(tmp_path / "src")
    raw = paths.meta / "raw"
    raw.mkdir(parents=True)
    (paths.meta / "bucket.csv").write_text(listing.read_text())
    (raw / "CAMELYON16_evaluation_reference.csv").write_text(reference.read_text())
    (raw / "CAMELYON17_stages.csv").write_text(stages.read_text())
    (raw / "CAMELYON16_checksums.md5").write_text(c16.read_text())
    (raw / "CAMELYON17_checksums.md5").write_text(c17.read_text())
    problems = manifest.build_and_write(paths)
    assert problems  # the tiny fixture is far from the documented counts
    assert paths.manifest.exists()
    with open(paths.sealed / "c16_test_labels.csv") as f:
        assert next(csv.DictReader(f))["slide_id"] == "test_001"
    assert (paths.meta / "c17_labels.csv").exists()
    assert "macro" not in paths.manifest.read_text()  # no test label leaks into the manifest
