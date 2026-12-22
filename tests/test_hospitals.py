import json

import pytest

from camelyon_mil import config, hospitals


def _info(sid, dataset, center, manufacturer, mpp, tables, software="4.0.3"):
    return {"slide_id": sid, "dataset": dataset, "center": center, "mpp0": mpp,
            "metadata": {"vendor": "philips", "manufacturer": manufacturer,
                         "philips.DICOM_SOFTWARE_VERSIONS": software, "tiff.Software": "Philips DP v1.0",
                         "philips.DICOM_DERIVATION_DESCRIPTION": "tiff-useBigTIFF=1",
                         "philips.DICOM_LOSSY_IMAGE_COMPRESSION_RATIO": '"3"'},
            "level_dimensions": [[1, 1]] * 9,
            "pages": [{"tile": [512, 512], "compression": 7, "jpegtables": tables}]}


@pytest.fixture
def paths(tmp_path):
    p = config.project_paths(tmp_path)
    slides = ([_info(f"normal_00{i}", "c16", 0, "3D Histech", 0.243094, "aaa") for i in range(3)]
              + [_info(f"normal_10{i}", "c16", 1, "Hamamatsu", 0.226321, "bbb") for i in range(3)]
              + [_info(f"patient_00{i}_node_0", "c17", 0, "3D Histech", 0.2431, "aaa") for i in range(2)]
              + [_info("patient_020_node_0", "c17", 1, "3D Histech", 0.2431, "ccc"),
                 _info("patient_021_node_0", "c17", 1, "3D Histech", 0.2431, "ccc"),
                 _info("patient_022_node_0", "c17", 1, "Hamamatsu", 0.2263, "bbb")]
              + [_info(f"patient_08{i}_node_0", "c17", 4, "Philips", 0.25, "ddd", software="1.8") for i in range(2)])
    for s in slides:
        d = p.qc / "probe" / s["dataset"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{s['slide_id']}.json").write_text(json.dumps(s))
    return p


def test_the_derivation_loses_the_source_file_name_and_slides_differing_only_in_it_agree():
    def info(name):
        i = _info("a", "c16", 0, "3D Histech", 0.243094, "aaa")
        i["metadata"]["philips.DICOM_DERIVATION_DESCRIPTION"] = (
            f'use-BigTIFF=1,Compression=JPEG-sourceFilename="{name}"')
        return i
    a = hospitals.signature(info("XY99-12345 - 2011-01-01 10.00.00.0001"))
    b = hospitals.signature(info("QQ1_2 (x).ntf"))
    assert a["derivation"] == b["derivation"] == "use-BigTIFF=1,Compression=JPEG"
    assert "XY99" not in str(a) and "sourceFilename" not in str(a)
    unterminated = info('XY99-12345')
    unterminated["metadata"]["philips.DICOM_DERIVATION_DESCRIPTION"] += "no end"
    assert "XY99" not in hospitals.signature(unterminated)["derivation"]
    other = info("n")
    other["metadata"]["philips.DICOM_DERIVATION_DESCRIPTION"] = 'tool=a, "scan_001.tif", v=2'
    assert hospitals.signature(other)["derivation"] == 'tool=a, "scan_001.tif", v=2'   # only the source file name goes


def test_a_quoted_version_string_stays_in_the_derivation_and_a_differing_one_shows():
    def info(version, name):
        i = _info("a", "c16", 0, "3D Histech", 0.243094, "aaa")
        i["metadata"]["philips.DICOM_DERIVATION_DESCRIPTION"] = f'tool="{version}", sourceFilename: "{name}"'
        return i
    a, b = hospitals.signature(info("1.8", "XY99-12345 - 1.tif")), hospitals.signature(info("1.8", "QQ1_2.ntf"))
    c = hospitals.signature(info("1.9", "QQ1_2.ntf"))
    assert a["derivation"] == b["derivation"] == 'tool="1.8"'
    assert c["derivation"] == 'tool="1.9"' != a["derivation"]


def test_the_source_file_name_goes_whatever_quotes_surround_the_separator():
    forms = ['"sourceFilename":"XY99-12345.tif"', 'sourceFilename = ""XY99-12345"',
             "sourceFilename: 'XY99-12345 - a b'", 'sourceFilename="XY99-12345 - a b',
             "sourceFilename=XY99-12345 ok", 'sourceFilename="A1-2" sourceFilename="XY99-12345"']
    for form in forms:
        got = hospitals._derivation(f'tool="1.8", {form}')
        assert "XY99" not in got and "12345" not in got, form
        assert '"1.8"' in got, form
    a = hospitals._derivation('x sourceFilename="XY99-12345" again XY99-12345')
    b = hospitals._derivation('x sourceFilename="QQ11-777" again QQ11-777')
    assert a == b == f"x again {hospitals.CASE_TOKEN}"


def test_signature_reads_the_fields_and_tolerates_a_slide_openslide_could_not_open():
    s = hospitals.signature(_info("a", "c16", 0, "3D Histech", 0.243094, "aaa"))
    assert s["manufacturer"] == "3D Histech" and s["mpp"] == "0.2431" and s["jpegtables"] == "aaa"
    assert s["tile"] == "512x512" and s["compression"] == "7" and s["levels"] == "9"
    assert set(s) == set(hospitals.FIELDS)
    bare = hospitals.signature({"slide_id": "b", "pages": [], "open_error": "no µm/px"})
    assert set(bare) == set(hospitals.FIELDS) and all(v == "" for v in bare.values())


def test_the_centre_table_gives_each_field_its_most_common_value_and_share(paths):
    centres = {(c["dataset"], c["center"]): c for c in hospitals.centre_table(hospitals.slide_rows(paths))}
    c17_1 = centres[("c17", 1)]
    assert c17_1["slides"] == 3 and c17_1["manufacturer"] == "3D Histech"
    assert c17_1["manufacturer_share"] == pytest.approx(2 / 3) and c17_1["jpegtables"] == "ccc"
    assert centres[("c16", 0)]["manufacturer_share"] == 1.0


def test_match_centres_lists_the_fields_that_differ(paths):
    m = {(r["c17_center"], r["c16_center"]): r
         for r in hospitals.match_centres(hospitals.centre_table(hospitals.slide_rows(paths)))}
    assert m[(0, 0)]["fields_equal"] == len(hospitals.FIELDS) and m[(0, 0)]["differ"] == ""   # mpp within 1 %
    assert m[(1, 0)]["differ"] == "jpegtables"
    assert "manufacturer" in m[(4, 0)]["differ"].split() and "software" in m[(4, 1)]["differ"].split()


def test_run_writes_the_three_tables(paths):
    slides, centres, matches = hospitals.run(paths)
    for name in ("hospital_slides.csv", "hospital_centres.csv", "hospital_matches.csv"):
        assert (paths.qc / name).read_text().count("\n") > 1
    assert len(slides) == 13 and len(centres) == 5 and len(matches) == 3 * 2
