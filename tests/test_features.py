import json

import h5py
import pytest

from camelyon_mil import config, features


def _h5(path, mask_method=config.MASK_METHOD, complete=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = complete
        if mask_method is not None:
            f.attrs["mask_method"] = json.dumps(mask_method)     # store.write_slide stores attrs as JSON
    return path


@pytest.fixture
def paths(tmp_path):
    return config.project_paths(tmp_path)


def test_returns_the_files_of_the_set_by_slide_id_never_superseded_or_nested_ones(paths):
    c16 = paths.features / "c16"
    b, a = _h5(c16 / "tumor_002.h5"), _h5(c16 / "normal_001.h5")
    _h5(paths.features / "superseded" / "c16" / "tumor_003.h5", mask_method="otsu_16um")
    _h5(c16 / "smoke" / "tumor_108.h5", mask_method="otsu_16um")
    (c16 / "failures.csv").write_text("slide_id\n")
    got = features.feature_files(paths, "c16")
    assert got == {"normal_001": a, "tumor_002": b}
    assert list(got) == ["normal_001", "tumor_002"]


def test_a_file_made_with_another_tissue_mask_is_an_error_naming_it(paths):
    _h5(paths.features / "c16" / "normal_001.h5")
    _h5(paths.features / "c16" / "normal_002.h5", mask_method="otsu_16um")
    _h5(paths.features / "c16" / "normal_003.h5", mask_method=None)
    with pytest.raises(features.FeatureSetError) as e:
        features.feature_files(paths, "c16")
    msg = str(e.value)
    assert "normal_002.h5" in msg and "otsu_16um" in msg
    assert "normal_003.h5" in msg and "not recorded" in msg
    assert "normal_001" not in msg


def test_an_incomplete_file_is_an_error(paths):
    _h5(paths.features / "c17" / "patient_000_node_0.h5", complete=False)
    with pytest.raises(features.FeatureSetError, match="patient_000_node_0.h5: incomplete"):
        features.feature_files(paths, "c17")


def test_ids_pick_exactly_those_slides_and_a_missing_one_is_an_error(paths):
    c16 = paths.features / "c16"
    a = _h5(c16 / "normal_001.h5")
    _h5(c16 / "normal_002.h5")
    assert features.feature_files(paths, "c16", ids=["normal_001"]) == {"normal_001": a}
    with pytest.raises(features.FeatureSetError, match="normal_009.h5: missing"):
        features.feature_files(paths, "c16", ids=["normal_001", "normal_009"])


def test_a_bad_file_outside_ids_is_still_an_error(paths):
    _h5(paths.features / "c16" / "normal_001.h5")
    _h5(paths.features / "c16" / "normal_002.h5", mask_method="otsu_16um")
    with pytest.raises(features.FeatureSetError, match="normal_002.h5"):
        features.feature_files(paths, "c16", ids=["normal_001"])


def test_an_absent_folder_gives_no_files(paths):
    assert features.feature_files(paths, "c17") == {}


# --- the technical failures the extraction recorded (SAP §5.6) -----------------------------------------------------

def _failures(paths, rows, dataset="c17"):
    path = features.failures_csv(paths, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("slide_id,stage,error,time\n" + "".join(f"{s},{st},OSError(),t\n" for s, st in rows))
    return path


def test_the_failures_csv_is_the_one_cm_extract_writes(paths):
    assert features.failures_csv(paths, "c17") == paths.logs / "failures-c17.csv"
    assert features.failures_csv(paths, "c16") == paths.logs / "failures-c16.csv"


def test_recorded_failures_keep_the_latest_row_per_slide(paths):
    assert features.recorded_failures(paths, "c17") == {}
    _failures(paths, [("a", "download"), ("b", "extract"), ("a", "extract")])
    assert features.recorded_failures(paths, "c17") == {"a": "extract", "b": "extract"}


def test_recorded_failures_refuse_an_unknown_stage(paths):
    _failures(paths, [("a", "qc")])
    with pytest.raises(features.FeatureSetError, match="stage 'qc'"):
        features.recorded_failures(paths, "c17")


def test_scored_files_count_recorded_failures_by_stage(paths):
    f = _h5(paths.features / "c17" / "p_1.h5")
    _h5(paths.features / "c17" / "p_9.h5")                    # not asked for
    _failures(paths, [("p_2", "download"), ("p_3", "extract"), ("p_1", "extract")])   # p_1: re-extracted since
    files, failed = features.scored_files(paths, "c17", ["p_3", "p_1", "p_2"])
    assert files == {"p_1": f} and failed == {"p_2": "download", "p_3": "extract"}
    assert features.stage_counts(failed) == {"download": 1, "extract": 1}


def test_scored_files_refuse_a_missing_slide_the_extraction_did_not_record(paths):
    _h5(paths.features / "c17" / "p_1.h5")
    _failures(paths, [("p_2", "download")])
    with pytest.raises(features.FeatureSetError) as e:
        features.scored_files(paths, "c17", ["p_1", "p_2", "p_3", "p_4"], "c17-held")
    msg = str(e.value)
    assert msg.startswith("c17-held: 2 of 4 slides have no feature file")
    assert "failures-c17.csv" in msg and "1 recorded failures: download 1, extract 0" in msg
    assert "p_3" not in msg and "p_4" not in msg                # counts only
    with pytest.raises(features.FeatureSetError, match="c16: 1 of 1 slides .* not recorded as failed"):
        features.scored_files(paths, "c16", ["test_001"])      # no failures-c16.csv at all
