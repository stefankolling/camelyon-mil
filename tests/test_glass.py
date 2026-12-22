import csv
import json

import numpy as np
import pytest
import tifffile
from helpers import synthetic_he
from PIL import Image

from camelyon_mil import config, glass, manifest, probe, store, tissue
from camelyon_mil.manifest import SlideRecord


def _slide(background, size=(400, 600)):
    """One tissue piece on glass of the given colour; returns the image and where the tissue is."""
    img = np.empty((*size, 3), np.uint8)
    img[:] = background
    piece = synthetic_he(160, 240, seed=4)
    inside = piece.min(axis=2) < 250
    img[120:280, 180:420][inside] = piece[inside]
    truth = np.zeros(size, bool)
    truth[120:280, 180:420] = inside
    return img, truth


def _c16(paths, sid, img):
    store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.zeros((1, 2)), tile_size0=448.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=img,
                      tissue_mask=tissue.tissue_mask(img),
                      attrs={"slide_id": sid, "mask_method": config.MASK_METHOD})


def _probe(out17, sid, img):
    out17.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
    (out17 / f"{sid}.json").write_text(
        json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True, "thumb": True,
                    "mask_method": config.MASK_METHOD}))


def _table(paths):
    with open(paths.qc / "glass.csv") as f:
        return {r["slide_id"]: r for r in csv.DictReader(f)}


def test_glass_level_is_the_most_common_saturation():
    sat = np.concatenate([np.full(900, 0.02), np.full(100, 0.5)])
    assert glass.glass_level(sat) == pytest.approx(0.02, abs=1 / 255)


def test_clear_glass_is_not_flagged_and_the_guard_changes_nothing():
    img, truth = _slide((250, 250, 250))
    a = glass.assess(img, tissue.tissue_mask(img))
    assert a["glass"] < config.SAT_THRESHOLD and not a["flagged"] and not a["tinted"] and a["guard_mask"] is None
    assert glass.guard_threshold(a["glass"]) == config.SAT_THRESHOLD


def test_tinted_glass_is_flagged_and_the_guard_finds_the_tissue_again():
    img, truth = _slide((230, 215, 190))              # beige glass: saturation (230 - 190) / 230 ≈ 0.17
    mask = tissue.tissue_mask(img)
    a = glass.assess(img, mask)
    assert a["glass"] == pytest.approx(40 / 230, abs=2 / 255)
    assert a["flagged"] and a["tinted"] and a["mask_fraction"] > 0.95   # the fixed threshold takes the glass for tissue
    assert a["guard_threshold"] == pytest.approx(a["glass"] + config.SAT_THRESHOLD)
    guard = a["guard_mask"]
    assert guard.mean() < 0.4 and (guard & truth).sum() / truth.sum() > 0.8


def _padded(img, fraction=0.7):
    """The image with its left `fraction` black, as an absent-tile slide decodes."""
    out = img.copy()
    out[:, : int(img.shape[1] * fraction)] = 0
    return out


def test_black_padding_does_not_hide_tinted_glass():
    img, _ = _slide((230, 215, 190))
    base = glass.assess(img, tissue.tissue_mask(img))
    padded = _padded(img)
    a = glass.assess(padded, tissue.tissue_mask(padded))
    assert a["tinted"] and a["flagged"]
    assert a["glass"] == pytest.approx(base["glass"], abs=1 / 255)
    assert a["black_fraction"] == pytest.approx(0.7, abs=0.02)


def test_guard_mask_fraction_is_measured_over_the_slide_pixels():
    img, _ = _slide((230, 215, 190))
    base = glass.assess(img, tissue.tissue_mask(img))
    padded = np.vstack([img, np.zeros((934, img.shape[1], 3), np.uint8)])      # 70 % black, tissue intact
    a = glass.assess(padded, tissue.tissue_mask(padded))
    assert a["black_fraction"] == pytest.approx(0.7, abs=0.01)
    keep = padded.max(axis=2) >= config.BLACK_RGB_MAX
    assert a["guard_mask_fraction"] == pytest.approx(a["guard_mask"][keep].mean())
    assert a["guard_mask_fraction"] == pytest.approx(base["guard_mask"].mean(), abs=0.01)
    assert a["guard_mask"].mean() < a["guard_mask_fraction"]       # the whole-image mean would be diluted


def test_black_padding_does_not_dilute_the_mask_fraction():
    img, _ = _slide((250, 250, 250))
    padded = _padded(img)
    slide = padded.max(axis=2) >= config.BLACK_RGB_MAX
    mask = slide.copy()
    mask[::2] = False                                  # half of the slide pixels, none of the black
    a = glass.assess(padded, mask)
    assert not a["tinted"] and a["glass"] < config.SAT_THRESHOLD
    assert a["mask_fraction"] == pytest.approx(0.5, abs=0.01) and mask.mean() == pytest.approx(0.15, abs=0.01)
    assert a["black_fraction"] == pytest.approx(0.7, abs=0.02)


def test_an_all_black_image_does_not_crash():
    img = np.zeros((100, 100, 3), np.uint8)
    a = glass.assess(img, np.zeros((100, 100), bool))
    assert a["black_fraction"] == 1.0 and not a["tinted"]


def test_a_large_mask_is_flagged_even_on_clear_glass():
    img = synthetic_he(400, 400, seed=7)
    mask = np.ones(img.shape[:2], bool)                   # as on a slide that is mostly tissue
    a = glass.assess(img, mask)
    assert a["mask_fraction"] > config.MASK_FRACTION_WARN and a["flagged"]
    assert not a["tinted"]                                # flagged by the fraction alone, not by tinted glass
    assert a["guard_mask"] is None and a["guard_threshold"] == config.SAT_THRESHOLD


def test_run_writes_the_table_and_the_sheet(tmp_path):
    paths = config.project_paths(tmp_path)
    tinted, truth = _slide((230, 215, 190))
    _c16(paths, "test_116", tinted)
    official = paths.qc / "official_masks" / "test_116_tissue.tif"
    official.parent.mkdir(parents=True)
    tifffile.imwrite(official, truth.astype(np.uint8) * 255)
    clear, _ = _slide((250, 250, 250))
    out17 = paths.qc / "probe" / "c17"
    _probe(out17, "patient_000_node_0", clear)
    _probe(out17, "patient_001_node_0", tinted)
    manifest.write_records(paths.manifest, [
        SlideRecord("test_116", "c16", "test", 1, "test_116", "k", 1, "", ""),
        SlideRecord("patient_000_node_0", "c17", "labelled", 3, "patient_000", "k", 1, "", ""),
        SlideRecord("patient_001_node_0", "c17", "labelled", 3, "patient_001", "k", 1, "", ""),
        SlideRecord("patient_002_node_0", "c17", "labelled", 3, "patient_002", "k", 1, "", "")])

    res = glass.run(paths, jobs=1)
    table = _table(paths)
    assert len(res["rows"]) == 3 and set(table) == {"test_116", "patient_000_node_0", "patient_001_node_0"}
    assert res["c17_missing"] == ["patient_002_node_0"]
    t = table["test_116"]
    assert t["flagged"] == "True" and t["tinted"] == "True"
    assert list(t)[3:6] == ["glass", "mask_fraction", "black_fraction"] and float(t["black_fraction"]) == 0.0
    assert float(t["recall"]) > 0.95 and float(t["guard_recall"]) > 0.8
    assert float(t["precision"]) < float(t["guard_precision"])
    c = table["patient_000_node_0"]
    assert c["flagged"] == "False" and c["tinted"] == "False"
    assert c["guard_mask_fraction"] == "" and c["guard_dice"] == ""
    d = table["patient_001_node_0"]                      # a flagged CAMELYON17 slide: the c17 panels
    assert d["flagged"] == "True" and d["tinted"] == "True" and d["guard_mask_fraction"] != ""
    assert d["dice"] == "" and d["guard_dice"] == ""     # no official mask for CAMELYON17
    assert Image.open(paths.qc / "glass_flagged.png").size == (3 * glass.CELL, 2 * (glass.CELL + glass.LABEL_H))


def test_a_c16_slide_without_an_official_mask_has_blank_agreement(tmp_path):
    paths = config.project_paths(tmp_path)
    tinted, _ = _slide((230, 215, 190))
    _c16(paths, "test_117", tinted)
    manifest.write_records(paths.manifest, [SlideRecord("test_117", "c16", "test", 1, "test_117", "k", 1, "", "")])
    res = glass.run(paths, jobs=1)
    t = _table(paths)["test_117"]
    assert t["flagged"] == "True" and t["tinted"] == "True" and t["guard_mask_fraction"] != ""
    for col in ("dice", "precision", "recall", "guard_dice", "guard_precision", "guard_recall"):
        assert t[col] == "", col
    assert res["c17_missing"] == []


def test_a_feature_file_missing_from_the_manifest_is_named(tmp_path):
    paths = config.project_paths(tmp_path)
    tinted, _ = _slide((230, 215, 190))
    _c16(paths, "test_999", tinted)
    manifest.write_records(paths.manifest, [SlideRecord("test_116", "c16", "test", 1, "test_116", "k", 1, "", "")])
    with pytest.raises(ValueError, match="test_999"):
        glass.run(paths, jobs=1)


def test_glass_refuses_a_probe_image_made_with_another_tissue_mask(tmp_path):
    paths = config.project_paths(tmp_path)
    clear, _ = _slide((250, 250, 250))
    out17 = paths.qc / "probe" / "c17"
    _probe(out17, "patient_000_node_0", clear)
    info = json.loads((out17 / "patient_000_node_0.json").read_text())
    (out17 / "patient_000_node_0.json").write_text(json.dumps({**info, "mask_method": "clam-v0"}))
    manifest.write_records(paths.manifest, [
        SlideRecord("patient_000_node_0", "c17", "labelled", 3, "patient_000", "k", 1, "", "")])
    with pytest.raises(probe.ProbeMaskError, match="clam-v0"):
        glass.run(paths, jobs=1)
