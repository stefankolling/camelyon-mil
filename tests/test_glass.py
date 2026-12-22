import numpy as np
import pytest
from helpers import synthetic_he

from camelyon_mil import config, glass, tissue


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


def test_glass_level_is_the_most_common_saturation():
    sat = np.concatenate([np.full(900, 0.02), np.full(100, 0.5)])
    assert glass.glass_level(sat) == pytest.approx(0.02, abs=1 / 255)


def test_clear_glass_is_not_flagged_and_the_guard_changes_nothing():
    img, truth = _slide((250, 250, 250))
    a = glass.assess(img, tissue.tissue_mask(img))
    assert a["glass"] < config.SAT_THRESHOLD and not a["flagged"] and a["guard_mask"] is None
    assert glass.guard_threshold(a["glass"]) == config.SAT_THRESHOLD


def test_tinted_glass_is_flagged_and_the_guard_finds_the_tissue_again():
    img, truth = _slide((230, 215, 190))              # beige glass: saturation (230 - 190) / 230 ≈ 0.17
    mask = tissue.tissue_mask(img)
    a = glass.assess(img, mask)
    assert a["glass"] == pytest.approx(40 / 230, abs=2 / 255)
    assert a["flagged"] and a["mask_fraction"] > 0.95       # the fixed threshold takes the glass for tissue
    assert a["guard_threshold"] == pytest.approx(a["glass"] + config.SAT_THRESHOLD)
    guard = a["guard_mask"]
    assert guard.mean() < 0.4 and (guard & truth).sum() / truth.sum() > 0.8


def test_a_large_mask_is_flagged_even_on_clear_glass():
    img = synthetic_he(400, 400, seed=7)
    mask = np.ones(img.shape[:2], bool)                   # as on a slide that is mostly tissue
    a = glass.assess(img, mask)
    assert a["mask_fraction"] > config.MASK_FRACTION_WARN and a["flagged"]


def test_run_writes_the_table_and_the_sheet(tmp_path):
    import csv
    import json

    import tifffile

    from camelyon_mil import manifest, probe, store
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    tinted, truth = _slide((230, 215, 190))
    store.write_slide(paths.features / "c16" / "test_116.h5", coords0=np.zeros((1, 2)), tile_size0=448.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=tinted,
                      tissue_mask=tissue.tissue_mask(tinted),
                      attrs={"slide_id": "test_116", "mask_method": config.MASK_METHOD})
    official = paths.qc / "official_masks" / "test_116_tissue.tif"
    official.parent.mkdir(parents=True)
    tifffile.imwrite(official, truth.astype(np.uint8) * 255)
    clear, _ = _slide((250, 250, 250))
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    np.savez_compressed(out17 / "patient_000_node_0.npz", thumb=clear, mask=tissue.tissue_mask(clear))
    (out17 / "patient_000_node_0.json").write_text(
        json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True, "thumb": True}))
    manifest.write_records(paths.manifest, [
        SlideRecord("test_116", "c16", "test", 1, "test_116", "k", 1, "", ""),
        SlideRecord("patient_000_node_0", "c17", "labelled", 3, "patient_000", "k", 1, "", "")])

    rows = glass.run(paths, jobs=1)
    with open(paths.qc / "glass.csv") as f:
        table = {r["slide_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 2 and set(table) == {"test_116", "patient_000_node_0"}
    t = table["test_116"]
    assert t["flagged"] == "True" and float(t["recall"]) > 0.95 and float(t["guard_recall"]) > 0.8
    assert float(t["precision"]) < float(t["guard_precision"])
    c = table["patient_000_node_0"]
    assert c["flagged"] == "False" and c["guard_mask_fraction"] == "" and c["guard_dice"] == ""
    assert (paths.qc / "glass_flagged.png").exists()
