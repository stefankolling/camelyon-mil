import io

import numpy as np
import pytest
from helpers import synthetic_he
from PIL import Image

from camelyon_mil import overlap, tissue


def _layout(seed: int, h: int = 480, w: int = 720) -> np.ndarray:
    """Tissue pieces at fixed, seed-dependent places on white glass."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    for k in range(4):
        ph, pw = rng.integers(80, 180), rng.integers(80, 220)
        y, x = rng.integers(0, h - ph), rng.integers(0, w - pw)
        piece = synthetic_he(int(ph), int(pw), seed=seed * 10 + k)
        img[y:y + ph, x:x + pw] = np.minimum(img[y:y + ph, x:x + pw], piece)
    return img


def _hashes(img):
    return overlap.slide_hashes(img, tissue.tissue_mask(img))


def _distance(a, b) -> int:
    return int(overlap.distances(_hashes(a)[None], _hashes(b)[None])[0, 0])


def test_distances_take_the_smallest_over_the_second_slides_orientations():
    a = np.zeros((1, 8, 64), bool)
    b = np.ones((1, 8, 64), bool)
    b[0, 5, :3] = False                                         # orientation 5 differs from a in 61 bits
    assert overlap.distances(a, b).tolist() == [[61]]
    assert overlap.distances(b, a).tolist() == [[64]]           # b's upright hash against all of a's


@pytest.mark.parametrize("change", ["rot90", "rot270", "flip", "rescale", "jpeg"])
def test_the_same_slide_rotated_mirrored_rescaled_or_recompressed_stays_close(change):
    img = _layout(1)
    if change == "rot90":
        other = np.rot90(img).copy()
    elif change == "rot270":
        other = np.rot90(img, 3).copy()
    elif change == "flip":
        other = np.fliplr(img).copy()
    elif change == "rescale":
        other = np.asarray(Image.fromarray(img).resize((576, 384), Image.BILINEAR))
    else:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=60)
        other = np.asarray(Image.open(buf).convert("RGB"))
    assert _distance(other, img) <= 4


def test_different_slides_are_far_apart():
    assert min(_distance(_layout(1), _layout(s)) for s in (2, 3, 4)) > overlap.MAX_DISTANCE


def test_prepared_crops_to_the_tissue_and_whitens_the_glass():
    img = _layout(1)
    mask = tissue.tissue_mask(img)
    grey = overlap.prepared(img, mask)
    ys, xs = np.nonzero(mask)
    assert grey.shape == (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    assert grey[~mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]].min() == 255
    assert overlap.prepared(img, np.zeros_like(mask)).shape == img.shape[:2]     # no tissue: the whole image


def test_run_finds_the_rotated_copy_and_only_it(tmp_path):
    import csv
    import json

    from camelyon_mil import config, manifest, probe, store
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    a = _layout(1)
    for sid, img in (("tumor_001", a), ("normal_001", _layout(2))):
        store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.zeros((1, 2)), tile_size0=448.0,
                          mpp0=0.25, features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=img,
                          tissue_mask=tissue.tissue_mask(img),
                          attrs={"slide_id": sid, "mask_method": config.MASK_METHOD})
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    c17 = {"patient_000_node_0": np.rot90(a).copy(), "patient_000_node_1": _layout(5),
           "patient_001_node_0": _layout(6)}
    for sid, img in c17.items():
        np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
        (out17 / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True,
                                                       "thumb": True}))
    recs = [SlideRecord(s, "c16", "train", 0, s, f"k/{s}", 1, "", "") for s in ("tumor_001", "normal_001")]
    recs += [SlideRecord(s, "c17", "labelled", 0, s[:11], f"k/{s}", 1, "", "") for s in c17]
    manifest.write_records(paths.manifest, recs)

    assert overlap.run(paths) == {"c16": 2, "c17": 3, "c17_missing": [], "candidates": 1}
    with open(paths.qc / "overlap_candidates.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["kind"], r["a"], r["b"]) for r in rows] == [("c16-c17", "tumor_001", "patient_000_node_0")]
    assert int(rows[0]["distance"]) <= 4
    with open(paths.qc / "overlap_nearest.csv") as f:
        assert len(list(csv.DictReader(f))) == 3
    assert (paths.qc / "overlap_pairs.png").exists()


def _corpus(tmp_path, c16: dict, c17: dict, missing: tuple[str, ...] = ()):
    """Writes the feature files, the probe images and the manifest for the given slides; `missing` are c17 manifest
    records with no probe image."""
    import json

    from camelyon_mil import config, manifest, probe, store
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    for sid, img in c16.items():
        store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.zeros((1, 2)), tile_size0=448.0,
                          mpp0=0.25, features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=img,
                          tissue_mask=tissue.tissue_mask(img),
                          attrs={"slide_id": sid, "mask_method": config.MASK_METHOD})
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    for sid, img in c17.items():
        np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
        (out17 / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True,
                                                       "thumb": True}))
    recs = [SlideRecord(s, "c16", "train", 0, s, f"k/{s}", 1, "", "") for s in c16]
    recs += [SlideRecord(s, "c17", "labelled", 0, s[:11], f"k/{s}", 1, "", "") for s in (*c17, *missing)]
    manifest.write_records(paths.manifest, recs)
    return paths


def _candidates(paths) -> list[tuple[str, str, str]]:
    import csv

    with open(paths.qc / "overlap_candidates.csv") as f:
        return [(r["kind"], r["a"], r["b"]) for r in csv.DictReader(f)]


def test_run_finds_a_c17_pair_across_two_patients(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"normal_001": _layout(2)},
                    {"patient_000_node_0": a, "patient_001_node_0": np.rot90(a).copy()})
    assert overlap.run(paths)["candidates"] == 1
    assert _candidates(paths) == [("c17-c17", "patient_000_node_0", "patient_001_node_0")]


def test_run_ignores_a_c17_pair_within_one_patient(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"normal_001": _layout(2)},
                    {"patient_000_node_0": a, "patient_000_node_1": np.rot90(a).copy()})
    assert overlap.run(paths)["candidates"] == 0
    assert _candidates(paths) == []


def test_run_finds_a_c16_pair(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a, "tumor_002": np.rot90(a).copy()},
                    {"patient_000_node_0": _layout(5)})
    assert overlap.run(paths)["candidates"] == 1
    assert _candidates(paths) == [("c16-c16", "tumor_001", "tumor_002")]


def test_run_lists_a_c17_slide_without_probe_image_as_missing_only(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a},
                    {"patient_000_node_0": np.rot90(a).copy()}, missing=("patient_001_node_0",))
    s = overlap.run(paths)
    assert s == {"c16": 1, "c17": 1, "c17_missing": ["patient_001_node_0"], "candidates": 1}
    assert _candidates(paths) == [("c16-c17", "tumor_001", "patient_000_node_0")]
