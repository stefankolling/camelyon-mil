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


MPP = 64.0                                                       # the test layouts: 120 × 180 px signals


def _signal(img, mpp=MPP):
    return overlap.signal(img, mpp)


def _jpeg(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(buf).convert("RGB"))


def test_signal_is_zero_for_black_glass_and_grey_frames():
    black = np.zeros((200, 300, 3), np.uint8)
    glass = np.full((200, 300, 3), 255, np.uint8)
    framed = glass.copy()
    framed[:20] = 90                                              # a grey frame and black ink: no stain
    framed[:, -20:] = 0
    for img in (black, glass, framed):
        s = _signal(img, 16.0)
        assert s.ndim == 2 and s.dtype == np.float32 and not s.any()


def test_signal_is_zero_on_beige_glass_and_positive_on_tissue():
    beige = np.empty((200, 300, 3), np.uint8)
    beige[:] = (235, 225, 205)
    assert not _signal(beige, 16.0).any()
    he = synthetic_he(200, 300, seed=1)
    assert _signal(he, 16.0).max() > 0
    tinted = np.clip(he.astype(int) - (20, 30, 50), 0, 255).astype(np.uint8)     # tinted glass, same tissue
    assert _signal(tinted, 16.0).max() > 0


def test_signal_shape_follows_the_physical_scale():
    img = _layout(1)
    a, b = _signal(img, 16.0), _signal(img, 15.56)
    assert abs(a.shape[0] - b.shape[0]) <= 1 and abs(a.shape[1] - b.shape[1]) <= 1


def test_signal_is_cropped_to_the_stain_and_an_empty_one_is_4_by_4():
    img = np.full((400, 600, 3), 255, np.uint8)
    img[100:200, 300:500] = synthetic_he(100, 200, seed=3)
    s = _signal(img, 16.0)
    assert s.shape[0] < 400 * 16 / overlap.UM_PER_PX and s.shape[1] < 600 * 16 / overlap.UM_PER_PX   # not the slide
    assert s[0].any() and s[-1].any() and s[:, 0].any() and s[:, -1].any()           # tight on the stain
    assert _signal(np.zeros((400, 600, 3), np.uint8), 16.0).shape == (4, 4)


@pytest.mark.parametrize("change", ["rot90", "rot270", "flip", "transpose"])
def test_a_slide_against_its_rotated_or_flipped_copy_scores_high(change):
    a = _signal(_layout(1))
    img = _layout(1)
    other = {"rot90": np.rot90(img), "rot270": np.rot90(img, 3), "flip": np.fliplr(img),
             "transpose": img.transpose(1, 0, 2)}[change].copy()
    assert overlap.score(a, _signal(other)) >= 0.99


def test_a_translated_copy_scores_high():
    img = _layout(1)
    moved = np.full((600, 900, 3), 255, np.uint8)
    moved[60:60 + 480, 128:128 + 720] = img
    assert overlap.score(_signal(img), _signal(moved)) >= 0.99


def test_a_recoloured_and_recompressed_copy_scores_high():
    img = _layout(1)
    f = img.astype(np.float32)
    f[..., 1] = 255 * (f[..., 1] / 255) ** 1.1                   # absorbance x 1.1 on one channel: I' = 255 (I/255)^1.1
    other = _jpeg(np.round(f).astype(np.uint8), 75)
    assert overlap.score(_signal(img), _signal(other)) >= 0.9


def test_different_layouts_score_below_the_threshold():
    a = _signal(_layout(1))
    for s in (2, 3, 4):
        assert overlap.score(a, _signal(_layout(s))) < overlap.REFINE_MIN


def test_score_is_symmetric_and_zero_against_nothing():
    a, b = _signal(_layout(1)), _signal(np.rot90(_layout(2)).copy())
    assert overlap.score(a, b) == pytest.approx(overlap.score(b, a), abs=1e-6)
    assert overlap.score(np.zeros((4, 4), np.float32), a) == 0.0
    assert overlap.score(a, np.zeros((4, 4), np.float32)) == 0.0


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
                          attrs={"slide_id": sid, "mask_method": config.MASK_METHOD, "mask_mpp": MPP})
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    c17 = {"patient_000_node_0": np.rot90(a).copy(), "patient_000_node_1": _layout(5),
           "patient_001_node_0": _layout(6)}
    for sid, img in c17.items():
        np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
        (out17 / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True,
                                                       "thumb": True, "mask_mpp": MPP,
                                                       "mask_method": config.MASK_METHOD}))
    recs = [SlideRecord(s, "c16", "train", 0, s, f"k/{s}", 1, "", "") for s in ("tumor_001", "normal_001")]
    recs += [SlideRecord(s, "c17", "labelled", 0, s[:11], f"k/{s}", 1, "", "") for s in c17]
    manifest.write_records(paths.manifest, recs)

    s = overlap.run(paths, jobs=1)
    assert {k: s[k] for k in ("c16", "c17", "c17_missing", "candidates")} == {
        "c16": 2, "c17": 3, "c17_missing": [], "candidates": 1}
    assert s["refined"] >= 1 and s["top_score_other"] < overlap.MIN_SCORE
    with open(paths.qc / "overlap_candidates.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["kind"], r["a"], r["b"]) for r in rows] == [("c16-c17", "tumor_001", "patient_000_node_0")]
    assert list(rows[0]) == ["kind", "a", "b", "coarse", "score"]
    assert float(rows[0]["coarse"]) >= 0.99 and float(rows[0]["score"]) >= 0.7
    with open(paths.qc / "overlap_nearest.csv") as f:
        near = list(csv.DictReader(f))
    assert len(near) == 3
    assert list(near[0]) == ["c17_slide", "patient_id", "nearest_c16", "coarse_c16", "score_c16", "nearest_c17",
                             "coarse_c17", "score_c17"]
    assert all(r["score_c16"] and r["score_c17"] for r in near)  # each slide's top 3 are re-scored, candidate or not
    n0 = next(r for r in near if r["c17_slide"] == "patient_000_node_0")
    assert n0["nearest_c16"] == "tumor_001" and float(n0["score_c16"]) >= 0.7
    assert n0["nearest_c17"] == "patient_001_node_0"             # not its own patient's node_1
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
                          attrs={"slide_id": sid, "mask_method": config.MASK_METHOD, "mask_mpp": MPP})
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    for sid, img in c17.items():
        np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
        (out17 / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True,
                                                       "thumb": True, "mask_mpp": MPP,
                                                       "mask_method": config.MASK_METHOD}))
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
    assert overlap.run(paths, jobs=2)["candidates"] == 1           # through the process pool
    assert _candidates(paths) == [("c17-c17", "patient_000_node_0", "patient_001_node_0")]


def test_run_ignores_a_c17_pair_within_one_patient(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"normal_001": _layout(2)},
                    {"patient_000_node_0": a, "patient_000_node_1": np.rot90(a).copy()})
    assert overlap.run(paths, jobs=1)["candidates"] == 0
    assert _candidates(paths) == []


def test_run_finds_a_c16_pair(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a, "tumor_002": np.rot90(a).copy()},
                    {"patient_000_node_0": _layout(5)})
    assert overlap.run(paths, jobs=1)["candidates"] == 1
    assert _candidates(paths) == [("c16-c16", "tumor_001", "tumor_002")]


def test_run_lists_a_c17_slide_without_probe_image_as_missing_only(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a},
                    {"patient_000_node_0": np.rot90(a).copy()}, missing=("patient_001_node_0",))
    s = overlap.run(paths, jobs=1)
    assert (s["c16"], s["c17"], s["c17_missing"], s["candidates"]) == (1, 1, ["patient_001_node_0"], 1)
    assert _candidates(paths) == [("c16-c17", "tumor_001", "patient_000_node_0")]


def test_serial_and_pool_runs_agree_and_leave_no_signals_behind(tmp_path):
    a = _layout(1)
    paths = _corpus(tmp_path, {"normal_001": _layout(2)},
                    {"patient_000_node_0": a, "patient_001_node_0": np.rot90(a).copy()})
    s1 = overlap.run(paths, jobs=1)
    first = (paths.qc / "overlap_nearest.csv").read_text()
    s2 = overlap.run(paths, jobs=2)
    assert s1 == s2 and (paths.qc / "overlap_nearest.csv").read_text() == first
    assert not overlap._SIGNALS                                  # the serial path leaves nothing behind


# ---- the translation search, on arrays whose best shift is not zero ------------------------------------------------

def _brute(a, b):
    """The best cosine over the 8 orientations of b and every overlapping shift, and 0 (no overlap)."""
    best = 0.0
    for o in overlap.orientations(b):
        for dy in range(-(o.shape[0] - 1), a.shape[0]):
            for dx in range(-(o.shape[1] - 1), a.shape[1]):
                y0, y1 = max(0, dy), min(a.shape[0], dy + o.shape[0])
                x0, x1 = max(0, dx), min(a.shape[1], dx + o.shape[1])
                best = max(best, float((a[y0:y1, x0:x1] * o[y0 - dy:y1 - dy, x0 - dx:x1 - dx]).sum()))
    return best / (np.linalg.norm(a) * np.linalg.norm(b))


def _pattern(seed=0, size=7):
    return np.random.default_rng(seed).random((size, size)).astype(np.float32) + 0.1


def _placed(pattern, shape, y, x):
    out = np.zeros(shape, np.float32)
    out[y:y + pattern.shape[0], x:x + pattern.shape[1]] = pattern
    return out


@pytest.mark.parametrize("ya,xa,yb,xb", [(2, 3, 7, 1), (9, 1, 2, 3), (12, 15, 0, 0), (0, 0, 5, 7)])
def test_the_same_pattern_at_different_offsets_and_array_sizes_scores_one_in_both_directions(ya, xa, yb, xb):
    p = _pattern()
    a, b = _placed(p, (20, 25), ya, xa), _placed(p, (14, 30), yb, xb)
    assert overlap.score(a, b) == pytest.approx(1.0, abs=1e-5)
    assert overlap.score(b, a) == pytest.approx(1.0, abs=1e-5)


def test_a_signed_pattern_at_different_offsets_scores_one():
    p = np.random.default_rng(3).standard_normal((6, 9)).astype(np.float32)
    a, b = _placed(p, (22, 22), 10, 11), _placed(p, (12, 15), 0, 4)
    assert overlap.score(a, b) == pytest.approx(1.0, abs=1e-5)
    assert overlap.score(b, a) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("signed", [False, True])
def test_score_agrees_with_a_brute_force_over_every_shift_and_orientation(signed):
    rng = np.random.default_rng(11)
    for _ in range(12):
        sa = (int(rng.integers(3, 13)), int(rng.integers(3, 13)))
        sb = (int(rng.integers(3, 13)), int(rng.integers(3, 13)))
        a, b = rng.standard_normal(sa).astype(np.float32), rng.standard_normal(sb).astype(np.float32)
        if not signed:
            a, b = np.abs(a), np.abs(b)
        assert overlap.score(a, b) == pytest.approx(_brute(a, b), abs=1e-5)


def test_a_pair_that_anti_correlates_everywhere_scores_zero_not_negative():
    a = np.ones((6, 6), np.float32)
    assert overlap.score(a, -a) == 0.0 or overlap.score(a, -a) == pytest.approx(0.0, abs=1e-6)
    assert _brute(a, -a) == 0.0                                  # the shifts with no overlap give 0: the floor


# ---- the fine stage ------------------------------------------------------------------------------------------------

def _disc_with_texture(seed: int) -> np.ndarray:
    """The same outline for every seed (synthetic_he's ellipse), the tissue texture of the seed inside."""
    return synthetic_he(500, 500, seed=seed)


def test_two_different_textures_in_one_outline_pass_the_coarse_gate_and_fail_the_fine_score():
    a, b = _disc_with_texture(1), _disc_with_texture(2)
    assert overlap.score(overlap.signal(a, MPP), overlap.signal(b, MPP)) >= 0.85       # the blob trap
    assert overlap.score(overlap.fine_signal(a, MPP), overlap.fine_signal(b, MPP)) < overlap.MIN_SCORE


def test_a_slide_against_its_rotated_recompressed_copy_scores_high_at_the_fine_scale():
    img = _layout(1)
    other = _jpeg(np.rot90(img).copy(), 75)
    assert overlap.score(overlap.fine_signal(img, MPP), overlap.fine_signal(other, MPP)) >= 0.7


def test_the_fine_signal_is_signed_float32_and_padded_around_the_stain():
    img = _layout(1)
    f, c = overlap.fine_signal(img, MPP), overlap.signal(img, MPP, overlap.FINE_UM_PER_PX)
    pad = 3 * int(overlap.BANDPASS_SIGMA_PX) + 2
    assert f.dtype == np.float32 and f.min() < 0 < f.max()
    assert f.shape == (c.shape[0] + 2 * pad, c.shape[1] + 2 * pad)


def test_run_refuses_a_probe_image_made_with_another_tissue_mask(tmp_path):
    import json

    from camelyon_mil import probe

    paths = _corpus(tmp_path, {"normal_001": _layout(2)}, {"patient_000_node_0": _layout(1)})
    j = paths.qc / "probe" / "c17" / "patient_000_node_0.json"
    j.write_text(json.dumps({**json.loads(j.read_text()), "mask_method": "clam-v0"}))
    with pytest.raises(probe.ProbeMaskError, match="clam-v0"):
        overlap.run(paths, jobs=1)


def _no_coarse_gate(monkeypatch):
    """Nothing passes the coarse gate (cosines never exceed 1), so only the top-N rule picks pairs to refine."""
    monkeypatch.setattr(overlap, "REFINE_MIN", 1.1)


def test_the_top_n_rule_refines_exactly_refine_top_pairs_per_c17_slide(tmp_path, monkeypatch):
    _no_coarse_gate(monkeypatch)
    paths = _corpus(tmp_path, {f"normal_00{k}": _layout(10 + k) for k in range(4)}, {"patient_000_node_0": _layout(1)})
    assert overlap.REFINE_TOP == 3
    assert overlap.run(paths, jobs=1)["refined"] == 3             # 3 of its 4 CAMELYON16 pairs; no other patient


def test_a_c16_test_slide_gets_its_best_training_pairs_refined_and_a_train_slide_none(tmp_path, monkeypatch):
    _no_coarse_gate(monkeypatch)
    train = {f"normal_00{k}": _layout(10 + k) for k in range(4)}
    assert overlap.run(_corpus(tmp_path / "a", train, {}), jobs=1)["refined"] == 0     # train against train: gate only
    paths = _corpus(tmp_path / "b", {**train, "test_001": _layout(30)}, {})
    assert overlap.run(paths, jobs=1)["refined"] == 3             # test_001 against its 3 best of 4 training slides


def test_a_test_slide_copy_of_a_training_slide_is_found_through_the_top_n_rule_alone(tmp_path, monkeypatch):
    _no_coarse_gate(monkeypatch)
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a, "normal_001": _layout(2), "normal_002": _layout(3),
                               "normal_003": _layout(4), "test_001": np.rot90(a).copy()}, {})
    overlap.run(paths, jobs=1)
    assert ("c16-c16", "test_001", "c16-train") in _candidates(paths)


def test_the_nearest_table_sorts_on_the_scores_not_on_their_text(tmp_path):
    import csv

    a = _layout(1)
    paths = _corpus(tmp_path, {"normal_001": a, "normal_002": _layout(2)},
                    {"patient_000_node_0": _layout(5), "patient_001_node_0": np.rot90(a).copy(),
                     "patient_002_node_0": _layout(6)})
    overlap.run(paths, jobs=1)
    with open(paths.qc / "overlap_nearest.csv") as f:
        rows = list(csv.DictReader(f))
    scores = [float(r["score_c16"]) for r in rows]
    assert scores == sorted(scores, reverse=True) and rows[0]["c17_slide"] == "patient_001_node_0"


def test_the_nearest_table_orders_scores_equal_to_three_decimals_by_their_value(tmp_path, monkeypatch):
    import csv

    _no_coarse_gate(monkeypatch)
    paths = _corpus(tmp_path, {"normal_001": _layout(1)}, {"patient_000_node_0": _layout(5),
                                                           "patient_001_node_0": _layout(6)})
    fine = {(0, 1): 0.1241, (0, 2): 0.1244, (1, 2): 0.2}          # slide indexes: normal_001, patient_000, patient_001
    real, calls = overlap._score_pairs, []

    def fake(signals, rows, jobs):
        calls.append(rows)
        out = real(signals, rows, jobs)
        return out if len(calls) == 1 else [[fine[i, j] for j in js] for i, js in rows]    # the second call: fine stage

    monkeypatch.setattr(overlap, "_score_pairs", fake)
    overlap.run(paths, jobs=1)
    with open(paths.qc / "overlap_nearest.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["score_c16"] for r in rows] == ["0.124", "0.124"]            # equal at 3 decimals; 0.1244 comes first
    assert [r["c17_slide"] for r in rows] == ["patient_001_node_0", "patient_000_node_0"]


def test_a_run_with_no_refined_pair_removes_the_sheet_of_an_earlier_run(tmp_path):
    paths = _corpus(tmp_path, {"normal_001": _layout(1)}, {})
    sheet = paths.qc / "overlap_pairs.png"
    sheet.write_bytes(b"old")
    overlap.run(paths, jobs=1)
    assert not sheet.exists()


def test_no_output_names_a_training_slide_beside_a_test_slide(tmp_path, monkeypatch):
    import csv

    _no_coarse_gate(monkeypatch)
    a = _layout(1)
    paths = _corpus(tmp_path, {"tumor_001": a, "normal_001": _layout(2), "normal_002": _layout(3),
                               "test_001": np.rot90(a).copy(), "test_002": _layout(4)}, {"patient_000_node_0": a})
    labels = []
    real = overlap._pair_label
    monkeypatch.setattr(overlap, "_pair_label", lambda *args: labels.append(real(*args)) or labels[-1])
    overlap.run(paths, jobs=1)
    train = ("normal_", "tumor_")
    lines = []
    for name in ("overlap_candidates.csv", "overlap_nearest.csv"):
        with open(paths.qc / name) as f:
            lines += [",".join(r) for r in csv.reader(f)]
    lines += labels
    with_test = [ln for ln in lines if "test_" in ln]
    assert any("c16-train" in ln for ln in with_test) and labels
    assert not [ln for ln in with_test if any(t in ln for t in train)]
    assert overlap.display_pair("c16-c16", "normal_001", "normal_002") == ("normal_001", "normal_002")
    assert overlap.display_pair("c16-c16", "test_001", "test_002") == ("test_001", "test_002")
    assert overlap.display_pair("c16-c17", "test_001", "patient_000_node_0") == ("test_001", "patient_000_node_0")
