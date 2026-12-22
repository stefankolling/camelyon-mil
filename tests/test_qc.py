from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from helpers import synthetic_he
from PIL import Image

from camelyon_mil import config, extract, qc, slide, stain, store


def test_dice_basic_cases():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert qc.dice(a, a) == 1.0
    assert qc.dice(a, ~a) == 0.0
    b = np.zeros((4, 4), bool)
    b[:1] = True
    assert qc.dice(a, b) == pytest.approx(2 * 4 / (8 + 4))
    assert qc.dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def test_agreement_tells_the_direction_of_the_error():
    official = np.zeros((10, 10), bool)
    official[:, :8] = True                          # 80 px of tissue
    ours = np.zeros((10, 10), bool)
    ours[:, :4] = True                              # 40 px, all of them tissue: half the tissue found
    a = qc.agreement(ours, official)
    assert (a.precision, a.recall) == (1.0, 0.5) and a.dice == pytest.approx(qc.dice(ours, official))
    a = qc.agreement(official, ours)                # the other way round: too much
    assert (a.precision, a.recall) == (0.5, 1.0)
    empty = np.zeros((10, 10), bool)
    assert qc.agreement(empty, official) == qc.TissueAgreement(0.0, 1.0, 0.0)   # nothing claimed, nothing found
    assert qc.agreement(ours, empty) == qc.TissueAgreement(0.0, 0.0, 1.0)


def test_load_official_mask_picks_a_page_and_resizes(tmp_path):
    p = tmp_path / "m.tif"
    big = np.zeros((400, 600), np.uint8)
    big[:, :300] = 1
    with tifffile.TiffWriter(p) as w:
        for f in (1, 2, 4):
            w.write(big[::f, ::f], tile=(16, 16), compression="lzw")
    m = qc.load_official_mask(p, (50, 75))
    assert m.shape == (50, 75) and m.dtype == bool
    assert m[:, :35].all() and not m[:, 40:].any()


def _h5(path, mask):
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 4))},
                      thumbnail=np.full(mask.shape + (3,), 200, np.uint8), tissue_mask=mask,
                      attrs={"slide_id": path.stem})


def test_tissue_dice_compares_stored_and_official(tmp_path):
    mask = np.zeros((40, 60), bool)
    mask[:, :30] = True
    _h5(tmp_path / "normal_001.h5", mask)
    official = tmp_path / "normal_001_tissue.tif"
    tifffile.imwrite(official, mask.astype(np.uint8), tile=(16, 16))
    assert qc.tissue_dice(tmp_path / "normal_001.h5", official) == pytest.approx(1.0)
    assert qc.tissue_agreement(tmp_path / "normal_001.h5", official) == qc.TissueAgreement(1.0, 1.0, 1.0)


def test_contact_sheet_lays_out_cells(tmp_path):
    for i in range(3):
        _h5(tmp_path / f"s{i}.h5", np.eye(40, 60, dtype=bool))
    out = qc.contact_sheet(sorted(tmp_path.glob("*.h5")), tmp_path / "sheet.png", cols=2, cell=100)
    with Image.open(out) as im:
        assert im.size == (200, 2 * 118)


def test_official_mask_key():
    assert qc.official_mask_key("tumor_001") == "CAMELYON16/background_tissue/tumor_001_tissue.tif"


@pytest.mark.data
def test_augmentation_sheet_on_tumor_108(tumor_108, tmp_path):
    out = qc.augmentation_sheet(tumor_108, "tumor_108", tmp_path / "aug.png", n_tiles=2)
    with Image.open(out) as im:
        assert im.size == (6 * 224, 20 + 2 * 224)


class _MeanEncoder:
    name = "mean"
    dim = 3

    def __call__(self, x_uint8):
        return x_uint8.float().cpu().mean(dim=(2, 3))


def _synthetic_reader():
    return slide.ArrayReader(synthetic_he(384, 576, seed=3), mpp0=4.0, n_levels=4)


def test_contact_sheet_outline_survives_the_shrink(tmp_path):
    p = tmp_path / "big.h5"
    mask = np.zeros((1600, 2000), bool)
    mask[400:1200, 500:1500] = True
    store.write_slide(p, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=np.full((1600, 2000, 3), 230, np.uint8),
                      tissue_mask=mask, attrs={})
    out = qc.contact_sheet([p], tmp_path / "sheet.png", cols=1)
    with Image.open(out) as im:
        px = np.asarray(im.convert("RGB"))
    assert (px == qc._OUTLINE).all(-1).sum() > 400        # a crisp one-pixel line around a 160 × 128 px box


def test_gallery_shows_the_colours_extraction_stores(tmp_path):
    reader = _synthetic_reader()
    out = tmp_path / "s.h5"
    opts = extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=4, with_views=True, allow_upsampling=True)
    extract.extract_slide("unused", "tumor_999", out, {"phikon": _MeanEncoder()}, opts,
                          reader_factory=lambda _: reader, device=torch.device("cpu"))
    attrs = store.read_attrs(out)
    cols = dict(qc.augmentation_columns(reader, "tumor_999", n_tiles=3))
    raw = cols["raw"]
    params = stain.MacenkoParams(he=np.asarray(attrs["macenko"]["he"]), max_c=np.asarray(attrs["macenko"]["max_c"]))
    assert (cols["Macenko"].int() - stain.macenko_apply(raw, params).int()).abs().max() <= 1
    for v, p in enumerate(attrs["hed_views"]):
        assert torch.equal(cols[f"HED view {v}"], stain.HedPerturbation(tuple(p["alpha"]), tuple(p["beta"])).apply(raw))
    assert torch.equal(dict(qc.augmentation_columns(reader, "tumor_999", n_tiles=3))["raw"], raw)  # same seed


def test_gallery_shows_raw_when_the_macenko_estimate_fails(monkeypatch):
    def fail(*args, **kwargs):
        raise stain.StainEstimationError("only 12 stained pixels")

    monkeypatch.setattr(qc, "estimate_slide_macenko", fail)
    cols = qc.augmentation_columns(_synthetic_reader(), "tumor_999", n_tiles=2)
    assert cols[1][0] == "Macenko failed: raw" and torch.equal(cols[1][1], cols[0][1])


def _ellipse(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx + 0.5) / w - 0.5) ** 2 / 0.35 ** 2 + ((yy + 0.5) / h - 0.5) ** 2 / 0.3 ** 2 <= 1


@pytest.mark.parametrize("scale", [2.0, 0.5])
def test_tissue_dice_with_the_official_mask_at_another_resolution(tmp_path, scale):
    """The same tissue drawn at the stored mask's grid and at twice or half its resolution."""
    _h5(tmp_path / "normal_001.h5", _ellipse(100, 150))
    official = tmp_path / "normal_001_tissue.tif"
    tifffile.imwrite(official, _ellipse(int(100 * scale), int(150 * scale)).astype(np.uint8), tile=(16, 16))
    assert qc.tissue_dice(tmp_path / "normal_001.h5", official) > 0.97


def test_an_empty_contact_sheet_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        qc.contact_sheet([], tmp_path / "sheet.png")
    assert not (tmp_path / "sheet.png").exists()


def test_the_gallery_shows_every_tile_of_a_small_slide(tmp_path, monkeypatch):
    reader = slide.ArrayReader(synthetic_he(96, 128, seed=1), mpp0=4.0, n_levels=4)
    cols = qc.augmentation_columns(reader, "tumor_999", n_tiles=1000)
    n = len(cols[0][1])
    assert 0 < n < 1000 and all(len(batch) == n for _, batch in cols)
    monkeypatch.setattr(qc, "open_slide", lambda path: reader)
    out = qc.augmentation_sheet(Path("unused"), "tumor_999", tmp_path / "aug.png", n_tiles=1000)
    with Image.open(out) as im:
        assert im.size == (6 * 224, 20 + n * 224)


def test_the_gallery_refuses_a_slide_without_tissue():
    blank = slide.ArrayReader(np.full((96, 128, 3), 255, np.uint8), mpp0=4.0, n_levels=4)
    with pytest.raises(extract.NoTissueError):
        qc.augmentation_columns(blank, "x")


# ---------------------------------------------------------------- tumour coverage (CAMELYON16 train annotations)


def _box(x0, y0, x1, y1, mpp0=0.5):
    """A rectangle given in µm, as level-0 pixel coordinates."""
    return [(x / mpp0, y / mpp0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def _asap_xml(path, annotations):
    """An ASAP annotation file as CAMELYON16 ships them: (PartOfGroup, [(x, y), ...]) per annotation."""
    body = "".join(
        f'<Annotation Name="Annotation {i}" Type="Polygon" PartOfGroup="{group}" Color="#F4FA58"><Coordinates>'
        + "".join(f'<Coordinate Order="{k}" X="{x}" Y="{y}" />' for k, (x, y) in enumerate(pts))
        + "</Coordinates></Annotation>" for i, (group, pts) in enumerate(annotations))
    path.write_text(f'<?xml version="1.0"?><ASAP_Annotations><Annotations>{body}</Annotations>'
                    '<AnnotationGroups><Group Name="_0" PartOfGroup="None" Color="#64FE2E"><Attributes /></Group>'
                    '</AnnotationGroups></ASAP_Annotations>')
    return path


def _coverage_slide(tmp_path, mask_method=config.MASK_METHOD):
    """A 2400 × 1600 µm slide at 0.5 µm/px, its mask at 16 µm/px: tissue left of x = 1600 µm, kept tiles (112 µm)
    over x < 1120 µm and y < 672 µm. Three lesions: A inside both, with a hole excluded; B outside both, partly
    excluded; C in the mask, a corner of it in the tiles."""
    mask = np.zeros((100, 150), bool)
    mask[:, :100] = True
    coords = np.array([(i * 224, j * 224) for j in range(6) for i in range(10)], np.int64)
    h5 = tmp_path / "tumor_001.h5"
    store.write_slide(h5, coords0=coords, tile_size0=224.0, mpp0=0.5, features={"phikon_raw": np.zeros((60, 4))},
                      thumbnail=np.zeros((100, 150, 3), np.uint8), tissue_mask=mask,
                      attrs={"slide_id": "tumor_001", "mask_mpp": 16.0, "mask_method": mask_method})
    xml = _asap_xml(tmp_path / "tumor_001.xml", [
        ("Tumor", _box(100, 100, 600, 600)),           # A: 250,000 µm²
        ("_0", _box(1800, 900, 2300, 1400)),           # B: 250,000 µm²
        ("_1", _box(900, 400, 1400, 900)),             # C: 250,000 µm², 220 × 272 µm of it in the tiles
        ("_2", _box(200, 200, 400, 400)),              # 40,000 µm² excluded from A
        ("Exclusion", _box(1800, 900, 1900, 1000)),    # 10,000 µm² excluded from B
    ])
    return h5, xml


def test_tumour_coverage_counts_area_in_the_mask_and_tiles_and_the_lesions_no_tile_touches(tmp_path):
    h5, xml = _coverage_slide(tmp_path)
    cov = qc.slide_tumour_coverage(h5, xml)
    total = 210_000 + 240_000 + 250_000                                          # µm², exclusions subtracted
    assert (cov.slide_id, cov.mask_method, cov.lesions, cov.lesions_missed, cov.lesions_unmeasured,
            cov.lesions_excluded, cov.lesions_excluded_missed) == ("tumor_001", config.MASK_METHOD, 3, 1, 0, 0, 0)
    assert cov.tumour_mm2 == pytest.approx(total / 1e6, rel=0.03)
    assert cov.pct_in_mask == pytest.approx(100 * (210_000 + 250_000) / total, abs=1.0)
    assert cov.pct_in_tiles == pytest.approx(100 * (210_000 + 220 * 272) / total, abs=1.0)


def test_each_lesion_is_measured_wholly_excluded_or_unmeasured(tmp_path):
    """Measured: some of its tumour survives the exclusions, and it is covered or missed. Wholly inside exclusions:
    it adds no area, and, as the reference masks disagree on such lesions, it counts as tumour for the criterion:
    excluded-missed if no tile touches its own polygon. Outside the mask's raster: nothing to measure at all,
    counted apart so that a gate on the missed lesions cannot pass it unseen."""
    h5, _ = _coverage_slide(tmp_path)
    xml = _asap_xml(tmp_path / "tumor_001.xml", [
        ("Tumor", _box(100, 100, 600, 600)),           # measured, in the tiles: 250,000 µm²
        ("_0", _box(1800, 900, 2300, 1400)),           # measured, missed: 250,000 µm²
        ("_1", _box(700, 100, 800, 200)),              # wholly excluded, in the tiles
        ("Exclusion", _box(650, 50, 850, 250)),
        ("_0", _box(1700, 100, 1800, 200)),            # wholly excluded, outside the tiles
        ("_2", _box(1650, 50, 1850, 250)),
        ("Tumor", _box(3000, 3000, 3200, 3200)),       # beyond the slide
    ])
    cov = qc.slide_tumour_coverage(h5, xml)
    assert (cov.lesions, cov.lesions_missed, cov.lesions_unmeasured, cov.lesions_excluded,
            cov.lesions_excluded_missed) == (5, 1, 1, 2, 1)
    assert cov.tumour_mm2 == pytest.approx(0.5, rel=0.03) and cov.pct_in_tiles == pytest.approx(50.0, abs=1.0)
    xml = _asap_xml(tmp_path / "tumor_001.xml", [("Tumor", _box(700, 100, 800, 200)),
                                                 ("Exclusion", _box(650, 50, 850, 250))])     # nothing left
    cov = qc.slide_tumour_coverage(h5, xml)
    assert (cov.lesions, cov.lesions_missed, cov.lesions_unmeasured, cov.lesions_excluded,
            cov.lesions_excluded_missed, cov.tumour_mm2) == (1, 0, 0, 1, 0, 0.0) and np.isnan(cov.pct_in_tiles)
    xml = _asap_xml(tmp_path / "tumor_001.xml", [("Tumor", _box(3000, 3000, 3200, 3200)),
                                                 ("_1", _box(2500, 0, 2600, 100))])        # both beyond the slide
    cov = qc.slide_tumour_coverage(h5, xml)
    assert (cov.lesions, cov.lesions_missed, cov.lesions_unmeasured, cov.lesions_excluded) == (2, 0, 2, 0)
    assert np.isnan(cov.pct_in_tiles)


def test_tumour_coverage_of_a_file_without_a_mask_method_says_none(tmp_path):
    h5, xml = _coverage_slide(tmp_path, mask_method=None)
    assert qc.slide_tumour_coverage(h5, xml).mask_method == "none"


def test_a_lesion_one_tile_touches_is_not_missed(tmp_path):
    h5, _ = _coverage_slide(tmp_path)
    xml = _asap_xml(tmp_path / "tumor_001.xml", [("Tumor", _box(1110, 660, 1500, 1000))])  # a 10 × 12 µm corner
    cov = qc.slide_tumour_coverage(h5, xml)
    assert cov.lesions == 1 and cov.lesions_missed == 0 and 0 < cov.pct_in_tiles < 1


def test_annotation_groups_follow_camelyon16(tmp_path):
    xml = _asap_xml(tmp_path / "tumor_002.xml", [("Tumor", _box(0, 0, 1, 1)), ("_0", _box(0, 0, 2, 2)),
                                                 ("_1", _box(0, 0, 3, 3)), ("Exclusion", _box(0, 0, 4, 4)),
                                                 ("_2", _box(0, 0, 5, 5))])
    ann = qc.read_annotation(xml)
    assert [p[2, 0] for p in ann.tumour] == [2, 4, 6] and [p[2, 0] for p in ann.exclusion] == [8, 10]
    _asap_xml(xml, [("Metastasis", _box(0, 0, 1, 1))])
    with pytest.raises(qc.AnnotationError, match="unknown annotation group 'Metastasis'"):
        qc.read_annotation(xml)
    _asap_xml(xml, [("Tumor", [("12,5", 3)])])
    with pytest.raises(qc.AnnotationError, match="'Annotation 0' is not a number"):
        qc.read_annotation(xml)
    xml.write_text("<ASAP_Annotations><Annotations>")
    with pytest.raises(qc.AnnotationError, match="not XML"):
        qc.read_annotation(xml)


@pytest.mark.parametrize("slide_id", ["test_001", "normal_001", "Tumor_001", "tumor_001/../test_001", "tumor_",
                                      "patient_000_node_0"])
def test_annotations_of_anything_but_a_train_tumour_slide_are_refused(tmp_path, slide_id):
    """Sealed: the test_* annotations would reveal which test slides hold tumour."""
    assert not qc.is_train_tumour(slide_id)
    with pytest.raises(qc.AnnotationRefused, match="would reveal the hidden test labels"):
        qc.annotation_key(slide_id)
    missing = tmp_path / f"{slide_id.replace('/', '_')}.xml"
    assert not missing.exists()                              # refused before it is opened: no FileNotFoundError
    with pytest.raises(qc.AnnotationRefused):
        qc.read_annotation(missing)
    with pytest.raises(FileNotFoundError):                   # whereas a train tumour slide's file is opened
        qc.read_annotation(tmp_path / "tumor_001.xml")


def test_the_annotation_key_of_a_train_tumour_slide():
    assert qc.is_train_tumour("tumor_111")
    assert qc.annotation_key("tumor_004") == "CAMELYON16/annotations/tumor_004.xml"


def _pinned_sheet(tmp_path):
    """Three feature files with distinct images, as `cm qc-tissue` makes its CAMELYON16 sheet from them."""
    rng = np.random.default_rng(5)
    for i in range(3):
        mask = np.zeros((50 + 7 * i, 70), bool)
        mask[8:30, 10:50] = True
        store.write_slide(tmp_path / f"s{i}.h5", coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                          features={"phikon_raw": np.zeros((1, 1024))},
                          thumbnail=rng.integers(0, 256, (*mask.shape, 3), dtype=np.uint8), tissue_mask=mask,
                          attrs={})
    return qc.contact_sheet(sorted(tmp_path.glob("*.h5")), tmp_path / "sheet.png", cols=2, cell=100)


def test_the_camelyon16_contact_sheet_pixels_are_pinned(tmp_path):
    import hashlib
    with Image.open(_pinned_sheet(tmp_path)) as im:
        px = np.asarray(im.convert("RGB"))
    assert px.shape == (236, 200, 3)
    digest = hashlib.sha256(px.tobytes()).hexdigest()
    assert digest == "02881c1f68cdb34b84debc17460e2be109156c00f8b98a1bfb37c714c49bd84e"


def _c17_corpus(tmp_path, ids, no_image=()):
    import json

    from camelyon_mil import manifest, probe
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    out = paths.qc / "probe" / "c17"
    out.mkdir(parents=True)
    for k, sid in enumerate(ids):
        has = sid not in no_image
        if has:
            thumb = np.full((60, 90, 3), 200 + k % 50, np.uint8)
            mask = np.zeros((60, 90), bool)
            mask[10:40, 10:70] = True
            np.savez_compressed(out / f"{sid}.npz", thumb=thumb, mask=mask)
        (out / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True,
                                                     "thumb": has, "mask_method": config.MASK_METHOD,
                                                     "coarse_reason": None if has else "compression 8"}))
    manifest.write_records(paths.manifest, [SlideRecord(s, "c17", "labelled", 0, s[:11], f"k/{s}", 1, "", "")
                                            for s in reversed(ids)])
    return paths


def test_the_c17_contact_sheets_page_by_slide_id_with_a_grey_cell_for_a_slide_without_an_image(tmp_path):
    ids = [f"patient_{p:03d}_node_{n}" for p in range(2) for n in range(5)]
    paths = _c17_corpus(tmp_path, ids, no_image={"patient_001_node_1"})
    stale = paths.qc / "contact_sheet_c17_9.png"
    stale.write_bytes(b"old")
    sheets = qc.c17_contact_sheets(paths, per_page=4, cols=2, cell=100)
    assert [s.name for s in sheets] == ["contact_sheet_c17_1.png", "contact_sheet_c17_2.png",
                                        "contact_sheet_c17_3.png"] and not stale.exists()
    sizes = []
    for s in sheets:
        with Image.open(s) as im:
            sizes.append(im.size)
    assert sizes == [(200, 2 * 118), (200, 2 * 118), (200, 118)]          # 4 + 4 + 2 slides, 2 columns
    with Image.open(sheets[1]) as im:       # page 2: patient_000_node_4, patient_001_node_{0,1,2}; node_1 has no image
        px = np.asarray(im.convert("RGB"))
    assert (px[118 + 18:, :100] == 200).all()                              # cell 3 (row 2, left): the grey cell
    assert not (px[18:118, 100:] == 200).all()                              # cell 2 (row 1, right): a picture
    with Image.open(sheets[0]) as im:
        assert (np.asarray(im.convert("RGB")) == qc._OUTLINE).all(-1).any()      # the mask outline is drawn


def test_a_mismatched_mask_in_the_last_slide_leaves_the_earlier_pages_untouched(tmp_path):
    import json

    from camelyon_mil import probe

    ids = [f"patient_{p:03d}_node_{n}" for p in range(2) for n in range(5)]
    paths = _c17_corpus(tmp_path, ids)
    earlier = [paths.qc / "contact_sheet_c17_1.png", paths.qc / "contact_sheet_c17_2.png"]
    for f in earlier:
        f.write_bytes(b"old")
    last = paths.qc / "probe" / "c17" / f"{ids[-1]}.json"
    last.write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True, "thumb": True,
                                "mask_method": "another"}))
    with pytest.raises(probe.ProbeMaskError):
        qc.c17_contact_sheets(paths, per_page=4, cols=2, cell=100)
    assert [f.read_bytes() for f in earlier] == [b"old", b"old"]
    assert sorted(p.name for p in paths.qc.glob("contact_sheet_c17_*.png")) == [f.name for f in earlier]


def test_cm_qc_contact_turns_a_mismatched_probe_mask_into_one_error_line(tmp_path, monkeypatch, capsys):
    import json

    from camelyon_mil import cli, probe

    paths = _c17_corpus(tmp_path, ["patient_000_node_0", "patient_001_node_0"])
    (paths.qc / "probe" / "c17" / "patient_001_node_0.json").write_text(
        json.dumps({"probe_version": probe.PROBE_VERSION, "coarse": True, "thumb": True, "mask_method": "another"}))
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["qc-contact", "--set", "c17"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm: error: ") and err.count("\n") == 1 and "patient_001_node_0" in err


def test_cm_qc_contact_writes_the_pages(tmp_path, monkeypatch, capsys):
    from camelyon_mil import cli
    paths = _c17_corpus(tmp_path, [f"patient_{p:03d}_node_0" for p in range(3)])
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["qc-contact", "--set", "c17"]) == 0
    assert "1 contact sheets" in capsys.readouterr().out and (paths.qc / "contact_sheet_c17_1.png").exists()
