from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from helpers import synthetic_he
from PIL import Image

from camelyon_mil import extract, qc, slide, stain, store


def test_dice_basic_cases():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert qc.dice(a, a) == 1.0
    assert qc.dice(a, ~a) == 0.0
    b = np.zeros((4, 4), bool)
    b[:1] = True
    assert qc.dice(a, b) == pytest.approx(2 * 4 / (8 + 4))
    assert qc.dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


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
