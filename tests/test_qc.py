import numpy as np
import pytest
import tifffile
from PIL import Image

from camelyon_mil import qc, store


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
    assert Image.open(out).size == (200, 2 * 118)


def test_official_mask_key():
    assert qc.official_mask_key("tumor_001") == "CAMELYON16/background_tissue/tumor_001_tissue.tif"


@pytest.mark.data
def test_augmentation_sheet_on_tumor_108(tumor_108, tmp_path):
    out = qc.augmentation_sheet(tumor_108, "tumor_108", tmp_path / "aug.png", n_tiles=2)
    assert Image.open(out).size == (6 * 224, 20 + 2 * 224)
