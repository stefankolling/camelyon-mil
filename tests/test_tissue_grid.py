import numpy as np
import pytest
from helpers import synthetic_he

from camelyon_mil import grid, slide, tissue


def test_tissue_mask_finds_the_stained_ellipse_and_drops_specks():
    img = synthetic_he(200, 300)
    img[5:8, 5:8] = (150, 60, 140)          # 9-pixel speck far from the tissue
    yy, xx = np.mgrid[0:200, 0:300]
    truth = ((xx - 150) / 105) ** 2 + ((yy - 100) / 70) ** 2 <= 1
    mask = tissue.tissue_mask(img)
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.95
    assert not mask[5:8, 5:8].any()


def test_tissue_mask_fills_holes():
    img = synthetic_he(200, 300)
    img[95:105, 145:155] = 255              # white hole inside the tissue
    assert tissue.tissue_mask(img)[100, 150]


def test_tissue_mask_ignores_blank_and_black():
    assert not tissue.tissue_mask(np.full((50, 50, 3), 255, np.uint8)).any()
    assert not tissue.tissue_mask(np.zeros((50, 50, 3), np.uint8)).any()


def test_grid_tile_size_follows_micrometres():
    mask = np.ones((10, 10), bool)
    g = grid.make_grid((4480, 4480), mpp0=0.25, mask=mask, mask_mpp=112.0)
    assert g.tile_size0 == pytest.approx(448.0)
    assert len(g) == 100


def test_grid_counts_the_same_tiles_on_two_scanners():
    """The same 10 mm × 6 mm of tissue, imaged at 0.25 and at 0.226 µm/px."""
    counts = []
    for mpp0 in (0.25, 0.226):
        dims = (int(10_000 / mpp0), int(6_000 / mpp0))
        mask = np.ones((6_000 // 16, 10_000 // 16), bool)
        counts.append(len(grid.make_grid(dims, mpp0, mask, mask_mpp=16.0)))
    assert counts[0] == counts[1] == (10_000 // 112) * (6_000 // 112)


def test_grid_respects_the_tissue_fraction():
    mask = np.zeros((4, 8), bool)            # 28 µm per mask px: each 112 µm tile covers 4 × 4 mask px
    mask[0:2, 0:2] = True                    # tile 0: 4 of 16 px = 25% tissue; tile 1: none
    g = grid.make_grid((224 * 2, 224), mpp0=0.5, mask=mask, mask_mpp=28.0)
    assert [tuple(c) for c in g.coords0] == [(0, 0)]
    g_strict = grid.make_grid((224 * 2, 224), mpp0=0.5, mask=mask, mask_mpp=28.0, min_fraction=0.3)
    assert len(g_strict) == 0


def test_grid_tiles_stay_inside_the_slide_and_come_in_raster_order():
    img = synthetic_he(256, 384)
    r = slide.ArrayReader(img, mpp0=4.0, n_levels=4)
    thumb, mask_mpp = tissue.mask_level_image(r)
    assert mask_mpp == 16.0
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    assert len(g) > 0
    assert (g.coords0 + g.tile_size0 <= np.array(r.level_dimensions[0]) + 1).all()
    keys = [(y, x) for x, y in g.coords0]
    assert keys == sorted(keys)


@pytest.mark.data
def test_grid_on_tumor_108_is_plausible(tumor_108):
    r = slide.open_slide(tumor_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    # benchmark: 12,961 tiles of 101 µm, so about 10,600 tiles of 112 µm
    assert 8_000 < len(g) < 14_000


class _BigLevels:
    """A slide whose coarsest level is still huge. read_region records its calls."""
    def __init__(self, w, h):
        self.mpp0 = 16.0
        self.mpp0_y = 16.0
        self.level_downsamples = (1.0,)
        self.level_dimensions = ((w, h),)
        self.reads = 0

    def read_region(self, x0, y0, level, w, h):
        self.reads += 1
        return np.zeros((1, 1, 3), np.uint8)


def test_mask_level_image_refuses_a_level_over_200_megapixels():
    big = _BigLevels(20_001, 10_000)
    with pytest.raises(ValueError, match="over 200 M px"):
        tissue.mask_level_image(big)
    assert big.reads == 0
    ok = _BigLevels(20_000, 10_000)
    tissue.mask_level_image(ok)
    assert ok.reads == 1


def test_tile_grids_compare_by_identity():
    g = grid.TileGrid(np.zeros((3, 2), np.int64), 4.0)
    assert g == g and g != grid.TileGrid(g.coords0.copy(), 4.0)   # no "truth value of an array" error
    assert hash(g) == hash(g)
