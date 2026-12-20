import inspect

import numpy as np
import pytest
from helpers import synthetic_he
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu

from camelyon_mil import config, grid, slide, tissue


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


def _hsv_pixels(sat: np.ndarray, value: np.ndarray) -> np.ndarray:
    """RGB pixels of the given HSV saturation and value: red is the maximum, green the minimum (pink-purple)."""
    return np.clip(np.round(np.stack([value, value * (1 - sat), value * (1 - 0.6 * sat)], -1)), 0, 255).astype(np.uint8)


def _node_with_pale_tissue():
    """The pilot finding (tumor_004): a dark, saturated node; apart from it, pale tissue (saturation 0.06–0.12);
    glass (saturation < 0.02) around both. Returns the image and the two regions."""
    rng = np.random.default_rng(0)
    h, w = 120, 240
    sat, value = rng.uniform(0.0, 0.015, (h, w)), np.full((h, w), 238.0)
    dark, pale = np.zeros((h, w), bool), np.zeros((h, w), bool)
    dark[10:110, 10:130] = True
    pale[30:90, 160:225] = True
    sat[dark], value[dark] = rng.uniform(0.45, 0.75, dark.sum()), rng.uniform(150, 200, dark.sum())
    sat[pale], value[pale] = rng.uniform(0.06, 0.12, pale.sum()), rng.uniform(220, 235, pale.sum())
    return _hsv_pixels(sat, value), dark, pale


def test_the_mask_keeps_pale_tissue_that_otsu_dropped():
    img, dark, pale = _node_with_pale_tissue()
    glass = ~dark & ~pale
    sat = rgb2hsv(img)[..., 1]
    assert sat[glass].max() < 0.02 and 0.05 < sat[pale].min() and sat[pale].max() < 0.13
    mask = tissue.tissue_mask(img)
    assert mask[dark].mean() > 0.99 and mask[pale].mean() > 0.98 and not mask[glass].any()
    assert mask[ndimage.binary_erosion(pale, iterations=3)].all()   # the median rounds only the corners
    # Why Otsu was replaced: the dark node sets the threshold, and the pale tissue lies below it
    otsu = max(float(threshold_otsu(sat)), 0.05)
    assert otsu > np.median(sat[pale]) and (sat[pale] > otsu).mean() < 0.01


def test_the_median_filter_removes_isolated_salt_noise():
    rng = np.random.default_rng(1)
    img = np.full((100, 100, 3), 240, np.uint8)
    salt = rng.random((100, 100)) < 0.05                     # isolated saturated pixels on glass
    img[salt] = (200, 60, 150)
    assert not tissue.tissue_mask(img, min_object_px=0).any()           # the median alone removes them
    assert tissue.tissue_mask(img, median_px=1, min_object_px=0)[salt].all()   # without it they are tissue


def test_specks_that_survive_the_median_are_removed():
    img = synthetic_he(200, 300)
    img[5:12, 5:12] = (150, 60, 140)                         # 7 × 7 px: the 7 px median keeps most of it
    assert tissue.tissue_mask(img, min_object_px=0)[5:12, 5:12].any()
    assert not tissue.tissue_mask(img)[5:12, 5:12].any()     # under 64 px: removed


def test_the_threshold_is_a_parameter():
    img = np.full((40, 40, 3), 240, np.uint8)
    img[10:30, 10:30] = _hsv_pixels(np.full((20, 20), 0.06), np.full((20, 20), 230.0))
    assert tissue.tissue_mask(img)[20, 20]
    assert not tissue.tissue_mask(img, sat_threshold=0.1).any()


def test_the_mask_method_names_every_parameter():
    """A parameter change must rename the method, or run_jobs would keep feature files made with the old mask."""
    assert config.MASK_METHOD == "clam_sat8_med7_min64_fill_16um"
    assert config.SAT_THRESHOLD * 255 == 8 and "_sat8_" in config.MASK_METHOD
    assert config.MEDIAN_PX == 7 and "_med7_" in config.MASK_METHOD
    assert config.MIN_OBJECT_PX == 64 and "_min64_" in config.MASK_METHOD
    assert config.MASK_UM_PER_PX == 16.0 and config.MASK_METHOD.endswith("_fill_16um")    # holes always filled
    defaults = inspect.signature(tissue.tissue_mask).parameters
    assert defaults["sat_threshold"].default == config.SAT_THRESHOLD
    assert defaults["median_px"].default == config.MEDIAN_PX
    assert defaults["min_object_px"].default == config.MIN_OBJECT_PX
    for fn in (tissue.mask_level, tissue.mask_level_image):
        assert inspect.signature(fn).parameters["um_per_px"].default == config.MASK_UM_PER_PX
    assert set(defaults) == {"rgb", "sat_threshold", "median_px", "min_object_px"}   # a new one belongs in the name


def test_glass_just_below_the_threshold_is_excluded_and_tissue_just_above_it_kept():
    """The margin on some scanners: their glass reaches a saturation of 0.027-0.030 (docs/notes/tissue-mask.md)."""
    img = np.full((60, 120, 3), 255, np.uint8)
    img[:, :60] = _hsv_pixels(np.full((60, 60), 0.028), np.full((60, 60), 250.0))      # tinted glass
    img[10:50, 70:110] = _hsv_pixels(np.full((40, 40), 0.035), np.full((40, 40), 250.0))  # very pale tissue
    sat = rgb2hsv(img)[..., 1]
    assert sat[:, :60] == pytest.approx(0.028, abs=0.001) and sat[30, 90] == pytest.approx(0.036, abs=0.001)
    mask = tissue.tissue_mask(img)
    assert not mask[:, :60].any() and mask[10:50, 70:110].mean() > 0.97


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
    # 27,839 tiles: CLAM's mask keeps the pale perinodal fat around the four nodes. The Otsu mask before it kept
    # the nodes alone: 10,557 tiles (benchmark: 12,961 tiles of 101 µm). docs/notes/tissue-mask.md
    assert 24_000 < len(g) < 32_000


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
