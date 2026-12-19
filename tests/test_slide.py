import numpy as np
import pytest
from PIL import Image

from camelyon_mil import slide


class FakeLevels:
    def __init__(self, mpp0, n=9):
        self.mpp0 = mpp0
        self.level_downsamples = [2.0 ** i for i in range(n)]
        self.level_dimensions = [(100_000 // 2 ** i, 80_000 // 2 ** i) for i in range(n)]


@pytest.mark.parametrize("mpp0, target, want", [
    (0.226, 0.5, 1),    # Utrecht-like: level 1 = 0.452 µm/px
    (0.243, 0.5, 1),    # Radboud-like: level 1 = 0.486 µm/px
    (0.26, 0.5, 1),     # level 1 = 0.52, within the 5% slack
    (0.30, 0.5, 0),     # level 1 = 0.60 would upsample, so read level 0
    (0.226, 16.0, 6),   # level 6 = 14.5 µm/px; level 7 = 28.9 is too coarse
])
def test_pick_level(mpp0, target, want):
    assert slide.pick_level(FakeLevels(mpp0), target) == want


def test_pick_level_falls_back_to_level0_when_every_level_is_too_coarse():
    assert slide.pick_level(FakeLevels(1.0), 0.5) == 0


def test_array_reader_builds_a_two_times_pyramid():
    img = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    r = slide.ArrayReader(img, mpp0=0.25, n_levels=3)
    assert r.level_dimensions == ((96, 64), (48, 32), (24, 16))
    assert r.level_downsamples == (1.0, 2.0, 4.0)
    assert np.array_equal(r.read_region(0, 0, 0, 96, 64), img)


def test_array_reader_pads_outside_with_white():
    img = np.zeros((32, 32, 3), np.uint8)
    out = slide.ArrayReader(img, mpp0=1.0, n_levels=2).read_region(16, 16, 1, 16, 16)  # level-1 origin (8, 8)
    assert out.shape == (16, 16, 3)
    assert (out[:8, :8] == 0).all() and (out[8:, :] == 255).all() and (out[:, 8:] == 255).all()


@pytest.mark.data
def test_openslide_reader_on_tumor_108(tumor_108):
    r = slide.open_slide(tumor_108)
    assert abs(r.mpp0 - 0.2263) < 1e-3
    assert slide.pick_level(r, 0.5) == 1
    assert r.metadata()["manufacturer"] == "Hamamatsu"
    region = r.read_region(60_000, 50_000, 1, 300, 200)
    assert region.shape == (200, 300, 3) and region.dtype == np.uint8


@pytest.mark.data
def test_openslide_origin_is_in_level0_pixels(tumor_108):
    """A level-1 read and a level-0 read at the same origin must show the same tissue."""
    r = slide.open_slide(tumor_108)
    lvl = 6
    thumb = r.read_region(0, 0, lvl, *r.level_dimensions[lvl])
    sat = thumb.max(axis=2).astype(int) - thumb.min(axis=2)
    ty, tx = np.unravel_index(np.argmax(sat), sat.shape)          # the most stained spot: never blank
    x0, y0 = int(tx * r.level_downsamples[lvl]), int(ty * r.level_downsamples[lvl])
    ds = r.level_downsamples[1]
    coarse = r.read_region(x0, y0, 1, 64, 64)
    fine = r.read_region(x0, y0, 0, int(64 * ds), int(64 * ds))
    down = np.asarray(Image.fromarray(fine).resize((64, 64), Image.BOX))
    assert coarse.std() > 20
    assert np.abs(down.astype(int) - coarse.astype(int)).mean() < 10


@pytest.mark.data
def test_openslide_pads_outside_the_slide_with_white(tumor_108):
    r = slide.open_slide(tumor_108)
    w0, h0 = r.level_dimensions[0]
    ds = r.level_downsamples[1]
    out = r.read_region(int(w0 - 50 * ds), int(h0 - 50 * ds), 1, 100, 100)
    assert out.shape == (100, 100, 3)
    assert (out[:, 52:] == 255).all() and (out[52:, :] == 255).all()
