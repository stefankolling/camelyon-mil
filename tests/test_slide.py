import numpy as np
import pytest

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
