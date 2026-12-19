import functools
import pickle

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from camelyon_mil import grid, slide, tiles, tissue


def _smooth_image(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = np.stack([gaussian_filter(rng.random((h, w)), 3) for _ in range(3)], -1)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return img.astype(np.uint8)


def _array_factory(img, mpp0):
    return slide.ArrayReader(img, mpp0=mpp0, n_levels=4)


@pytest.fixture
def setup():
    img = _smooth_image(3000, 4000)
    mpp0 = 0.226                                   # level 1 = 0.452 µm/px: a real resampling factor
    reader = _array_factory(img, mpp0)
    mask = np.ones((10, 10), bool)
    g = grid.make_grid(reader.level_dimensions[0], mpp0, mask, mask_mpp=mpp0 * 400)
    level = slide.pick_level(reader, 0.5)
    factory = functools.partial(_array_factory, img, mpp0)
    return reader, g, level, factory


def test_region_tiles_cover_every_tile_exactly_once(setup):
    reader, g, level, factory = setup
    ds = tiles.RegionTiles(factory, g, level, reader.level_downsamples[level], region_tiles=3)
    seen = np.concatenate([ds[i][1].numpy() for i in range(len(ds))])
    assert sorted(seen.tolist()) == list(range(len(g)))


def _assert_same_tile(got_chw: torch.Tensor, ref_hwc: np.ndarray, label: str) -> None:
    """Pillow's resampler is not exactly shift-invariant: the same pixels at another offset in a larger
    image can round 1–2 grey levels differently, with no bias. A wrong tile or a misplaced box differs
    by tens of grey levels."""
    diff = np.abs(got_chw.numpy().transpose(1, 2, 0).astype(int) - ref_hwc.astype(int))
    assert diff.max() <= 2 and diff.mean() < 0.25, f"{label}: max {diff.max()}, mean {diff.mean():.3f}"


def test_region_tiles_match_the_direct_reader(setup):
    reader, g, level, factory = setup
    ds = tiles.RegionTiles(factory, g, level, reader.level_downsamples[level], region_tiles=3)
    for i in range(len(ds)):
        batch, idx = ds[i]
        for k, j in enumerate(idx.tolist()):
            _assert_same_tile(batch[k], tiles.read_tile_direct(reader, *g.coords0[j], g.tile_size0, level),
                              f"tile {j}")
    assert batch.shape[1:] == (3, 224, 224) and batch.dtype == torch.uint8


def test_region_tiles_pickle_without_the_open_reader(setup):
    reader, g, level, factory = setup
    ds = tiles.RegionTiles(factory, g, level, reader.level_downsamples[level], region_tiles=3)
    ds[0]                                            # opens the reader in this process
    clone = pickle.loads(pickle.dumps(ds))
    assert clone._reader is None
    assert torch.equal(clone[0][1], ds[0][1])


def test_region_tiles_work_in_spawned_workers():
    img = _smooth_image(1500, 2000, seed=1)
    mpp0 = 0.226
    reader = _array_factory(img, mpp0)
    g = grid.make_grid(reader.level_dimensions[0], mpp0, np.ones((10, 10), bool), mask_mpp=mpp0 * 200)
    level = slide.pick_level(reader, 0.5)
    ds = tiles.RegionTiles(functools.partial(_array_factory, img, mpp0), g, level,
                           reader.level_downsamples[level], region_tiles=2)
    ds[0]                                            # a reader already open in the parent must not break spawning
    loader = DataLoader(ds, batch_size=2, num_workers=2, collate_fn=tiles.collate_regions,
                        multiprocessing_context="spawn")
    seen = torch.cat([idx for _, idx in loader])
    assert len(g) == 12 and sorted(seen.tolist()) == list(range(len(g)))


def test_fixed_batches_pads_only_the_last_batch():
    chunks = [(torch.full((n, 3, 2, 2), v, dtype=torch.uint8), torch.arange(s, s + n))
              for v, s, n in [(1, 0, 5), (2, 5, 70), (3, 75, 3)]]
    out = list(tiles.fixed_batches(chunks, 64))
    assert [b[0].shape[0] for b in out] == [64, 64]
    assert [b[2] for b in out] == [64, 14]
    assert torch.equal(out[1][1][:14], torch.arange(64, 78))
    assert (out[1][1][14:] == 64).all()          # padding repeats the first element
    assert (out[0][0][:5] == 1).all() and (out[0][0][5:] == 2).all()      # tiles travel with their indices
    assert (out[1][0][:11] == 2).all() and (out[1][0][11:14] == 3).all()


def test_fixed_batches_handles_an_exact_multiple():
    chunks = [(torch.zeros((64, 3, 2, 2), dtype=torch.uint8), torch.arange(64))]
    out = list(tiles.fixed_batches(chunks, 64))
    assert len(out) == 1 and out[0][2] == 64


@pytest.mark.data
def test_region_tiles_match_direct_reads_on_tumor_108(tumor_108):
    r = slide.open_slide(tumor_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    level = slide.pick_level(r, 0.5)
    ds = tiles.RegionTiles(functools.partial(slide.open_slide, tumor_108), g, level, r.level_downsamples[level])
    batch, idx = ds[len(ds) // 2]
    for k in range(min(5, len(idx))):
        _assert_same_tile(batch[k], tiles.read_tile_direct(r, *g.coords0[idx[k]], g.tile_size0, level), f"tile {k}")


class _Recording:
    """A reader that records every read_region call."""

    def __init__(self, reader):
        self.reader, self.calls = reader, []
        self.level_downsamples, self.level_dimensions = reader.level_downsamples, reader.level_dimensions

    def read_region(self, x0, y0, level, w, h):
        self.calls.append((x0, y0, level, w, h))
        return self.reader.read_region(x0, y0, level, w, h)


def test_level_boxes_are_the_boxes_the_items_read_without_a_reader(setup):
    reader, g, level, factory = setup
    rec = _Recording(reader)
    ds = tiles.RegionTiles(lambda: rec, g, level, reader.level_downsamples[level], region_tiles=3)
    boxes = ds.level_boxes()
    assert rec.calls == [] and ds._reader is None                 # no reader opened
    for i in range(len(ds)):
        ds[i]
    f = reader.level_downsamples[level]
    assert rec.calls == [(int(round(lx * f)), int(round(ly * f)), level, w, h) for lx, ly, w, h in boxes]
    spawned = tiles.RegionTiles(factory, g, level, f, region_tiles=3)      # as a spawned worker receives it
    assert pickle.loads(pickle.dumps(spawned)).level_boxes() == boxes


def test_a_single_tile_read_lies_inside_its_regions_box(setup):
    """The Macenko sample reads single tiles with read_tile_direct: inside the region boxes the fetcher fetched."""
    reader, g, level, _ = setup
    ds = tiles.RegionTiles(lambda: reader, g, level, reader.level_downsamples[level], region_tiles=3)
    f = reader.level_downsamples[level]
    for (lx, ly, w, h), idx in zip(ds.level_boxes(), ds.regions, strict=True):
        for j in idx:
            tx, ty, tw, th = tiles._box(*(g.coords0[j] / f), g.tile_size0 / f, g.tile_size0 / f)
            assert lx <= tx and ly <= ty and tx + tw <= lx + w and ty + th <= ly + h
