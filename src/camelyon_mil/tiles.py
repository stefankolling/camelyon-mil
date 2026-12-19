"""Read tiles efficiently: one large region per read, cut into 112 µm tiles and resized to 224 px.

Benchmark 2026-12-19: reading 8 × 8-tile regions was 2.5× faster than reading single tiles,
because each 512 px JPEG block of the file is decoded once instead of up to four times."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import REGION_TILES, TILE_PX
from .grid import TileGrid
from .slide import SlideReader

_MARGIN = 2  # level px of context on each side, so the resampling filter never runs off the image


def _box(x0f: float, y0f: float, w_l: float, h_l: float) -> tuple[int, int, int, int]:
    """The integer level-L box (lx, ly, w, h) that _read_box reads for a box in level-L float coordinates:
    _MARGIN px on each side, floored and ceiled to whole pixels, clamped at 0."""
    lx = max(math.floor(x0f) - _MARGIN, 0)
    ly = max(math.floor(y0f) - _MARGIN, 0)
    return lx, ly, math.ceil(x0f + w_l) + _MARGIN - lx, math.ceil(y0f + h_l) + _MARGIN - ly


def _read_box(reader: SlideReader, level: int, x0f: float, y0f: float, w_l: float, h_l: float):
    """Read level-L pixels covering a box given in level-L float coordinates.
    Returns the image and the box origin's offset inside it."""
    ds = reader.level_downsamples[level]
    lx, ly, w, h = _box(x0f, y0f, w_l, h_l)
    img = reader.read_region(int(round(lx * ds)), int(round(ly * ds)), level, w, h)
    return img, (x0f - lx, y0f - ly)


def _resize(img: Image.Image, ox: float, oy: float, t: float, tile_px: int) -> np.ndarray:
    return np.asarray(img.resize((tile_px, tile_px), Image.BILINEAR, box=(ox, oy, ox + t, oy + t)))


def read_tile_direct(reader: SlideReader, x0: float, y0: float, tile0: float, level: int,
                     tile_px: int = TILE_PX) -> np.ndarray:
    """Reference path for a single tile (slow; used by tests and for small samples)."""
    ds = reader.level_downsamples[level]
    t = tile0 / ds
    img, (ox, oy) = _read_box(reader, level, x0 / ds, y0 / ds, t, t)
    return _resize(Image.fromarray(img), ox, oy, t, tile_px)


class _Region(NamedTuple):
    """One region of RegionTiles: its tile indices, their level-L coordinates (N, 2), the tile edge in level-L px,
    and the float box (x, y, w, h) that covers all its tiles."""
    idx: np.ndarray
    c: np.ndarray
    t: float
    x: float
    y: float
    w: float
    h: float


class RegionTiles(Dataset):
    """Each item is one region of up to region_tiles × region_tiles grid tiles, read in one go."""

    def __init__(self, reader_factory: Callable[[], SlideReader], grid: TileGrid, level: int, ds: float,
                 region_tiles: int = REGION_TILES, tile_px: int = TILE_PX):
        self.factory = reader_factory
        self.grid = grid
        self.level = level
        self.ds = ds
        self.tile_px = tile_px
        span = region_tiles * grid.tile_size0
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, (x, y) in enumerate(grid.coords0):
            groups[(int(x // span), int(y // span))].append(i)
        ordered = sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        self.regions = [np.asarray(v, np.int64) for _, v in ordered]
        self._reader: SlideReader | None = None

    def __len__(self) -> int:
        return len(self.regions)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_reader"] = None      # an open slide handle cannot cross into a worker; each worker opens its own
        return state

    def _region_geometry(self, i: int) -> _Region:
        idx = self.regions[i]
        c = self.grid.coords0[idx].astype(np.float64) / self.ds      # level-L coordinates
        t = self.grid.tile_size0 / self.ds
        x_min, y_min = c[:, 0].min(), c[:, 1].min()
        return _Region(idx, c, t, x_min, y_min, c[:, 0].max() - x_min + t, c[:, 1].max() - y_min + t)

    def level_boxes(self) -> list[tuple[int, int, int, int]]:
        """The integer level-L box (lx, ly, w, h) that __getitem__ reads for each region, in item order.
        Uses no reader: the sparse fetcher (sparse.py) calls it to decide which tiles to fetch."""
        boxes = []
        for i in range(len(self)):
            g = self._region_geometry(i)
            boxes.append(_box(g.x, g.y, g.w, g.h))
        return boxes

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._reader is None:
            self._reader = self.factory()
        g = self._region_geometry(i)
        img, (ox, oy) = _read_box(self._reader, self.level, g.x, g.y, g.w, g.h)
        pil = Image.fromarray(img)
        out = np.empty((len(g.idx), 3, self.tile_px, self.tile_px), np.uint8)
        for k, (x, y) in enumerate(g.c):
            out[k] = _resize(pil, x - g.x + ox, y - g.y + oy, g.t, self.tile_px).transpose(2, 0, 1)
        return torch.from_numpy(out), torch.from_numpy(g.idx)


def collate_regions(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    tiles, idx = zip(*batch, strict=True)
    return torch.cat(tiles), torch.cat(idx)


def fixed_batches(chunks: Iterable[tuple[torch.Tensor, torch.Tensor]],
                  batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, int]]:
    """Re-batch into a fixed size; the last batch is padded, and n_valid says how many are real."""
    buf_t: list[torch.Tensor] = []
    buf_i: list[torch.Tensor] = []
    n = 0
    for t, i in chunks:
        buf_t.append(t)
        buf_i.append(i)
        n += len(i)
        while n >= batch_size:
            all_t, all_i = torch.cat(buf_t), torch.cat(buf_i)
            yield all_t[:batch_size], all_i[:batch_size], batch_size
            buf_t, buf_i = [all_t[batch_size:]], [all_i[batch_size:]]
            n -= batch_size
    if n:
        all_t, all_i = torch.cat(buf_t), torch.cat(buf_i)
        pad = batch_size - n
        yield (torch.cat([all_t, all_t[:1].expand(pad, *all_t.shape[1:])]),
               torch.cat([all_i, all_i[:1].expand(pad)]), n)
