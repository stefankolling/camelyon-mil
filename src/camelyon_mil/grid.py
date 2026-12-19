"""Tile grid in micrometres, so every tile covers the same tissue area on every scanner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MIN_TISSUE_FRACTION, TILE_UM


@dataclass(frozen=True, eq=False)   # compared by identity: == on the array field would be ambiguous
class TileGrid:
    coords0: np.ndarray   # (N, 2) int64: top-left (x, y) in level-0 pixels
    tile_size0: float     # tile edge in level-0 pixels (= TILE_UM / mpp0)

    def __len__(self) -> int:
        return int(self.coords0.shape[0])


_EPS = 1e-6  # keeps exact boundaries (e.g. 4.0 mask px) from rounding to the next pixel


def make_grid(level0_dims: tuple[int, int], mpp0: float, mask: np.ndarray, mask_mpp: float,
              tile_um: float = TILE_UM, min_fraction: float = MIN_TISSUE_FRACTION) -> TileGrid:
    """Tiles of tile_um × tile_um, laid out in micrometres from the slide's top-left corner."""
    w0, h0 = level0_dims
    tile0 = tile_um / mpp0
    nx, ny = int(w0 * mpp0 / tile_um + _EPS), int(h0 * mpp0 / tile_um + _EPS)
    sat = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def bounds(n: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
        edges = np.arange(n + 1) * (tile_um / mask_mpp)       # tile edges in mask pixels
        lo = np.clip(np.floor(edges[:-1] + _EPS).astype(np.int64), 0, limit)
        hi = np.clip(np.ceil(edges[1:] - _EPS).astype(np.int64), 0, limit)
        return lo, hi

    x_lo, x_hi = bounds(nx, mask.shape[1])
    y_lo, y_hi = bounds(ny, mask.shape[0])
    inside = (sat[np.ix_(y_hi, x_hi)] - sat[np.ix_(y_lo, x_hi)]
              - sat[np.ix_(y_hi, x_lo)] + sat[np.ix_(y_lo, x_lo)])
    area = (y_hi - y_lo)[:, None] * (x_hi - x_lo)[None, :]
    frac = np.where(area > 0, inside / np.maximum(area, 1), 0.0)
    iy, ix = np.nonzero(frac >= min_fraction)
    coords = np.stack([np.round(ix * tile0), np.round(iy * tile0)], axis=1).astype(np.int64)
    return TileGrid(coords.reshape(-1, 2), tile0)
