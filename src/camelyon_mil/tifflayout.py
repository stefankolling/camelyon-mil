"""The layout of a tiled TIFF, as far as the sparse fetch needs it (docs/notes/range-reads.md).

Pure functions on byte layouts, no network: the parse of the pages and of the raw IFD entries (parse_layout,
file_layout), the TIFF page behind each OpenSlide level (map_levels), the tiles a region read decodes (box_tiles),
and how much of each tile a sparse copy holds (covered_bytes, partial_tiles).
"""
from __future__ import annotations

import os
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class SparseLayoutError(RuntimeError):
    """The slide's layout is not one the sparse fetch handles; fetch_sparse falls back to the whole file."""


# TIFF compressions whose decoder refuses an absent (all-zero) tile: JPEG ("Not a JPEG file", tested) and Aperio's
# JPEG 2000 (no codestream marker; not tested here). An uncompressed tile of zeros decodes silently, as black (tested),
# and other codecs may too: a page in any other compression would break the sparse copy's invariant (sparse.py), so
# map_levels refuses it.
ABSENT_TILE_FAILS = frozenset({7, 33003, 33005})


@dataclass(frozen=True, eq=False)   # compared field by field in the tests: it holds arrays
class PageLayout:
    width: int
    height: int
    tiled: bool
    tile_w: int                 # 0 for a page in strips
    tile_h: int
    offsets: np.ndarray         # (n,) int64: TileOffsets, or StripOffsets for a page in strips
    counts: np.ndarray          # (n,) int64: TileByteCounts or StripByteCounts
    compression: int            # the TIFF Compression tag: 7 is JPEG

    @property
    def tiles_across(self) -> int:
        return -(-self.width // self.tile_w) if self.tiled else 0

    @property
    def tiles_down(self) -> int:
        return -(-self.height // self.tile_h) if self.tiled else 0


@dataclass(frozen=True, eq=False)
class TiffLayout:
    size: int
    bigtiff: bool
    pages: tuple[PageLayout, ...]
    meta_ranges: tuple[tuple[int, int], ...]   # (offset, length): the header, each IFD, each out-of-line value


# Bytes per value of each TIFF field type (TIFF 6.0 and BigTIFF). Unknown types are skipped, as libtiff does.
_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}


def _read_exact(fh, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise SparseLayoutError(f"the TIFF ends inside a directory ({len(data)} of {n} bytes)")
    return data


def _ifd_ranges(fh, offset: int, bigtiff: bool, order: str, size: int) -> list[tuple[int, int]]:
    """(offset, length) of one IFD (its entry count, its entries and the next-IFD pointer) and of every value of its
    entries that does not fit inline: more than 8 bytes in a BigTIFF, more than 4 in a classic TIFF. Read from the
    raw entries, so tags that tifffile ignores or interprets differently are included too."""
    count_fmt, count_size, entry_size, inline = ("Q", 8, 20, 8) if bigtiff else ("H", 2, 12, 4)
    fh.seek(offset)
    (n,) = struct.unpack(order + count_fmt, _read_exact(fh, count_size))
    raw = _read_exact(fh, n * entry_size)
    entry = struct.Struct(order + ("HHQQ" if bigtiff else "HHII"))
    out = [(offset, count_size + n * entry_size + inline)]          # the next-IFD pointer has the inline size
    for k in range(n):
        _code, typ, count, value = entry.unpack_from(raw, k * entry_size)
        nbytes = count * _TYPE_SIZES.get(typ, 0)
        if nbytes > inline and value < size:                         # value: the offset of the out-of-line data
            out.append((value, min(nbytes, size - value)))
    return out


def parse_layout(fh, size: int) -> TiffLayout:
    """The layout of a TIFF of `size` bytes, parsed with tifffile from a seekable binary stream. Every error, the
    stream's own included, raises SparseLayoutError: a stream that can fail for reasons other than the file
    (sparse.HttpRangeFile) re-raises its own error instead, and checks that tifffile has not caught one and carried
    on (sparse.remote_layout). Tile data past the end of the file raises SparseLayoutError too."""
    import tifffile

    try:
        with tifffile.TiffFile(fh) as tf:
            bigtiff, order = tf.is_bigtiff, tf.byteorder
            pages, ifds = [], []
            for page in tf.pages:
                pages.append(PageLayout(
                    int(page.imagewidth), int(page.imagelength), bool(page.is_tiled),
                    int(page.tilewidth), int(page.tilelength),
                    np.asarray(page.dataoffsets, np.int64), np.asarray(page.databytecounts, np.int64),
                    int(page.compression)))
                ifds.append(int(page.offset))
        if not pages:
            raise SparseLayoutError("tifffile finds no page in the slide")
        for k, p in enumerate(pages):
            if len(p.offsets) != len(p.counts) or np.any(p.offsets + p.counts > size):
                raise SparseLayoutError(f"page {k}: its data offsets do not fit a file of {size} bytes")
        meta = [(0, 16 if bigtiff else 8)]
        for off in ifds:
            meta += _ifd_ranges(fh, off, bigtiff, order, size)
    except SparseLayoutError:
        raise
    except Exception as e:
        raise SparseLayoutError(f"tifffile cannot parse the slide: {e!r}") from e
    return TiffLayout(size, bigtiff, tuple(pages), tuple(meta))


def file_layout(path: Path | str) -> TiffLayout:
    """The layout of a local TIFF, parsed exactly as sparse.remote_layout parses a remote one."""
    with open(path, "rb") as fh:
        return parse_layout(fh, os.fstat(fh.fileno()).st_size)


def _match_levels(level_dims, tiled: list[PageLayout], vendor: str) -> list[PageLayout]:
    out = []
    for k, (w, h) in enumerate(level_dims):
        cands = [p for p in tiled if (p.width, p.height) == (w, h)]
        if not cands and vendor == "philips":
            cands = [p for p in tiled if p.width >= w and p.height >= h
                     and p.tiles_across == -(-w // p.tile_w) and p.tiles_down == -(-h // p.tile_h)]
        if len(cands) != 1:
            raise SparseLayoutError(f"OpenSlide level {k} ({w} × {h} px) matches {len(cands)} tiled TIFF pages, "
                                    "not exactly one")
        out.append(cands[0])
    return out


def _order_rule_failure(level_dims, tiled: list[PageLayout]) -> str:
    """Why the tiled pages in file order are not the levels in order; "" when they are.

    The rule compares sizes only (within one tile on each axis), not tile counts with the level's grid: it maps by file
    order, and a page's tile count follows from its own size and tile size. That is acceptable because the size check
    here bounds the page to the level's size within less than one tile, and map_levels' own check (tile offsets equal
    the page's tiles_across × tiles_down) and the size/order agreement check cover the rest."""
    if len(tiled) != len(level_dims):
        return f"{len(tiled)} tiled pages for {len(level_dims)} levels"
    for k, ((w, h), p) in enumerate(zip(level_dims, tiled, strict=True)):
        if not (abs(p.width - w) < p.tile_w and abs(p.height - h) < p.tile_h):
            return f"level {k} ({w} × {h} px) is not within one tile of page {p.width} × {p.height}"
    return ""


def map_levels(level_dims, layout: TiffLayout, vendor: str) -> list[PageLayout]:
    """The TIFF page behind each OpenSlide level: the tiled page of exactly the level's size. A Philips slide
    (vendor "philips") stores its levels padded to whole tiles, and OpenSlide clips the padding: there the page may
    be larger, by less than one tile, with the same tile counts. Anything but exactly one candidate page per level
    raises SparseLayoutError, and so does a level's page in a compression that might decode an absent tile silently
    (ABSENT_TILE_FAILS).

    For Philips the order rule is also computed, whatever the size match did: the k-th tiled page is the k-th level,
    provided there are exactly as many tiled pages as levels and every page is within less than one tile of its level
    on both axes (so a page may also be a little smaller, e.g. 64 px shorter). That is right because OpenSlide's
    philips driver takes the tiled directories in file order as its levels and sets each level's size from level 0
    and the level's downsample, which cuts off the padding. When the size match succeeds and the order rule applies
    too, the two must agree, else SparseLayoutError names both mappings. When the size match fails or is ambiguous
    (two pages of a level's size), the order rule decides, if it applies. A tile outside a page's grid does not
    exist and OpenSlide's simple grid reads it as empty; box_tiles clips to the page's grid, so a sparse copy
    decodes what the whole file decodes. A generic TIFF has no fallback."""
    tiled = [p for p in layout.pages if p.tiled]
    by_size: list[PageLayout] | None = None
    size_error: SparseLayoutError | None = None
    try:
        by_size = _match_levels(level_dims, tiled, vendor)
    except SparseLayoutError as e:
        if vendor != "philips":
            raise
        size_error = e
    out = by_size
    if vendor == "philips":
        reason = _order_rule_failure(level_dims, tiled)
        if by_size is None:
            if reason:
                raise SparseLayoutError(f"{size_error}; order rule: {reason}") from None
            out = list(tiled)
        elif not reason:
            index = {id(p): i for i, p in enumerate(tiled)}
            if [id(p) for p in by_size] != [id(p) for p in tiled]:
                raise SparseLayoutError(
                    "the size match and the order rule disagree: by size, levels map to tiled pages "
                    f"{[index[id(p)] for p in by_size]}; by file order, to {list(range(len(tiled)))}")
    assert out is not None
    if len({id(p) for p in out}) != len(out):
        raise SparseLayoutError("two OpenSlide levels map to the same TIFF page")
    for k, p in enumerate(out):
        if len(p.offsets) != p.tiles_across * p.tiles_down:
            raise SparseLayoutError(f"level {k}: {len(p.offsets)} tile offsets for a grid of "
                                    f"{p.tiles_across} × {p.tiles_down} tiles")
        if p.compression not in ABSENT_TILE_FAILS:
            raise SparseLayoutError(f"level {k}: TIFF compression {p.compression}, not JPEG or JPEG 2000: an "
                                    "absent tile might decode without an error")
    return out


def page_ranges(page: PageLayout) -> list[tuple[int, int]]:
    """(offset, length) of every tile of the page that has data."""
    return [(int(o), int(n)) for o, n in zip(page.offsets, page.counts, strict=True) if n > 0]


def box_tiles(boxes: Iterable[tuple[int, int, int, int]], page: PageLayout) -> list[tuple[int, int]]:
    """(offset, length) of every tile of `page` that OpenSlide may decode to read the integer level boxes
    (lx, ly, w, h), or any read whose box lies inside one of them (the Macenko sample's single tiles).

    OpenSlide gets a level-0 origin, round(lx · ds), and maps it back to x = round(lx · ds) / ds, which may lie up to
    0.5 px from lx when the downsample ds is not an integer; it then decodes tile columns floor(x / tw) to
    ceil((x + w) / tw) - 1 (openslide-grid.c, compute_region). One pixel of slack on each side covers that. Tiles
    outside the page's tile grid do not exist and are clipped; tiles of zero bytes (sparse) need no fetch."""
    tw, th, nx, ny = page.tile_w, page.tile_h, page.tiles_across, page.tiles_down
    need: set[int] = set()
    for lx, ly, w, h in boxes:
        c0, c1 = max((lx - 1) // tw, 0), min(-(-(lx + w + 1) // tw), nx)
        r0, r1 = max((ly - 1) // th, 0), min(-(-(ly + h + 1) // th), ny)
        need.update(r * nx + c for r in range(r0, r1) for c in range(c0, c1))
    return [(int(page.offsets[i]), int(page.counts[i])) for i in sorted(need) if page.counts[i] > 0]


def covered_bytes(page: PageLayout, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    """(n,) int64: how many bytes of each tile (or strip) of the page lie in `spans`, the fetched bytes as sorted,
    disjoint half-open intervals [a, b) (sparse.Intervals.spans)."""
    if not spans:
        return np.zeros(len(page.offsets), np.int64)
    starts, ends = (np.asarray(v, np.int64) for v in zip(*spans, strict=True))
    before = np.concatenate([[0], np.cumsum(ends - starts)])       # bytes in the spans before span k

    def below(x: np.ndarray) -> np.ndarray:                         # fetched bytes in [0, x)
        k = np.searchsorted(starts, x, side="right") - 1            # the last span that starts at or before x
        kk = np.maximum(k, 0)
        return np.where(k < 0, 0, before[kk] + np.minimum(x, ends[kk]) - starts[kk])

    return below(page.offsets + page.counts) - below(page.offsets)


def partial_tiles(page: PageLayout, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    """The indices of the page's tiles that `spans` hold in part: neither all of their bytes nor none. OpenSlide
    decodes such a tile without an error, with wrong pixels, so a sparse copy must not keep one."""
    got = covered_bytes(page, spans)
    return np.flatnonzero((got > 0) & (got < page.counts))
