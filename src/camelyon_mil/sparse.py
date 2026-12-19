"""Sparse range fetch: a local copy of a slide that holds only the bytes extraction reads (docs/notes/range-reads.md).

The local file has the slide's full logical size, and every fetched byte sits at its original offset; everything
else is a hole, which APFS does not store. OpenSlide therefore decodes exactly the same JPEG tiles as from the whole
file, and extract_slide reads the copy as if it were the whole file. What is fetched:
1. the TIFF metadata: the header, every IFD and every tag value stored outside its IFD entry;
2. every tile of the tissue-mask level and of every coarser level (whole pages: they are small);
3. at the extraction level, the tiles that extraction's region reads touch (plan_slide, then RegionTiles).

Every range goes through fetch._fetch_range, so an outage is ridden out exactly as in a whole download, and carries
If-Match with the ETag of the HEAD, so the object cannot change between ranges. A tile that was not fetched reads as
zeros, which OpenSlide refuses ("Not a JPEG file"): a planning mistake fails a slide loudly, never silently.
"""
from __future__ import annotations

import bisect
import concurrent.futures
import contextlib
import io
import json
import logging
import os
import struct
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import fetch, slide
from .config import REGION_TILES
from .extract import NoTissueError, ResolutionError, plan_slide
from .fetch import NetPolicy
from .tiles import RegionTiles
from .tissue import MAX_MASK_LEVEL_PX, MaskLevelError, mask_level

log = logging.getLogger(__name__)

KIB = 1 << 10
MIB = 1 << 20
SIDECAR_SUFFIX = ".fetch.json"
_BLOCK = MIB                  # HttpRangeFile fetches aligned blocks of this size
_CHUNK = MIB                  # read size per block of a response (the stop latency, see fetch.download)

# OpenSlide drivers whose levels are tiled TIFF pages read through a simple tile grid, so that the tiles a region
# read decodes follow from the page's tile size alone (openslide-grid.c, compute_region).
_SIMPLE_GRID_VENDORS = frozenset({"generic-tiff", "philips"})

# Refusals that extract_slide makes from the slide's own properties. The fetcher stops early on them and hands the
# copy over: extract_slide then raises the same error, recorded at stage "extract". Raising them here would count
# as download failures, and a few blank slides in a row would trip the runner's breaker.
_SLIDE_REFUSALS = (NoTissueError, ResolutionError, MaskLevelError)


class SparseLayoutError(RuntimeError):
    """The slide's layout is not one the sparse fetch handles; fetch_sparse falls back to the whole file."""


def coalesce(ranges: Iterable[tuple[int, int]], max_gap: int = 64 * KIB,
             max_run: int = 8 * MIB) -> list[tuple[int, int]]:
    """(offset, length) pairs, in any order, possibly duplicated or overlapping → sorted, disjoint, inclusive
    (start, end) ranges that cover every input byte. Neighbours at most max_gap bytes apart are merged (the gap is
    fetched too); runs longer than max_run are split, for retry granularity and parallelism. Zero lengths are
    dropped."""
    spans = sorted((int(a), int(a) + int(n)) for a, n in ranges if n > 0)
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= max_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        while b - a > max_run:
            out.append((a, a + max_run - 1))
            a += max_run
        out.append((a, b - 1))
    return out


class Intervals:
    """The fetched bytes: sorted, disjoint half-open intervals [a, b). Thread-safe."""

    def __init__(self) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._lock = threading.Lock()

    def add(self, a: int, b: int) -> None:
        """Record [a, b) as fetched."""
        if b <= a:
            return
        with self._lock:
            i = bisect.bisect_left(self._ends, a)        # the first interval that ends at or after a
            j = bisect.bisect_right(self._starts, b)     # past the last interval that starts at or before b
            if i < j:                                    # intervals i..j-1 overlap or touch [a, b): merge them
                a, b = min(a, self._starts[i]), max(b, self._ends[j - 1])
            self._starts[i:j] = [a]
            self._ends[i:j] = [b]

    def missing(self, ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        """The parts of the inclusive (start, end) ranges not fetched yet, as inclusive (start, end) ranges."""
        out = []
        with self._lock:
            for s, e in ranges:
                pos, stop = s, e + 1
                k = bisect.bisect_right(self._ends, pos)  # the first interval that ends after pos
                while pos < stop:
                    if k < len(self._starts) and self._starts[k] <= pos:
                        pos = self._ends[k]               # inside interval k: skip it
                        k += 1
                        continue
                    end = min(self._starts[k] if k < len(self._starts) else stop, stop)
                    out.append((pos, end - 1))
                    pos = end
        return out

    def spans(self) -> list[tuple[int, int]]:
        """The fetched intervals [a, b), in order."""
        with self._lock:
            return list(zip(self._starts, self._ends, strict=True))

    def total(self) -> int:
        return sum(b - a for a, b in self.spans())


class RemoteFile:
    """The object at url, fetched range by range into `part` (an existing file of the object's size), each byte at
    most once. Every range goes through fetch._fetch_range, with If-Match on etag when there is one."""

    def __init__(self, url: str, part: Path, size: int, *, etag: str | None = None, policy: NetPolicy | None = None,
                 cancel: threading.Event | None = None, chunk: int = _CHUNK):
        self.url, self.part, self.size, self.etag, self.chunk = url, Path(part), size, etag, chunk
        self.policy = policy or NetPolicy()
        self.failed = threading.Event()             # stops sibling ranges when one fails
        self.stops = (self.failed,) if cancel is None else (self.failed, cancel)
        self.headers = {"If-Match": etag} if etag else None
        self.fetched = Intervals()
        self.n_requests = 0                         # ranges fetched (a retry within a range is not counted)
        self._lock = threading.Lock()

    @property
    def bytes_fetched(self) -> int:
        return self.fetched.total()

    def _get(self, start: int, end: int) -> None:
        fetch._fetch_range(self.url, self.part, start, end, self.policy, self.chunk, self.stops, self.headers)
        self.fetched.add(start, end + 1)
        with self._lock:
            self.n_requests += 1

    def ensure(self, ranges: Iterable[tuple[int, int]], n_streams: int = 1) -> None:
        """Fetch what is missing of the inclusive (start, end) ranges, in up to n_streams parallel requests.
        A range that fails for good stops its siblings, as in fetch.download."""
        todo = self.fetched.missing(ranges)
        if n_streams <= 1 or len(todo) <= 1:
            for s, e in todo:
                self._get(s, e)
            return
        with ThreadPoolExecutor(max_workers=min(n_streams, len(todo))) as ex:
            futures = [ex.submit(self._get, s, e) for s, e in todo]
            try:
                done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_EXCEPTION)
            except BaseException:                  # e.g. Ctrl-C in the waiting thread
                self.failed.set()
                raise
            errors = [e for fut in futures if fut in done and (e := fut.exception()) is not None]
            if errors:
                self.failed.set()                  # the executor then waits for the siblings to stop
                raise errors[0]


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable stream over a RemoteFile, so that tifffile can parse the IFDs remotely. A read first
    fetches the aligned blocks it touches that are not fetched yet, then reads the bytes back from the sparse file.

    tifffile may catch an exception raised inside a read and carry on: the first one is kept in `error`, and
    remote_layout re-raises it."""

    def __init__(self, remote: RemoteFile, block: int | None = None):
        self._fd: int | None = None
        super().__init__()
        self.remote, self.block = remote, block or _BLOCK
        self.error: BaseException | None = None
        self._pos = 0
        self._fd = os.open(remote.part, os.O_RDONLY)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.remote.size}[whence]
        if base + offset < 0:
            raise ValueError(f"negative seek position {base + offset}")
        self._pos = base + offset
        return self._pos

    def readinto(self, b) -> int:
        view = memoryview(b).cast("B")
        n = min(len(view), self.remote.size - self._pos)
        if n <= 0:
            return 0
        first = self._pos // self.block * self.block
        last = min(self.remote.size, -(-(self._pos + n) // self.block) * self.block) - 1
        try:
            self.remote.ensure([(first, last)])
        except BaseException as e:
            if self.error is None:
                self.error = e
            raise
        data = os.pread(self._fd, n, self._pos)
        view[:len(data)] = data
        self._pos += len(data)
        return len(data)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        super().close()


@dataclass(frozen=True, eq=False)   # compared field by field in the tests: it holds arrays
class PageLayout:
    width: int
    height: int
    tiled: bool
    tile_w: int                 # 0 for a page in strips
    tile_h: int
    offsets: np.ndarray         # (n,) int64: TileOffsets, or StripOffsets for a page in strips
    counts: np.ndarray          # (n,) int64: TileByteCounts or StripByteCounts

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


def _parse_layout(fh, size: int) -> TiffLayout:
    """The layout of a TIFF, parsed with tifffile from a seekable binary stream (a file, or an HttpRangeFile)."""
    import tifffile

    try:
        with tifffile.TiffFile(fh) as tf:
            bigtiff, order = tf.is_bigtiff, tf.byteorder
            pages, ifds = [], []
            for page in tf.pages:
                pages.append(PageLayout(
                    int(page.imagewidth), int(page.imagelength), bool(page.is_tiled),
                    int(page.tilewidth), int(page.tilelength),
                    np.asarray(page.dataoffsets, np.int64), np.asarray(page.databytecounts, np.int64)))
                ifds.append(int(page.offset))
        if not pages:
            raise SparseLayoutError("tifffile finds no page in the slide")
        meta = [(0, 16 if bigtiff else 8)]
        for off in ifds:
            meta += _ifd_ranges(fh, off, bigtiff, order, size)
    except Exception as e:
        if getattr(fh, "error", None) is not None:   # the network, not the file: not a layout problem
            raise fh.error from None
        if isinstance(e, SparseLayoutError):
            raise
        raise SparseLayoutError(f"tifffile cannot parse the slide: {e!r}") from e
    if getattr(fh, "error", None) is not None:       # swallowed by tifffile: the parse may be incomplete
        raise fh.error
    return TiffLayout(size, bigtiff, tuple(pages), tuple(meta))


def remote_layout(remote: RemoteFile) -> TiffLayout:
    """The layout of the remote TIFF, parsed with tifffile over an HttpRangeFile: fetches the blocks the parse reads.
    Raises SparseLayoutError if it is not a TIFF tifffile can parse; network errors propagate unchanged."""
    with HttpRangeFile(remote) as fh:
        return _parse_layout(fh, remote.size)


def file_layout(path: Path | str) -> TiffLayout:
    """The layout of a local TIFF, parsed exactly as remote_layout parses a remote one."""
    with open(path, "rb") as fh:
        return _parse_layout(fh, os.fstat(fh.fileno()).st_size)


def _map_levels(level_dims, layout: TiffLayout, vendor: str) -> list[PageLayout]:
    """The TIFF page behind each OpenSlide level: the tiled page of exactly the level's size. A Philips slide
    (vendor "philips") stores its levels padded to whole tiles, and OpenSlide clips the padding: there the page may
    be larger, by less than one tile. Anything but exactly one candidate page per level raises SparseLayoutError."""
    tiled = [p for p in layout.pages if p.tiled]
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
    if len({id(p) for p in out}) != len(out):
        raise SparseLayoutError("two OpenSlide levels map to the same TIFF page")
    for k, p in enumerate(out):
        if len(p.offsets) != p.tiles_across * p.tiles_down or len(p.counts) != len(p.offsets):
            raise SparseLayoutError(f"level {k}: {len(p.offsets)} tile offsets for a grid of "
                                    f"{p.tiles_across} × {p.tiles_down} tiles")
    return out


def _page_ranges(page: PageLayout) -> list[tuple[int, int]]:
    return [(int(o), int(n)) for o, n in zip(page.offsets, page.counts, strict=True) if n > 0]


def _box_tiles(boxes: Iterable[tuple[int, int, int, int]], page: PageLayout) -> list[tuple[int, int]]:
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


def _no_reader():
    raise RuntimeError("RegionTiles.level_boxes needs no reader")


def _open(part: Path) -> slide.OpenSlideReader | None:
    """OpenSlide on the sparse copy; None if the slide has no usable µm/px, which extract_slide refuses from the
    metadata alone. A file OpenSlide cannot open raises SparseLayoutError: the whole file decides."""
    import openslide

    try:
        return slide.open_slide(part)
    except ValueError:
        return None
    except openslide.OpenSlideError as e:
        raise SparseLayoutError(f"OpenSlide cannot open the slide from its metadata: {e}") from e


def _fill(remote: RemoteFile, region_tiles: int, allow_upsampling: bool, n_streams: int, max_gap: int) -> None:
    """Steps d–h of fetch_sparse: fetch into remote.part what extraction reads. Closes every reader it opens."""
    layout = remote_layout(remote)
    remote.ensure(coalesce(layout.meta_ranges, max_gap), n_streams)

    if (reader := _open(remote.part)) is None:
        return
    with contextlib.closing(reader):
        vendor = reader.metadata().get("vendor", "")
        if vendor not in _SIMPLE_GRID_VENDORS:
            raise SparseLayoutError(f"OpenSlide reads the slide as {vendor!r}, not one of "
                                    f"{sorted(_SIMPLE_GRID_VENDORS)}")
        pages = _map_levels(reader.level_dimensions, layout, vendor)
        ml = mask_level(reader)
        w, h = reader.level_dimensions[ml]
        if w * h <= MAX_MASK_LEVEL_PX:            # else plan_slide refuses the slide below, without these pages
            whole = [r for p in pages[ml:] for r in _page_ranges(p)]
            remote.ensure(coalesce(whole, max_gap), n_streams)

    if (reader := _open(remote.part)) is None:                       # anew: now with the coarse levels
        return
    with contextlib.closing(reader):
        try:
            plan = plan_slide(reader, allow_upsampling)
        except _SLIDE_REFUSALS:
            return
        ds = reader.level_downsamples[plan.level]
    boxes = RegionTiles(_no_reader, plan.grid, plan.level, ds, region_tiles).level_boxes()
    remote.ensure(coalesce(_box_tiles(boxes, pages[plan.level]), max_gap), n_streams)


def sidecar_path(dest: Path) -> Path:
    """`<slide>.fetch.json`: how the local slide was fetched. Deleted together with the slide."""
    return dest.with_name(dest.name + SIDECAR_SUFFIX)


def read_sidecar(dest: Path) -> dict:
    """The sidecar of dest, or {} if there is none or it cannot be read."""
    try:
        info = json.loads(sidecar_path(dest).read_text())
    except (OSError, ValueError):
        return {}
    return info if isinstance(info, dict) else {}


def _write_sidecar(dest: Path, info: dict) -> None:
    side = sidecar_path(dest)
    tmp = side.with_name(side.name + ".tmp")
    try:
        tmp.write_text(json.dumps(info))
        os.replace(tmp, side)
    finally:
        tmp.unlink(missing_ok=True)


# Sidecar field -> HDF5 attr, for the fields that are present (runner.extract_job adds them to the attrs).
_SIDECAR_ATTRS = {"fetch": "fetch", "md5_verified": "md5_verified", "bytes_fetched": "bytes_fetched",
                  "etag": "etag", "fallback_reason": "fallback_reason", "fraction": "fetch_fraction"}


def fetch_attrs(dest: Path) -> dict:
    """The HDF5 attrs that record how the local slide dest was fetched. Without a sidecar the slide came from
    fetch.download (`cm extract --fetch whole`), which verified its MD5."""
    info = read_sidecar(dest)
    if not info:
        return {"fetch": "whole", "md5_verified": True}
    return {attr: info[key] for key, attr in _SIDECAR_ATTRS.items() if key in info}


def fetch_sparse(url: str, dest: Path, *, expected_md5: str | None = None, expected_size: int | None = None,
                 cancel: threading.Event | None = None, region_tiles: int = REGION_TILES,
                 allow_upsampling: bool = False, n_streams: int = 8, max_gap: int = 64 * KIB,
                 policy: NetPolicy | None = None) -> Path:
    """Fetch into dest a sparse copy of the slide at url: the bytes that extract_slide reads, at their offsets.

    Called like fetch.download (Prefetcher's download_fn). region_tiles and allow_upsampling must be the values
    extraction uses. Writes the sidecar (sidecar_path) after dest. Falls back to fetch.download (whole file, MD5
    checked) on a SparseLayoutError. A slide that extract_slide refuses from its own properties (no tissue, the
    resolution, no coarse level) is handed over with what was fetched so far, so that extract_slide raises the
    error, at stage "extract". Never writes into an existing dest, never fetches a byte twice, and leaves no
    `.part` behind. Stop latency after `cancel`: as fetch.download."""
    dest = Path(dest)
    policy = policy or NetPolicy()
    if dest.exists():
        info = read_sidecar(dest)
        if info.get("fetch") == "range":
            size = dest.stat().st_size
            if (info.get("size") == size and (expected_size is None or size == expected_size)
                    and info.get("region_tiles") == region_tiles
                    and info.get("allow_upsampling", False) == allow_upsampling):
                return dest                     # a sparse copy is renamed into place only once complete
            # a sparse copy planned otherwise: never mistaken for the whole file
        elif expected_md5 is None or fetch.md5_file(dest) == expected_md5.lower():
            _write_sidecar(dest, {"fetch": "whole", "md5_verified": expected_md5 is not None})
            return dest                         # the whole file, e.g. the kept tumor_108
        dest.unlink()
    sidecar_path(dest).unlink(missing_ok=True)
    if cancel is not None and cancel.is_set():
        raise fetch.DownloadCancelled(dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, etag = fetch._head(url, policy, () if cancel is None else (cancel,))
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{dest.name}: the server has {size} bytes, the manifest {expected_size}")
    part = dest.with_name(dest.name + ".part")
    try:
        with fetch._local(part, "create"), open(part, "wb") as f:
            f.truncate(size)
        remote = RemoteFile(url, part, size, etag=etag, policy=policy, cancel=cancel)
        try:
            _fill(remote, region_tiles, allow_upsampling, n_streams, max_gap)
        except SparseLayoutError as e:
            part.unlink(missing_ok=True)
            log.warning("%s: %s; downloading the whole file instead", dest.name, e)
            fetch.download(url, dest, expected_md5=expected_md5, expected_size=expected_size, cancel=cancel,
                           policy=policy)
            _write_sidecar(dest, {"fetch": "whole", "md5_verified": expected_md5 is not None,
                                  "fallback_reason": str(e)})
            return dest
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    fraction = remote.bytes_fetched / size if size else 0.0
    _write_sidecar(dest, {"fetch": "range", "size": size, "etag": etag, "bytes_fetched": remote.bytes_fetched,
                          "n_requests": remote.n_requests, "fraction": fraction, "region_tiles": region_tiles,
                          "allow_upsampling": allow_upsampling, "md5_verified": False})
    log.info("%s: fetched %.1f%% of %.2f GB in %d ranges", dest.name, 100 * fraction, size / 1e9, remote.n_requests)
    return dest
