"""Sparse range fetch: a local copy of a slide that holds only the bytes extraction reads (docs/notes/range-reads.md).

The local file has the slide's full logical size, and every fetched byte sits at its original offset; everything
else is a hole, which APFS does not store. OpenSlide therefore decodes exactly the same JPEG tiles as from the whole
file, and extract_slide reads the copy as if it were the whole file. What is fetched:
1. the TIFF metadata: the header, every IFD and every tag value stored outside its IFD entry;
2. every tile of the tissue-mask level and of every coarser level (whole pages: they are small);
3. at the extraction level, the tiles that extraction's region reads touch (plan_slide, then RegionTiles);
4. the rest of every tile, on any tiled page, that 1–3 left partly fetched.

Every range goes through fetch._fetch_range, so an outage is ridden out exactly as in a whole download, and carries
If-Match with the ETag of the HEAD, so the object cannot change between ranges.

The invariant: in the finished copy, every tile of every tiled page is either complete (all its bytes, as on the
server) or entirely absent (all zeros). The 1 MiB metadata blocks cut through tiles at their edges, and a partly
present tile decodes without an error, with wrong pixels: hence step 4 (_complete_tiles).
An absent tile is not a JPEG stream, and OpenSlide refuses to decode it ("Not a JPEG file"): a read the planning
missed fails the slide loudly, never silently. That needs every level in JPEG (or JPEG 2000): a slide with a level in
another compression falls back to the whole file (tifflayout.map_levels). The layout code is in tifflayout.py.
"""
from __future__ import annotations

import bisect
import concurrent.futures
import contextlib
import errno
import fcntl
import io
import json
import logging
import os
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import fetch, slide
from .config import MASK_METHOD, REGION_TILES
from .extract import ExtractOptions, NoTissueError, ResolutionError, plan_slide
from .fetch import NetPolicy
from .tifflayout import (
    SparseLayoutError,
    TiffLayout,
    box_tiles,
    map_levels,
    page_ranges,
    parse_layout,
    partial_tiles,
)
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


class FetchPlanMismatch(ValueError):
    """The sparse copy was planned for other extraction options than the job's (sparse.fetch_attrs)."""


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
        fetch._fetch_range(self.url, self.part, start, end, self.policy, self.chunk, self.stops, self.headers,
                           size=self.size)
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


def remote_layout(remote: RemoteFile) -> TiffLayout:
    """The layout of the remote TIFF, parsed with tifffile over an HttpRangeFile: fetches the blocks the parse reads.
    Raises SparseLayoutError if it is not a TIFF tifffile can parse. A fetch error comes out unchanged, also when
    tifffile caught it and carried on: tifffile 2026.12 catches an OSError (NetworkUnavailable, HTTPError) while it
    walks the IFD chain, logs "invalid offset to page N" and ends the chain there, with pages missing."""
    with HttpRangeFile(remote) as fh:
        try:
            layout = parse_layout(fh, remote.size)
        except SparseLayoutError:
            if fh.error is not None:               # the network, not the file: not a layout problem
                raise fh.error from None
            raise
        if fh.error is not None:                   # caught by tifffile: the layout may lack pages
            raise fh.error
        return layout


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


def _fetch_planned(remote: RemoteFile, layout: TiffLayout, region_tiles: int, allow_upsampling: bool,
                   n_streams: int, max_gap: int) -> None:
    """Steps e–g of fetch_sparse: the mask level and every coarser level whole, then the extraction-level tiles of
    the region reads. Returns early on a slide extract_slide refuses. Closes every reader it opens."""
    import openslide

    if (reader := _open(remote.part)) is None:
        return
    with contextlib.closing(reader):
        vendor = reader.metadata().get("vendor", "")
        if vendor not in _SIMPLE_GRID_VENDORS:
            raise SparseLayoutError(f"OpenSlide reads the slide as {vendor!r}, not one of "
                                    f"{sorted(_SIMPLE_GRID_VENDORS)}")
        pages = map_levels(reader.level_dimensions, layout, vendor)
        ml = mask_level(reader)
        w, h = reader.level_dimensions[ml]
        if w * h <= MAX_MASK_LEVEL_PX:            # else plan_slide refuses the slide below, without these pages
            whole = [r for p in pages[ml:] for r in page_ranges(p)]
            remote.ensure(coalesce(whole, max_gap), n_streams)

    if (reader := _open(remote.part)) is None:                       # anew: now with the coarse levels
        return
    with contextlib.closing(reader):
        try:
            plan = plan_slide(reader, allow_upsampling)
        except _SLIDE_REFUSALS:
            return
        except openslide.OpenSlideError as e:     # e.g. a coarse tile it cannot decode: the whole file decides
            raise SparseLayoutError(f"OpenSlide cannot plan the slide from the fetched bytes: {e}") from e
        ds = reader.level_downsamples[plan.level]
    boxes = RegionTiles(_no_reader, plan.grid, plan.level, ds, region_tiles).level_boxes()
    remote.ensure(coalesce(box_tiles(boxes, pages[plan.level]), max_gap), n_streams)


def _complete_tiles(remote: RemoteFile, layout: TiffLayout, n_streams: int) -> list[int]:
    """Step h of fetch_sparse: fetch the rest of every tile, on every tiled page, that the copy holds in part
    (tifflayout.partial_tiles), so that each tile is complete or entirely absent. Returns the number of tiles
    completed per TIFF page. Repeats until none is left: only tiles that overlap each other (a malformed file) can
    need a second pass."""
    done = [0] * len(layout.pages)
    while True:
        spans, todo = remote.fetched.spans(), []
        for k, page in enumerate(layout.pages):
            if page.tiled:
                idx = partial_tiles(page, spans)
                done[k] += len(idx)
                todo += [(int(page.offsets[i]), int(page.counts[i])) for i in idx]
        if not todo:
            return done
        remote.ensure(coalesce(todo, max_gap=0), n_streams)


def _fill(remote: RemoteFile, region_tiles: int, allow_upsampling: bool, n_streams: int,
          max_gap: int) -> list[int]:
    """Steps d–h of fetch_sparse: fetch into remote.part what extraction reads, then complete the partial tiles.
    Returns the number of tiles completed per TIFF page."""
    layout = remote_layout(remote)
    remote.ensure(coalesce(layout.meta_ranges, max_gap), n_streams)
    _fetch_planned(remote, layout, region_tiles, allow_upsampling, n_streams, max_gap)
    return _complete_tiles(remote, layout, n_streams)


# What F_FULLFSYNC raises on a filesystem that does not support it (some external, SMB or exFAT volumes): the
# os.fsync before it is then all the flush there is.
_FULLFSYNC_UNSUPPORTED = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOTTY})


def _flush(path: Path) -> None:
    """Write the file's data through to the disk: os.fsync, and on macOS also F_FULLFSYNC, without which the drive
    may still hold it in its cache. A sparse copy has no MD5: a tile half written before a crash or a power loss
    would decode silently, so the copy is flushed before it is renamed into place and its sidecar written. A
    filesystem without F_FULLFSYNC keeps the fsync alone; any other error raises."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if hasattr(fcntl, "F_FULLFSYNC"):
            try:
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            except OSError as e:
                if e.errno not in _FULLFSYNC_UNSUPPORTED:
                    raise
    finally:
        os.close(fd)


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

# The attrs of a slide without a readable sidecar: fetch_slide writes one for every slide it fetches, so how this
# one came to be is not known, and nothing shows that its MD5 was checked.
UNKNOWN_FETCH = {"fetch": "unknown", "md5_verified": False}


def fetch_attrs(dest: Path, options: ExtractOptions | None = None) -> dict:
    """The HDF5 attrs that record how the local slide dest was fetched, from its sidecar: the fields of
    _SIDECAR_ATTRS that it has and that are not null. Without a readable sidecar: UNKNOWN_FETCH.

    With `options`, a sparse copy must have been planned for the same region_tiles and allow_upsampling, and with
    the current tissue mask (config.MASK_METHOD), or FetchPlanMismatch is raised: other regions, or the tiles of
    another mask, would read tiles the copy does not hold."""
    info = read_sidecar(dest)
    if not info:
        return dict(UNKNOWN_FETCH)
    if options is not None and info.get("fetch") == "range":
        planned = (info.get("region_tiles"), info.get("allow_upsampling", False), info.get("mask_method"))
        if planned != (options.region_tiles, options.allow_upsampling, MASK_METHOD):
            raise FetchPlanMismatch(
                f"{dest.name} was fetched for region_tiles={planned[0]}, allow_upsampling={planned[1]}, "
                f"mask_method={planned[2]}, but is extracted with region_tiles={options.region_tiles}, "
                f"allow_upsampling={options.allow_upsampling}, mask_method={MASK_METHOD}")
    return {attr: info[key] for key, attr in _SIDECAR_ATTRS.items() if info.get(key) is not None}


def fetch_whole(url: str, dest: Path, *, expected_md5: str | None = None, expected_size: int | None = None,
                cancel: threading.Event | None = None, policy: NetPolicy | None = None) -> Path:
    """fetch.download (the whole file, its MD5 checked), with a sidecar: md5_verified is true only when download()
    checked an MD5. A file at dest whose sidecar does not say "whole" (a sparse copy, or a sidecar that cannot be
    read) is deleted first, never checked or reused as the whole file."""
    dest = Path(dest)
    side = sidecar_path(dest)
    if side.exists() and read_sidecar(dest).get("fetch") != "whole":
        dest.unlink(missing_ok=True)
    side.unlink(missing_ok=True)
    fetch.download(url, dest, expected_md5=expected_md5, expected_size=expected_size, cancel=cancel, policy=policy)
    _write_sidecar(dest, {"fetch": "whole", "md5_verified": expected_md5 is not None})
    return dest


def fetch_slide(url: str, dest: Path, *, expected_md5: str | None = None, expected_size: int | None = None,
                cancel: threading.Event | None = None, whole: bool = False, region_tiles: int = REGION_TILES,
                allow_upsampling: bool = False, policy: NetPolicy | None = None) -> Path:
    """The runner's download function (Prefetcher's download_fn): fetch_whole if `whole`, else fetch_sparse.
    runner.run_jobs passes whole, region_tiles and allow_upsampling per slide, from the job (FetchItem.options)."""
    if whole:
        return fetch_whole(url, dest, expected_md5=expected_md5, expected_size=expected_size, cancel=cancel,
                           policy=policy)
    return fetch_sparse(url, dest, expected_md5=expected_md5, expected_size=expected_size, cancel=cancel,
                        region_tiles=region_tiles, allow_upsampling=allow_upsampling, policy=policy)


def fetch_sparse(url: str, dest: Path, *, expected_md5: str | None = None, expected_size: int | None = None,
                 cancel: threading.Event | None = None, region_tiles: int = REGION_TILES,
                 allow_upsampling: bool = False, n_streams: int = 8, max_gap: int = 64 * KIB,
                 policy: NetPolicy | None = None) -> Path:
    """Fetch into dest a sparse copy of the slide at url: the bytes that extract_slide reads, at their offsets, and
    every tile either complete or absent (the module docstring).

    Called like fetch.download. region_tiles and allow_upsampling must be the values extraction uses
    (fetch_attrs checks them). Writes the sidecar (sidecar_path) after dest. Falls back to fetch.download (whole
    file, MD5 checked) on a SparseLayoutError, the reason recorded in the sidecar. A slide that extract_slide
    refuses from its own properties (no tissue, the resolution, no coarse level) is handed over with what was
    fetched so far, so that extract_slide raises the error, at stage "extract". Never writes into an existing dest,
    never fetches a byte twice, and leaves no `.part` behind. Stop latency after `cancel`: as fetch.download."""
    dest = Path(dest)
    policy = policy or NetPolicy()
    if dest.exists():
        info = read_sidecar(dest)
        if info.get("fetch") == "range":
            size = dest.stat().st_size
            if (info.get("size") == size and (expected_size is None or size == expected_size)
                    and info.get("region_tiles") == region_tiles
                    and info.get("allow_upsampling", False) == allow_upsampling
                    and info.get("mask_method") == MASK_METHOD      # else planned with another tissue mask
                    and "tiles_completed" in info):  # else made before partial tiles were completed
                return dest                     # a sparse copy is renamed into place only once complete
            # a sparse copy planned otherwise: never mistaken for the whole file
        elif expected_md5 is None or fetch.md5_file(dest) == expected_md5.lower():
            kept = {k: v for k, v in info.items() if k == "fallback_reason"}    # why it went whole, if it did
            _write_sidecar(dest, {"fetch": "whole", "md5_verified": expected_md5 is not None, **kept})
            return dest                         # the whole file, e.g. after a fallback and a Ctrl-C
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
            completed = _fill(remote, region_tiles, allow_upsampling, n_streams, max_gap)
        except SparseLayoutError as e:
            part.unlink(missing_ok=True)
            log.warning("%s: %s; downloading the whole file instead", dest.name, e)
            fetch.download(url, dest, expected_md5=expected_md5, expected_size=expected_size, cancel=cancel,
                           policy=policy)
            _write_sidecar(dest, {"fetch": "whole", "md5_verified": expected_md5 is not None,
                                  "fallback_reason": str(e)})
            return dest
        with fetch._local(part, "flush"):
            _flush(part)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    fraction = remote.bytes_fetched / size if size else 0.0
    info = {"fetch": "range", "size": size, "bytes_fetched": remote.bytes_fetched, "n_requests": remote.n_requests,
            "fraction": fraction, "tiles_completed": completed, "region_tiles": region_tiles,
            "allow_upsampling": allow_upsampling, "mask_method": MASK_METHOD, "md5_verified": False}
    if etag is not None:
        info["etag"] = etag
    _write_sidecar(dest, info)
    log.info("%s: fetched %.1f%% of %.2f GB in %d ranges (%d partial tiles completed)", dest.name, 100 * fraction,
             size / 1e9, remote.n_requests, sum(completed))
    return dest


def fetch_coarse(url: str, part: Path, *, expected_size: int | None = None, coarse: bool = True,
                 cancel: threading.Event | None = None, policy: NetPolicy | None = None, n_streams: int = 4,
                 max_gap: int = 64 * KIB) -> tuple[RemoteFile, TiffLayout, str | None]:
    """Fetch into `part` (created here, of the object's size; a file there is replaced) the slide's TIFF metadata
    and, with coarse, every page from the tissue-mask level down, whole: what probe.py reads. Returns the RemoteFile
    (bytes fetched, requests, ETag), the layout, and why the coarse pages were not fetched (None if they were, or
    were not asked for).

    Unlike fetch_sparse it completes no partial tile and writes no sidecar: tiles of the finer pages are cut by the
    1 MiB metadata blocks, so the copy may be read only at the mask level and coarser, and the caller deletes it. It
    is never handed to extraction. Raises SparseLayoutError if the object is not a TIFF tifffile parses; a slide
    OpenSlide cannot open is not an error here: the reason is returned. Fetch errors come out as from fetch_sparse."""
    part = Path(part)
    policy = policy or NetPolicy()
    size, etag = fetch._head(url, policy, () if cancel is None else (cancel,))
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{part.name}: the server has {size} bytes, the manifest {expected_size}")
    part.parent.mkdir(parents=True, exist_ok=True)
    with fetch._local(part, "create"), open(part, "wb") as f:
        f.truncate(size)
    remote = RemoteFile(url, part, size, etag=etag, policy=policy, cancel=cancel)
    layout = remote_layout(remote)
    remote.ensure(coalesce(layout.meta_ranges, max_gap), n_streams)
    if not coarse:
        return remote, layout, None
    try:
        reader = _open(part)
    except SparseLayoutError as e:                  # OpenSlide cannot open it: the probe records why
        return remote, layout, str(e)
    if reader is None:
        return remote, layout, "no µm/px in the slide metadata"
    with contextlib.closing(reader):
        vendor = reader.metadata().get("vendor", "")
        if vendor not in _SIMPLE_GRID_VENDORS:
            return remote, layout, f"OpenSlide reads the slide as {vendor!r}, not one of {sorted(_SIMPLE_GRID_VENDORS)}"
        try:
            pages = map_levels(reader.level_dimensions, layout, vendor)
        except SparseLayoutError as e:
            return remote, layout, str(e)
        ml = mask_level(reader)
        w, h = reader.level_dimensions[ml]
        if w * h > MAX_MASK_LEVEL_PX:
            return remote, layout, f"the tissue-mask level {ml} is {w} × {h} px: no coarse enough level"
        remote.ensure(coalesce([r for p in pages[ml:] for r in page_ranges(p)], max_gap), n_streams)
    return remote, layout, None
