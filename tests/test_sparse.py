import errno
import fcntl
import functools
import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openslide
import pytest
import tifffile
import torch
from helpers import StubEncoder, serve, serve_file, synthetic_he, write_pyramid_tiff

from camelyon_mil import bucket, config, extract, fetch, runner, slide, sparse, store, tifflayout, tiles, tissue

KIB = sparse.KIB
SMALL_BLOCK = 16 * KIB            # the metadata blocks then leave most tiles unfetched, as on a real 2 GB slide
REGION = 2                        # region edge in grid tiles: small regions leave background tiles out


# ---------------------------------------------------------------- coalesce and Intervals


def test_coalesce_merges_small_gaps_keeps_large_ones_and_splits_long_runs():
    assert sparse.coalesce([(0, 10), (15, 5)], max_gap=5) == [(0, 19)]              # a gap of 5: merged
    assert sparse.coalesce([(0, 10), (16, 5)], max_gap=5) == [(0, 9), (16, 20)]     # a gap of 6: apart
    assert sparse.coalesce([(16, 5), (0, 10)], max_gap=5) == [(0, 9), (16, 20)]     # unsorted input
    assert sparse.coalesce([(0, 10), (0, 10), (5, 3), (8, 4)], max_gap=0) == [(0, 11)]   # duplicates, overlaps
    assert sparse.coalesce([(0, 25)], max_gap=0, max_run=10) == [(0, 9), (10, 19), (20, 24)]
    assert sparse.coalesce([(5, 0), (9, 0)]) == []                                  # zero lengths dropped
    assert sparse.coalesce([(0, 1), (2, 1)], max_gap=0) == [(0, 0), (2, 2)]         # one byte apart, gap 0


def _bits(ranges, n, inclusive):
    out = np.zeros(n, bool)
    for a, b in ranges:
        out[a:(b + 1 if inclusive else a + b)] = True
    return out


def test_coalesce_covers_every_byte_merges_exactly_the_small_gaps_and_never_overlaps():
    rng = np.random.default_rng(0)
    for _ in range(500):
        gap, run = int(rng.integers(0, 40)), int(rng.integers(1, 150))
        ranges = [(int(rng.integers(0, 1000)), int(rng.integers(0, 60))) for _ in range(rng.integers(0, 30))]
        out = sparse.coalesce(ranges, max_gap=gap, max_run=run)
        assert all(a <= b and b - a + 1 <= run for a, b in out)
        assert all(b1 < a2 for (_, b1), (a2, _) in zip(out, out[1:], strict=False))   # sorted, disjoint
        want = _bits(ranges, 1100, inclusive=False)
        k = np.flatnonzero(want)
        if len(k):                         # input bytes, plus the holes between them of at most `gap` bytes
            hole = np.flatnonzero(~want[k[0]:k[-1] + 1]) + k[0]
            runs = np.split(hole, np.flatnonzero(np.diff(hole) > 1) + 1) if len(hole) else []
            for r in runs:
                if len(r) <= gap:
                    want[r] = True
        assert np.array_equal(_bits(out, 1100, inclusive=True), want)


def test_intervals_report_exactly_what_is_missing():
    rng = np.random.default_rng(1)
    for _ in range(300):
        iv, have = sparse.Intervals(), np.zeros(600, bool)
        for _ in range(rng.integers(0, 15)):
            a = int(rng.integers(0, 500))
            b = a + int(rng.integers(0, 80))
            iv.add(a, b)
            have[a:b] = True
        s = int(rng.integers(0, 550))
        e = s + int(rng.integers(0, 50))
        got = iv.missing([(s, e)])
        assert all(a <= b for a, b in got)
        assert np.array_equal(_bits(got, 600, inclusive=True)[s:e + 1], ~have[s:e + 1])
        assert iv.total() == int(have.sum())
        assert all(b1 < a2 for (_, b1), (a2, _) in zip(iv.spans(), iv.spans()[1:], strict=False))


# ---------------------------------------------------------------- the TIFF layout


def _remote(url, part: Path, **kw) -> sparse.RemoteFile:
    size, etag = fetch._head(url, fetch.NetPolicy(), ())
    with open(part, "wb") as f:
        f.truncate(size)
    return sparse.RemoteFile(url, part, size, etag=etag, **kw)


def _assert_same_layout(a: tifflayout.TiffLayout, b: tifflayout.TiffLayout):
    assert (a.size, a.bigtiff, a.meta_ranges) == (b.size, b.bigtiff, b.meta_ranges) and len(a.pages) == len(b.pages)
    for x, y in zip(a.pages, b.pages, strict=True):
        assert (x.width, x.height, x.tiled, x.tile_w, x.tile_h) == (y.width, y.height, y.tiled, y.tile_w, y.tile_h)
        assert np.array_equal(x.offsets, y.offsets) and np.array_equal(x.counts, y.counts)


def _assert_fetched_bytes_are_the_files(remote: sparse.RemoteFile, path: Path):
    with open(remote.part, "rb") as got, open(path, "rb") as want:
        for a, b in remote.fetched.spans():
            got.seek(a)
            want.seek(a)
            assert got.read(b - a) == want.read(b - a), f"bytes {a}-{b}"


@pytest.mark.parametrize("bigtiff", [True, False])
def test_remote_layout_equals_the_local_parse(tmp_path, monkeypatch, bigtiff):
    monkeypatch.setattr(sparse, "_BLOCK", 4 * KIB)                 # many blocks: reads straddle their edges
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(768, 1024, seed=1), 0.25, levels=3, bigtiff=bigtiff)
    with serve_file(path) as (url, st):
        remote = _remote(url, tmp_path / "s.part")
        layout = sparse.remote_layout(remote)
    _assert_same_layout(layout, tifflayout.file_layout(path))
    assert 0 < remote.bytes_fetched < path.stat().st_size and st.if_match == ['"etag-1"'] * st.gets
    _assert_fetched_bytes_are_the_files(remote, path)


def test_remote_layout_of_a_file_that_is_not_a_tiff_raises_sparse_layout_error(tmp_path):
    with serve(b"GIF89a" + bytes(5000)) as (url, _):
        with pytest.raises(sparse.SparseLayoutError, match="tifffile"):
            sparse.remote_layout(_remote(url, tmp_path / "x.part"))


@pytest.mark.parametrize("error", [fetch.NetworkUnavailable("no data for 1800 s"), fetch.DownloadCancelled("x"),
                                   urllib.error.HTTPError("u", 412, "Precondition Failed", None, None)])
def test_a_fetch_error_during_the_parse_comes_out_unchanged(tmp_path, monkeypatch, error):
    """tifffile wraps an error in the first IFD into TiffFileError("corrupted tag list"). It must not become a
    SparseLayoutError, or an outage, a cancel or a changed object would start a whole download instead."""
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(512, 512, seed=1), 0.25, levels=3)
    monkeypatch.setattr(sparse, "_BLOCK", 1)                       # every read fetches exactly its own bytes
    real, failed = fetch._fetch_range, []

    def flaky(url, part, start, end, *args, **kwargs):
        if start <= 16 <= end and not failed:                      # the first IFD's entry count, once
            failed.append(True)
            raise error
        real(url, part, start, end, *args, **kwargs)

    monkeypatch.setattr(fetch, "_fetch_range", flaky)
    with serve_file(path) as (url, _), pytest.raises(type(error)):
        sparse.remote_layout(_remote(url, tmp_path / "s.part"))
    assert failed


def test_a_fetch_error_that_tifffile_carries_on_from_still_fails_the_fetch(tmp_path, monkeypatch, caplog):
    """tifffile 2026.12 catches an OSError (NetworkUnavailable is one) while it walks the IFD chain to the next page,
    logs "invalid offset to page N" and ends the chain there, returning fewer pages. Here the next-IFD pointer from
    page 1 to page 2 (tifffile's "page 3": it counts from 1) fails once, through the real HttpRangeFile: the fetch
    still raises the error and leaves nothing behind."""
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(1024, 1536, seed=1), 0.25, levels=4)
    with tifffile.TiffFile(path) as tf:
        p1 = tf.pages[1]
        pointer = p1.offset + 8 + 20 * len(p1.tags)                   # BigTIFF: count, entries, next-IFD pointer
    monkeypatch.setattr(sparse, "_BLOCK", 1)                          # tifffile reads the pointer on its own then
    real, failed = fetch._fetch_range, []

    def flaky(url, part, start, end, *args, **kwargs):
        if start <= pointer <= end and not failed:
            failed.append(True)
            raise fetch.NetworkUnavailable("no data for 1800 s")
        real(url, part, start, end, *args, **kwargs)

    monkeypatch.setattr(fetch, "_fetch_range", flaky)
    out = tmp_path / "out"
    with serve_file(path) as (url, _), caplog.at_level(logging.ERROR, logger="tifffile"):
        with pytest.raises(fetch.NetworkUnavailable):
            sparse.fetch_sparse(url, out / "s.tif")
    assert failed and "invalid offset to page 3" in caplog.text         # tifffile did catch it
    assert _leftovers(out) == []


# ---------------------------------------------------------------- end to end on a synthetic pyramid


def _sparse_copy(d: Path, h: int, w: int) -> SimpleNamespace:
    src = write_pyramid_tiff(d / "s.tif", synthetic_he(h, w, seed=5), 0.25)
    with serve_file(src) as (url, st), pytest.MonkeyPatch.context() as mp:
        mp.setattr(sparse, "_BLOCK", SMALL_BLOCK)
        out = sparse.fetch_sparse(url, d / "sparse.tif", region_tiles=REGION, max_gap=0)
    return SimpleNamespace(src=src, out=out, ranges=list(st.ranges), info=sparse.read_sidecar(out))


@pytest.fixture(scope="module", params=["even", "odd"])
def pair(request, tmp_path_factory):
    """The brief's pyramid (3072 × 4096 at 0.25 µm/px: extraction at level 1, 0.5 µm/px, exact 2× steps) and one of
    odd size, whose OpenSlide downsamples are not integers. Small metadata blocks and no merged gaps: its JPEG
    tiles are 10–30 KB, so the default 64 KiB gap would fetch the background tiles between the needed ones."""
    h, w = (3072, 4096) if request.param == "even" else (3075, 4101)
    return _sparse_copy(tmp_path_factory.mktemp(request.param), h, w)


def assert_tiles_whole_or_absent(copy: Path, src: Path) -> list[tuple[int, int]]:
    """Every tile of every tiled page of the copy holds either all its bytes, as in src, or none (all zeros).
    Returns (complete, absent) tile counts per tiled page."""
    out = []
    with open(copy, "rb") as fc, open(src, "rb") as fs:
        for k, page in enumerate(tifflayout.file_layout(src).pages):
            if not page.tiled:
                continue
            complete = absent = 0
            for i, (o, n) in enumerate(zip(page.offsets.tolist(), page.counts.tolist(), strict=True)):
                got = os.pread(fc.fileno(), n, o)
                if not any(got):
                    absent += 1
                else:
                    assert got == os.pread(fs.fileno(), n, o), f"page {k}, tile {i}: partly present"
                    complete += 1
            out.append((complete, absent))
    return out


def _ranges(logged):
    return [tuple(int(v) for v in r.removeprefix("bytes=").split("-")) for r in logged]


def test_the_sparse_copy_fetches_each_byte_once_and_only_part_of_the_file(pair):
    got = sorted(_ranges(pair.ranges))
    assert all(b1 < a2 for (_, b1), (a2, _) in zip(got, got[1:], strict=False))     # nothing fetched twice
    size = pair.src.stat().st_size
    assert pair.info["fetch"] == "range" and pair.info["size"] == size and pair.info["md5_verified"] is False
    assert pair.info["bytes_fetched"] == sum(b - a + 1 for a, b in got) < size
    assert pair.info["n_requests"] == len(got) and pair.info["fraction"] == pair.info["bytes_fetched"] / size
    assert not pair.out.with_name(pair.out.name + ".part").exists()


def test_every_tile_of_the_sparse_copy_is_complete_or_absent(pair):
    counts = assert_tiles_whole_or_absent(pair.out, pair.src)
    assert sum(pair.info["tiles_completed"]) > 0                    # the metadata blocks did cut into tiles
    assert counts[1][1] > 0                                        # and extraction-level tiles were left out


def test_the_sparse_copy_gives_the_same_mask_grid_and_regions(pair):
    full, part = slide.open_slide(pair.src), slide.open_slide(pair.out)
    try:
        assert dict(part._s.properties) == dict(full._s.properties)     # incl. the quickhash of the coarsest level
        a, b = tissue.mask_level_image(full), tissue.mask_level_image(part)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]
        pa, pb = extract.plan_slide(full), extract.plan_slide(part)
        assert pa.level == pb.level == 1 and pa.level_mpp == pb.level_mpp
        assert np.array_equal(pa.mask, pb.mask)
        assert np.array_equal(pa.grid.coords0, pb.grid.coords0) and pa.grid.tile_size0 == pb.grid.tile_size0
        ds = full.level_downsamples[1]
        ra = tiles.RegionTiles(functools.partial(slide.open_slide, pair.src), pa.grid, 1, ds, REGION)
        rb = tiles.RegionTiles(functools.partial(slide.open_slide, pair.out), pb.grid, 1, ds, REGION)
        assert len(ra) == len(rb) > 4
        for i in range(len(ra)):
            (xa, ia), (xb, ib) = ra[i], rb[i]
            assert torch.equal(xa, xb) and torch.equal(ia, ib), f"region {i}"
    finally:
        full.close()
        part.close()


def _extract(path, out, workers):
    opts = extract.ExtractOptions(num_workers=workers, batch_size=16, region_tiles=REGION, with_views=True,
                                  keep_jpeg=True)
    extract.extract_slide(path, "tumor_001", out, {"phikon": StubEncoder()}, opts, device=torch.device("cpu"))
    return out


def _assert_same_h5(a: Path, b: Path):
    assert store.feature_names(a) == store.feature_names(b)
    for name in store.feature_names(a):
        assert np.array_equal(store.read_features(a, name), store.read_features(b, name)), name
    assert np.array_equal(store.read_coords(a)[0], store.read_coords(b)[0])
    for x, y in zip(store.read_mask_and_thumbnail(a), store.read_mask_and_thumbnail(b), strict=True):
        assert np.array_equal(x, y)
    n = store.read_attrs(a)["n_tiles"]
    assert all(store.read_tile_jpeg(a, i) == store.read_tile_jpeg(b, i) for i in range(n))
    skip = {"seconds", "timings"}
    attrs_a, attrs_b = store.read_attrs(a), store.read_attrs(b)
    assert {k: v for k, v in attrs_a.items() if k not in skip} == {k: v for k, v in attrs_b.items() if k not in skip}
    assert attrs_a["macenko_failed"] is False                       # the Macenko sample read the copy too


def test_extraction_from_the_sparse_copy_gives_byte_identical_features(pair, tmp_path):
    full = _extract(pair.src, tmp_path / "full.h5", 0)
    _assert_same_h5(full, _extract(pair.out, tmp_path / "sparse.h5", 0))


@pytest.mark.parametrize("pair", ["even"], indirect=True)       # once is enough: spawning workers is slow
def test_extraction_from_the_sparse_copy_with_spawned_workers_gives_byte_identical_features(pair, tmp_path):
    full = _extract(pair.src, tmp_path / "full.h5", 0)
    _assert_same_h5(full, _extract(pair.out, tmp_path / "sparse.h5", 2))


def test_an_unfetched_extraction_level_tile_raises(pair):
    page = tifflayout.file_layout(pair.src).pages[1]
    with open(pair.out, "rb") as f:
        def hole(i):
            f.seek(int(page.offsets[i]))
            return not any(f.read(int(page.counts[i])))
        unfetched = [i for i in range(len(page.offsets)) if hole(i)]
    assert unfetched                                       # background tiles were left out
    i = unfetched[0]
    col, row = i % page.tiles_across, i // page.tiles_across
    full, part = slide.open_slide(pair.src), slide.open_slide(pair.out)
    ds = full.level_downsamples[1]
    x0, y0 = (int(round((v * page.tile_w + 100) * ds)) for v in (col, row))
    try:
        full.read_region(x0, y0, 1, 16, 16)
        with pytest.raises(openslide.OpenSlideError, match="Not a JPEG"):
            part.read_region(x0, y0, 1, 16, 16)
    finally:
        full.close()
        part.close()


# ---------------------------------------------------------------- fallback, refusals, reuse, failures


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A small pyramid for the tests of fetch_sparse's control flow."""
    d = tmp_path_factory.mktemp("small")
    src = write_pyramid_tiff(d / "s.tif", synthetic_he(1536, 2048, seed=2), 0.25)
    return SimpleNamespace(src=src, md5=hashlib.md5(src.read_bytes()).hexdigest())


def _leftovers(d: Path):
    return sorted(p.name for p in d.iterdir())


def test_a_layout_it_cannot_map_falls_back_to_the_whole_file_with_its_md5_checked(small, tmp_path, monkeypatch,
                                                                                  caplog):
    def fail(*args):
        raise sparse.SparseLayoutError("level 2 matches 0 tiled TIFF pages")

    monkeypatch.setattr(sparse, "map_levels", fail)
    dest = tmp_path / "out" / "s.tif"
    with serve_file(small.src) as (url, st), caplog.at_level(logging.WARNING, logger="camelyon_mil"):
        assert sparse.fetch_sparse(url, dest, expected_md5=small.md5.upper()) == dest
    assert dest.read_bytes() == small.src.read_bytes()
    assert sparse.read_sidecar(dest) == {"fetch": "whole", "md5_verified": True,
                                         "fallback_reason": "level 2 matches 0 tiled TIFF pages"}
    assert _leftovers(dest.parent) == ["s.tif", "s.tif.fetch.json"]
    assert "downloading the whole file instead" in caplog.text
    with serve_file(small.src) as (url, _), pytest.raises(fetch.ChecksumError):   # the MD5 is really checked
        sparse.fetch_sparse(url, tmp_path / "bad" / "s.tif", expected_md5="0" * 32)
    assert _leftovers(tmp_path / "bad") == []


def test_a_slide_whose_levels_are_not_jpeg_falls_back_to_the_whole_file(tmp_path):
    """An absent Deflate or uncompressed tile need not fail to decode, so the sparse copy's invariant would not
    hold: the whole file, MD5-checked, instead."""
    src = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(1536, 2048, seed=2), 0.25, compression="zlib")
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    with serve_file(src) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "out" / "s.tif", expected_md5=md5)
    info = sparse.read_sidecar(out)
    assert out.read_bytes() == src.read_bytes() and info["fetch"] == "whole" and info["md5_verified"] is True
    assert info["fallback_reason"].startswith("level 0: TIFF compression 8, not JPEG or JPEG 2000")


def test_an_object_that_is_not_a_tiff_falls_back_to_the_whole_file(tmp_path):
    payload = b"II*\x00" + bytes(range(256)) * 40                    # a TIFF signature, then garbage
    with serve(payload) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "x.tif", expected_md5=hashlib.md5(payload).hexdigest())
    assert out.read_bytes() == payload and "tifffile" in sparse.read_sidecar(out)["fallback_reason"]


@pytest.mark.parametrize("img, mpp0, error", [
    (np.full((1024, 1536, 3), 255, np.uint8), 0.25, extract.NoTissueError),     # blank glass
    (synthetic_he(512, 768, seed=2), 4.0, extract.ResolutionError),            # far coarser than 0.5 µm/px
])
def test_a_slide_extraction_refuses_is_fetched_without_error_and_refused_by_extract(tmp_path, monkeypatch, img,
                                                                                    mpp0, error):
    monkeypatch.setattr(sparse, "_BLOCK", 4 * KIB)
    src = write_pyramid_tiff(tmp_path / "s.tif", img, mpp0)
    with serve_file(src) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "out" / "s.tif", max_gap=0)
    info = sparse.read_sidecar(out)
    assert info["fetch"] == "range" and info["bytes_fetched"] < src.stat().st_size
    assert_tiles_whole_or_absent(out, src)
    with pytest.raises(error):
        extract.extract_slide(out, "x", tmp_path / "x.h5", {"phikon": StubEncoder()},
                              extract.ExtractOptions(num_workers=0), device=torch.device("cpu"))


def test_a_vendor_outside_the_simple_grid_drivers_falls_back_to_the_whole_file(small, tmp_path, monkeypatch):
    """Only drivers whose region reads follow a plain tile grid are planned tile by tile; any other is fetched
    whole. Here generic-tiff is taken off the allow-list."""
    monkeypatch.setattr(sparse, "_SIMPLE_GRID_VENDORS", frozenset({"philips"}))
    with serve_file(small.src) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "s.tif", expected_md5=small.md5)
    info = sparse.read_sidecar(out)
    assert out.read_bytes() == small.src.read_bytes() and info["fetch"] == "whole" and info["md5_verified"] is True
    assert info["fallback_reason"] == "OpenSlide reads the slide as 'generic-tiff', not one of ['philips']"


def _spy(monkeypatch, name):
    """Record the calls of sparse.<name>, which still runs."""
    real, calls = getattr(sparse, name), []

    def wrapped(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(sparse, name, wrapped)
    return calls


def test_a_mask_level_over_the_pixel_limit_is_not_fetched_and_extraction_refuses_the_slide(small, tmp_path,
                                                                                            monkeypatch):
    """A slide without a coarse enough level (here: a limit below the mask level's size): the fetcher skips the
    mask pages, which could be gigabytes, and hands the copy over; extract_slide raises MaskLevelError."""
    for module in (tissue, sparse):
        monkeypatch.setattr(module, "MAX_MASK_LEVEL_PX", 1000)
    whole_pages, boxes = _spy(monkeypatch, "page_ranges"), _spy(monkeypatch, "box_tiles")
    with serve_file(small.src) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "out" / "s.tif")
    assert whole_pages == [] and boxes == []                       # neither the mask pages nor any region
    assert sparse.read_sidecar(out)["fetch"] == "range"
    assert_tiles_whole_or_absent(out, small.src)
    with pytest.raises(tissue.MaskLevelError, match="the slide has no coarse enough level"):
        extract.extract_slide(out, "x", tmp_path / "x.h5", {"phikon": StubEncoder()},
                              extract.ExtractOptions(num_workers=0), device=torch.device("cpu"))


def test_a_slide_without_a_resolution_is_handed_over_after_its_metadata(tmp_path, monkeypatch):
    """No µm/px in the metadata: OpenSlide opens the copy but the reader refuses it (sparse._open gives None), so
    nothing past the metadata is planned, and extract_slide refuses the slide from its metadata alone."""
    monkeypatch.setattr(sparse, "_BLOCK", 4 * KIB)
    src = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(1536, 2048, seed=2), None)
    vendors, whole_pages = _spy(monkeypatch, "map_levels"), _spy(monkeypatch, "page_ranges")
    with serve_file(src) as (url, _):
        out = sparse.fetch_sparse(url, tmp_path / "out" / "s.tif", max_gap=0)
    assert vendors == [] and whole_pages == []
    info = sparse.read_sidecar(out)
    assert info["fetch"] == "range" and info["bytes_fetched"] < src.stat().st_size / 2
    assert_tiles_whole_or_absent(out, src)
    with pytest.raises(ValueError, match="no µm/px in the slide metadata"):
        extract.extract_slide(out, "x", tmp_path / "x.h5", {"phikon": StubEncoder()},
                              extract.ExtractOptions(num_workers=0), device=torch.device("cpu"))


def test_a_complete_copy_or_a_matching_whole_file_is_reused_without_a_request(small, tmp_path):
    dest = tmp_path / "s.tif"
    with serve_file(small.src) as (url, st):
        sparse.fetch_sparse(url, dest, expected_size=small.src.stat().st_size)
        first = sparse.read_sidecar(dest)
        seen = (st.heads, st.gets)
        assert sparse.fetch_sparse(url, dest, expected_size=small.src.stat().st_size) == dest
        assert (st.heads, st.gets) == seen and sparse.read_sidecar(dest) == first
        sparse.fetch_sparse(url, dest, region_tiles=4)              # planned for other regions: fetched again
        assert st.heads == seen[0] + 1 and sparse.read_sidecar(dest)["region_tiles"] == 4
        old = {k: v for k, v in sparse.read_sidecar(dest).items() if k != "tiles_completed"}
        sparse._write_sidecar(dest, old)                            # made before partial tiles were completed
        sparse.fetch_sparse(url, dest, region_tiles=4)
        assert st.heads == seen[0] + 2 and "tiles_completed" in sparse.read_sidecar(dest)
        assert sparse.read_sidecar(dest)["mask_method"] == config.MASK_METHOD
        for method in ("otsu_floor05", None):                       # planned with another tissue mask
            old = {k: v for k, v in {**sparse.read_sidecar(dest), "mask_method": method}.items() if v is not None}
            sparse._write_sidecar(dest, old)
            heads = st.heads
            sparse.fetch_sparse(url, dest, region_tiles=4)
            assert st.heads == heads + 1 and sparse.read_sidecar(dest)["mask_method"] == config.MASK_METHOD
        whole = tmp_path / "w.tif"
        whole.write_bytes(small.src.read_bytes())                   # e.g. the kept tumor_108
        seen = (st.heads, st.gets)
        assert sparse.fetch_sparse(url, whole, expected_md5=small.md5) == whole
        assert (st.heads, st.gets) == seen
        assert sparse.read_sidecar(whole) == {"fetch": "whole", "md5_verified": True}
        whole.write_bytes(b"stale")                                 # a file that is not the slide: replaced
        sparse.fetch_sparse(url, whole, expected_md5=small.md5)
        assert sparse.read_sidecar(whole)["fetch"] == "range" and whole.stat().st_size == small.src.stat().st_size


def test_the_sparse_copy_is_flushed_to_disk_before_it_is_renamed_into_place(small, tmp_path, monkeypatch):
    real, seen = sparse._flush, []
    dest = tmp_path / "s.tif"

    def spy(path):
        seen.append((path.name, path.stat().st_size, dest.exists(), sparse.sidecar_path(dest).exists()))
        real(path)

    monkeypatch.setattr(sparse, "_flush", spy)
    with serve_file(small.src) as (url, _):
        sparse.fetch_sparse(url, dest)
    assert seen == [("s.tif.part", small.src.stat().st_size, False, False)]     # the whole copy, before the rename
    assert dest.exists() and sparse.read_sidecar(dest)["fetch"] == "range"


@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOTTY])
def test_a_filesystem_without_full_fsync_keeps_the_fsync_and_the_copy(small, tmp_path, monkeypatch, code):
    """F_FULLFSYNC is refused on some volumes (external, SMB, exFAT): the fsync before it stands, and the copy is
    renamed into place. Another error of the call fails the fetch, as any local error does."""
    real_fcntl, real_fsync, calls = fcntl.fcntl, os.fsync, []
    full = getattr(fcntl, "F_FULLFSYNC", 51)
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", full, raising=False)

    def fake_fcntl(fd, cmd, *args):
        if cmd == full:
            calls.append("F_FULLFSYNC")
            raise OSError(refused[0], os.strerror(refused[0]))
        return real_fcntl(fd, cmd, *args)

    def fsync(fd):
        calls.append("fsync")
        real_fsync(fd)

    monkeypatch.setattr(fcntl, "fcntl", fake_fcntl)
    monkeypatch.setattr(os, "fsync", fsync)
    refused, dest = [code], tmp_path / "s.tif"
    with serve_file(small.src) as (url, _):
        sparse.fetch_sparse(url, dest)
    assert calls == ["fsync", "F_FULLFSYNC"]
    assert dest.exists() and sparse.read_sidecar(dest)["fetch"] == "range" and not (tmp_path / "s.tif.part").exists()
    refused[0], dest = errno.EIO, tmp_path / "t.tif"
    with serve_file(small.src) as (url, _), pytest.raises(fetch.LocalFileError, match="t.tif.part: flush"):
        sparse.fetch_sparse(url, dest)
    assert not dest.exists() and not (tmp_path / "t.tif.part").exists()


def test_a_size_other_than_the_manifests_is_refused_before_any_byte(small, tmp_path, fake_time):
    with serve_file(small.src) as (url, st), pytest.raises(ValueError, match="manifest"):
        sparse.fetch_sparse(url, tmp_path / "s.tif", expected_size=123)
    assert st.gets == 0 and fake_time.waits == [] and _leftovers(tmp_path) == []


def _after_first_range(monkeypatch, action):
    """Run action() once, after the first range of the fetch."""
    real, calls = fetch._fetch_range, []

    def wrapped(*args, **kwargs):
        real(*args, **kwargs)
        if not calls:
            calls.append(True)
            action()

    monkeypatch.setattr(fetch, "_fetch_range", wrapped)


def test_an_etag_change_mid_fetch_gives_412_which_is_not_retried(small, tmp_path, monkeypatch, fake_time):
    monkeypatch.setattr(sparse, "_BLOCK", SMALL_BLOCK)
    with serve_file(small.src) as (url, st):
        _after_first_range(monkeypatch, lambda: setattr(st, "etag", '"etag-2"'))    # the object is replaced
        with pytest.raises(urllib.error.HTTPError) as e:
            sparse.fetch_sparse(url, tmp_path / "s.tif")
    assert e.value.code == 412 and fake_time.waits == []
    assert _leftovers(tmp_path) == []


def test_an_object_replaced_mid_fetch_without_an_etag_is_refused_by_its_size(small, tmp_path, monkeypatch,
                                                                             fake_time):
    """Without an ETag there is no If-Match: the Content-Range total, checked against the HEAD's size, shows that
    the object was replaced. Not retried, and nothing is left behind."""
    monkeypatch.setattr(sparse, "_BLOCK", SMALL_BLOCK)                 # many ranges: not one block for the file
    with serve_file(small.src, etag=None) as (url, st):
        _after_first_range(monkeypatch, lambda: setattr(st, "total", small.src.stat().st_size + 512))
        with pytest.raises(fetch.BadResponse, match="the object changed after the HEAD"):
            sparse.fetch_sparse(url, tmp_path / "s.tif")
    assert fake_time.waits == [] and _leftovers(tmp_path) == []


def _at_the_tile_phase(monkeypatch, action):
    real = sparse.box_tiles

    def wrapped(*args):
        action()
        return real(*args)

    monkeypatch.setattr(sparse, "box_tiles", wrapped)


def test_503s_during_the_tile_phase_are_ridden_out_and_the_copy_is_the_same(small, tmp_path, monkeypatch,
                                                                          fake_time):
    monkeypatch.setattr(sparse, "_BLOCK", SMALL_BLOCK)
    with serve_file(small.src) as (url, st):
        clean = sparse.fetch_sparse(url, tmp_path / "a" / "s.tif", region_tiles=REGION)
        gets = st.gets
        _at_the_tile_phase(monkeypatch, lambda: setattr(st, "fail_next_gets", 3))
        flaky = sparse.fetch_sparse(url, tmp_path / "b" / "s.tif", region_tiles=REGION)
    assert st.gets == 2 * gets + 3 and len(fake_time.waits) == 3          # three retries, on the fake clock
    assert flaky.read_bytes() == clean.read_bytes()
    assert sparse.read_sidecar(flaky)["bytes_fetched"] == sparse.read_sidecar(clean)["bytes_fetched"]


@pytest.mark.parametrize("phase", ["metadata", "tiles"])
def test_a_cancel_mid_fetch_raises_download_cancelled_sends_no_more_requests_and_leaves_nothing(
        small, tmp_path, monkeypatch, phase):
    monkeypatch.setattr(sparse, "_BLOCK", SMALL_BLOCK)
    cancel, at_cancel = threading.Event(), []
    with serve_file(small.src) as (url, st):
        def stop():
            cancel.set()
            at_cancel.append(st.gets)

        if phase == "metadata":                    # inside tifffile's parse, through HttpRangeFile
            _after_first_range(monkeypatch, stop)
        else:
            _at_the_tile_phase(monkeypatch, stop)
        with pytest.raises(fetch.DownloadCancelled):
            sparse.fetch_sparse(url, tmp_path / "s.tif", cancel=cancel)
        assert at_cancel and st.gets == at_cancel[0]                 # not one request after the cancel
    assert _leftovers(tmp_path) == []


def test_an_openslide_error_while_planning_falls_back_to_the_whole_file(small, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise openslide.OpenSlideError("Not a JPEG file: starts with 0x00 0x00")

    monkeypatch.setattr(sparse, "plan_slide", broken)
    dest = tmp_path / "s.tif"
    with serve_file(small.src) as (url, _):
        sparse.fetch_sparse(url, dest, expected_md5=small.md5)
    info = sparse.read_sidecar(dest)
    assert dest.read_bytes() == small.src.read_bytes() and info["fetch"] == "whole" and info["md5_verified"]
    assert info["fallback_reason"].startswith("OpenSlide cannot plan the slide from the fetched bytes")


def test_a_whole_file_reused_after_a_fallback_keeps_the_reason(small, tmp_path):
    dest = tmp_path / "s.tif"
    dest.write_bytes(small.src.read_bytes())             # downloaded whole after a fallback, then a Ctrl-C
    sparse._write_sidecar(dest, {"fetch": "whole", "md5_verified": True, "fallback_reason": "level 2 matches 0"})
    with serve_file(small.src) as (url, st):
        assert sparse.fetch_sparse(url, dest, expected_md5=small.md5) == dest
    assert st.gets == st.heads == 0
    assert sparse.read_sidecar(dest) == {"fetch": "whole", "md5_verified": True, "fallback_reason": "level 2 matches 0"}


def test_a_server_without_an_etag_gives_attrs_without_one_that_extraction_writes(small, tmp_path):
    dest = tmp_path / "tumor_001.tif"
    with serve_file(small.src, etag=None) as (url, st):
        sparse.fetch_sparse(url, dest, region_tiles=REGION)
    assert set(st.if_match) == {None}                                  # nothing to match: no If-Match
    assert "etag" not in sparse.read_sidecar(dest)
    attrs = sparse.fetch_attrs(dest)
    assert attrs["fetch"] == "range" and "etag" not in attrs and None not in attrs.values()
    info = sparse.read_sidecar(dest)
    sparse._write_sidecar(dest, {**info, "etag": None})                 # as the first version of the sidecar wrote it
    assert sparse.fetch_attrs(dest) == attrs
    opts = extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=REGION)
    job = runner.SlideJob("tumor_001", url, small.md5, dest, tmp_path / "f.h5", opts)
    runner.extract_job(job, {"phikon": StubEncoder()}, workers=0,
                       extract_fn=functools.partial(extract.extract_slide, device=torch.device("cpu")))
    got = store.read_attrs(job.out_path)
    assert got["fetch"] == "range" and got["md5_verified"] is False and "etag" not in got


def test_fetch_attrs_without_a_readable_sidecar_claim_nothing(tmp_path):
    dest = tmp_path / "s.tif"
    assert sparse.fetch_attrs(dest) == {"fetch": "unknown", "md5_verified": False}
    sparse.sidecar_path(dest).write_text('{"fetch": "whole", "md5_veri')         # cut short
    assert sparse.fetch_attrs(dest) == {"fetch": "unknown", "md5_verified": False}
    sparse.sidecar_path(dest).write_text(json.dumps(["whole"]))                   # not an object
    assert sparse.fetch_attrs(dest) == {"fetch": "unknown", "md5_verified": False}


def test_fetch_attrs_refuse_a_copy_planned_for_other_extraction_options(tmp_path):
    dest = tmp_path / "s.tif"
    side = {"fetch": "range", "region_tiles": 8, "allow_upsampling": False, "mask_method": config.MASK_METHOD,
            "md5_verified": False}
    sparse._write_sidecar(dest, side)
    assert sparse.fetch_attrs(dest, extract.ExtractOptions(region_tiles=8))["fetch"] == "range"
    with pytest.raises(sparse.FetchPlanMismatch, match="region_tiles=8.*region_tiles=4"):
        sparse.fetch_attrs(dest, extract.ExtractOptions(region_tiles=4))
    with pytest.raises(sparse.FetchPlanMismatch, match="allow_upsampling=True"):
        sparse.fetch_attrs(dest, extract.ExtractOptions(allow_upsampling=True))
    for method, shown in (("otsu_floor05", "otsu_floor05"), (None, "None")):   # planned with another tissue mask
        sparse._write_sidecar(dest, {k: v for k, v in {**side, "mask_method": method}.items() if v is not None})
        with pytest.raises(sparse.FetchPlanMismatch, match=f"mask_method={shown}, .*mask_method={config.MASK_METHOD}"):
            sparse.fetch_attrs(dest, extract.ExtractOptions(region_tiles=8))
    sparse._write_sidecar(dest, {"fetch": "whole", "md5_verified": True})          # a whole file reads any region
    assert sparse.fetch_attrs(dest, extract.ExtractOptions(region_tiles=4)) == {"fetch": "whole",
                                                                               "md5_verified": True}


def test_fetch_whole_records_a_checked_md5_and_never_reuses_a_sparse_copy(small, tmp_path):
    dest = tmp_path / "s.tif"
    with serve_file(small.src) as (url, st):
        sparse.fetch_sparse(url, dest)                                  # a sparse copy, e.g. left by a range run
        assert sparse.fetch_slide(url, dest, whole=True) == dest        # no MD5 to check it against
        assert dest.read_bytes() == small.src.read_bytes()
        assert sparse.read_sidecar(dest) == {"fetch": "whole", "md5_verified": False}
        gets = st.gets
        sparse.fetch_slide(url, dest, expected_md5=small.md5, whole=True)          # reused, now checked
        assert st.gets == gets and sparse.read_sidecar(dest) == {"fetch": "whole", "md5_verified": True}
        sparse.sidecar_path(dest).write_text("{")                       # a sidecar that cannot be read
        sparse.fetch_slide(url, dest, expected_md5=small.md5, whole=True)
        assert st.gets > gets and sparse.read_sidecar(dest)["md5_verified"] is True
        sparse.fetch_slide(url, tmp_path / "r.tif", region_tiles=4)      # and without whole: a sparse copy
        assert sparse.read_sidecar(tmp_path / "r.tif")["region_tiles"] == 4


# ---------------------------------------------------------------- the library versions and the real slide

# The versions the sparse fetch's tile model was verified with: OpenSlide's compute_region and Philips clipping
# (tifflayout.box_tiles, map_levels) and tifffile's parse, including the OSError it swallows while it walks the
# IFD chain (sparse.remote_layout). Another version fails loudly, not silently (an absent tile is not a JPEG), but
# it could fail or fall back slides that work today. Not a pin: a tripwire.
TESTED_OPENSLIDE = "4.0.1"
TESTED_TIFFFILE = "2026.12.12"


def test_openslide_and_tifffile_are_the_versions_the_tile_model_was_verified_with():
    assert (openslide.__library_version__, tifffile.__version__) == (TESTED_OPENSLIDE, TESTED_TIFFFILE), (
        f"OpenSlide {openslide.__library_version__} and tifffile {tifffile.__version__}, but the sparse fetch was "
        f"verified with OpenSlide {TESTED_OPENSLIDE} and tifffile {TESTED_TIFFFILE}: run the data tests on "
        "tumor_108 (uv run pytest -m 'data and not model and not network'), and if they pass, update TESTED_*")



@pytest.mark.data
def test_a_sparse_copy_of_tumor_108_reads_exactly_like_the_whole_file(tumor_108, tmp_path):
    dest = tmp_path / "tumor_108.tif"
    try:
        with serve_file(tumor_108) as (url, st):
            t0 = time.monotonic()
            sparse.fetch_sparse(url, dest, expected_size=tumor_108.stat().st_size)
            seconds = time.monotonic() - t0
        info = sparse.read_sidecar(dest)
        print(f"\ntumor_108 sparse: {info}, {seconds:.1f} s, {len(st.ranges)} GETs, "
              f"{dest.stat().st_blocks * 512 / 1e9:.3f} GB on disk")
        assert info["fetch"] == "range" and info["fraction"] < 0.2
        per_page = assert_tiles_whole_or_absent(dest, tumor_108)
        print(f"tiles (complete, absent) per page: {per_page}; partial tiles completed: {info['tiles_completed']}")
        full, part = slide.open_slide(tumor_108), slide.open_slide(dest)
        try:
            assert dict(part._s.properties) == dict(full._s.properties)
            a, b = tissue.mask_level_image(full), tissue.mask_level_image(part)
            assert np.array_equal(a[0], b[0]) and a[1] == b[1]
            plan = extract.plan_slide(full)
            assert np.array_equal(extract.plan_slide(part).grid.coords0, plan.grid.coords0)
            ds = full.level_downsamples[plan.level]
            ra = tiles.RegionTiles(lambda: full, plan.grid, plan.level, ds)
            rb = tiles.RegionTiles(lambda: part, plan.grid, plan.level, ds)
            for i in range(len(ra)):
                assert torch.equal(ra[i][0], rb[i][0]), f"region {i}"
            ma = extract.estimate_slide_macenko(full, plan.grid, plan.level, "tumor_108")
            mb = extract.estimate_slide_macenko(part, plan.grid, plan.level, "tumor_108")
            assert np.array_equal(ma.he, mb.he) and np.array_equal(ma.max_c, mb.max_c)
        finally:
            full.close()
            part.close()
    finally:
        dest.unlink(missing_ok=True)
        sparse.sidecar_path(dest).unlink(missing_ok=True)


@pytest.mark.network
def test_remote_layout_of_the_real_tumor_108_equals_the_local_one(tumor_108, tmp_path):
    remote = _remote(bucket.object_url("CAMELYON16/images/tumor_108.tif"), tmp_path / "tumor_108.tif.part")
    try:
        assert remote.size == tumor_108.stat().st_size and remote.etag
        layout = sparse.remote_layout(remote)
        print(f"\nS3 remote_layout: {remote.bytes_fetched} bytes in {remote.n_requests} ranges")
        local = tifflayout.file_layout(tumor_108)
        assert layout.meta_ranges == local.meta_ranges and len(layout.pages) == len(local.pages) == 9
        for a, b in zip(layout.pages, local.pages, strict=True):
            assert (a.width, a.height, a.tile_w, a.tile_h) == (b.width, b.height, b.tile_w, b.tile_h)
            assert np.array_equal(a.offsets, b.offsets) and np.array_equal(a.counts, b.counts)
        assert remote.bytes_fetched < 16 * sparse.MIB                   # aligned 1 MiB blocks around the IFDs
        _assert_fetched_bytes_are_the_files(remote, tumor_108)
    finally:
        remote.part.unlink(missing_ok=True)
