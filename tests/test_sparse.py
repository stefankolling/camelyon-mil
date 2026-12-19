import functools
import hashlib
import io
import logging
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
from helpers import serve, serve_file, synthetic_he, write_pyramid_tiff
from test_extract import StubEncoder

from camelyon_mil import bucket, extract, fetch, slide, sparse, store, tiles, tissue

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


def _assert_same_pages(layout: sparse.TiffLayout, path: Path):
    """The layout agrees with tifffile's own parse of the local file, and its meta ranges cover every IFD and every
    tag value that does not fit inline."""
    with tifffile.TiffFile(path) as tf:
        bigtiff = tf.is_bigtiff
        entry, count, inline = (20, 8, 8) if bigtiff else (12, 2, 4)
        assert layout.bigtiff == bigtiff and len(layout.pages) == len(tf.pages)
        need = [(0, 16 if bigtiff else 8)]
        for got, page in zip(layout.pages, tf.pages, strict=True):
            assert (got.width, got.height, got.tiled, got.tile_w, got.tile_h) == (
                page.imagewidth, page.imagelength, page.is_tiled, page.tilewidth, page.tilelength)
            assert np.array_equal(got.offsets, page.dataoffsets)
            assert np.array_equal(got.counts, page.databytecounts)
            need.append((page.offset, count + entry * len(page.tags) + inline))
            need += [(t.valueoffset, t.valuebytecount) for t in page.tags.values() if t.valuebytecount > inline]
    covered = sparse.Intervals()
    for a, n in layout.meta_ranges:
        covered.add(a, a + n)
    assert covered.missing([(a, a + n - 1) for a, n in need]) == []


def _assert_fetched_bytes_are_the_files(remote: sparse.RemoteFile, path: Path):
    with open(remote.part, "rb") as got, open(path, "rb") as want:
        for a, b in remote.fetched.spans():
            got.seek(a)
            want.seek(a)
            assert got.read(b - a) == want.read(b - a), f"bytes {a}-{b}"


@pytest.mark.parametrize("bigtiff", [True, False])
def test_remote_layout_equals_tifffiles_local_parse(tmp_path, monkeypatch, bigtiff):
    monkeypatch.setattr(sparse, "_BLOCK", 4 * KIB)                 # many blocks: reads straddle their edges
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(768, 1024, seed=1), 0.25, levels=3, bigtiff=bigtiff)
    with serve_file(path) as (url, st):
        remote = _remote(url, tmp_path / "s.part")
        layout = sparse.remote_layout(remote)
    _assert_same_pages(layout, path)
    assert layout.meta_ranges == sparse.file_layout(path).meta_ranges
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


def test_a_fetch_error_that_tifffile_carried_on_from_still_fails_the_parse(tmp_path):
    """tifffile 2026.12 catches an OSError (NetworkUnavailable, HTTPError) while it counts the pages of the IFD
    chain, logs "corrupted tag list of page 2" and ends the chain there. The stream keeps the error, and the parse
    raises it even though tifffile returned normally."""
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(512, 512, seed=1), 0.25, levels=3)

    class Recorded(io.FileIO):
        error = fetch.NetworkUnavailable("no data for 1800 s")

    with Recorded(path, "r") as fh, pytest.raises(fetch.NetworkUnavailable):
        sparse._parse_layout(fh, path.stat().st_size)


def _layout_page(w, h, tile=512):
    n = -(-w // tile) * -(-h // tile)
    return sparse.PageLayout(w, h, True, tile, tile, np.arange(n, dtype=np.int64), np.ones(n, np.int64))


def test_levels_map_to_pages_exactly_or_for_philips_through_the_tile_padding():
    # tumor_108: Philips pads levels to whole tiles (31744 × 27136 on disk), OpenSlide clips them (31744 × 26880)
    pages = (_layout_page(63488, 53760), _layout_page(31744, 27136), _layout_page(496 + 16, 420 + 92))
    layout = sparse.TiffLayout(0, True, pages, ())
    dims = [(63488, 53760), (31744, 26880), (496, 420)]
    assert sparse._map_levels(dims, layout, "philips") == list(pages)
    with pytest.raises(sparse.SparseLayoutError, match="level 1"):
        sparse._map_levels(dims, layout, "generic-tiff")        # generic TIFF levels are their pages exactly
    with pytest.raises(sparse.SparseLayoutError, match="level 1"):  # padded by a whole tile: not this level's page
        sparse._map_levels([(63488, 53760), (31744, 26624)], layout, "philips")
    twins = sparse.TiffLayout(0, True, pages + (_layout_page(31744, 27136),), ())
    with pytest.raises(sparse.SparseLayoutError, match="2 tiled TIFF pages"):
        sparse._map_levels(dims, twins, "philips")
    strips = sparse.TiffLayout(0, True, (sparse.PageLayout(512, 512, False, 0, 0, np.zeros(1), np.ones(1)),), ())
    with pytest.raises(sparse.SparseLayoutError, match="0 tiled"):
        sparse._map_levels([(512, 512)], strips, "generic-tiff")


def _copy_ranges(src: Path, dst: Path, ranges):
    """A sparse copy of src by hand: the file's size, with only the given (offset, length) ranges filled in."""
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.truncate(src.stat().st_size)
        for a, n in ranges:
            fin.seek(a)
            fout.seek(a)
            fout.write(fin.read(n))
    return dst


def test_the_tiles_of_a_box_include_those_openslide_decodes_at_a_fractional_downsample(tmp_path):
    src = write_pyramid_tiff(tmp_path / "odd.tif", synthetic_he(1029, 1539, seed=5), 0.25, levels=3)
    layout = sparse.file_layout(src)
    full = slide.open_slide(src)
    ds = full.level_downsamples[1]
    assert ds != int(ds)                                   # 1539 / 769 and 1029 / 514: OpenSlide averages them
    page = layout.pages[1]

    def read(path, box):
        lx, ly, w, h = box
        r = slide.open_slide(path)
        try:
            return r.read_region(int(round(lx * ds)), int(round(ly * ds)), 1, w, h)
        finally:
            r.close()

    for k, box in enumerate([(256, 256, 100, 100), (10, 10, 246, 246), (0, 0, 256, 256), (300, 200, 212, 56),
                             (500, 250, 269, 264)]):
        copy = _copy_ranges(src, tmp_path / f"c{k}.tif", [*layout.meta_ranges, *sparse._box_tiles([box], page)])
        assert np.array_equal(read(copy, box), read(src, box)), box
    # The integer columns lx // tw .. (lx + w - 1) // tw alone miss one: OpenSlide starts at round(256 ds) / ds < 256
    tw, nx = page.tile_w, page.tiles_across
    only = [(int(page.offsets[nx + 1]), int(page.counts[nx + 1]))]                 # tile (1, 1)
    with pytest.raises(openslide.OpenSlideError, match="Not a JPEG"):
        read(_copy_ranges(src, tmp_path / "int.tif", [*layout.meta_ranges, *only]), (tw, tw, 100, 100))
    full.close()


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
    page = sparse.file_layout(pair.src).pages[1]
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

    monkeypatch.setattr(sparse, "_map_levels", fail)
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
    with pytest.raises(error):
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
        whole = tmp_path / "w.tif"
        whole.write_bytes(small.src.read_bytes())                   # e.g. the kept tumor_108
        seen = (st.heads, st.gets)
        assert sparse.fetch_sparse(url, whole, expected_md5=small.md5) == whole
        assert (st.heads, st.gets) == seen
        assert sparse.read_sidecar(whole) == {"fetch": "whole", "md5_verified": True}
        whole.write_bytes(b"stale")                                 # a file that is not the slide: replaced
        sparse.fetch_sparse(url, whole, expected_md5=small.md5)
        assert sparse.read_sidecar(whole)["fetch"] == "range" and whole.stat().st_size == small.src.stat().st_size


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


def _at_the_tile_phase(monkeypatch, action):
    real = sparse._box_tiles

    def wrapped(*args):
        action()
        return real(*args)

    monkeypatch.setattr(sparse, "_box_tiles", wrapped)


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
def test_a_cancel_mid_fetch_raises_download_cancelled_and_leaves_nothing(small, tmp_path, monkeypatch, phase):
    monkeypatch.setattr(sparse, "_BLOCK", SMALL_BLOCK)
    cancel = threading.Event()
    if phase == "metadata":                    # inside tifffile's parse, through HttpRangeFile
        _after_first_range(monkeypatch, cancel.set)
    else:
        _at_the_tile_phase(monkeypatch, cancel.set)
    with serve_file(small.src) as (url, _):
        t0 = time.monotonic()
        with pytest.raises(fetch.DownloadCancelled):
            sparse.fetch_sparse(url, tmp_path / "s.tif", cancel=cancel)
    assert time.monotonic() - t0 < 5 and _leftovers(tmp_path) == []


def test_fetch_attrs_without_a_sidecar_say_whole_and_verified(tmp_path):
    assert sparse.fetch_attrs(tmp_path / "s.tif") == {"fetch": "whole", "md5_verified": True}


# ---------------------------------------------------------------- the real slide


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
        local = sparse.file_layout(tumor_108)
        assert layout.meta_ranges == local.meta_ranges and len(layout.pages) == len(local.pages) == 9
        for a, b in zip(layout.pages, local.pages, strict=True):
            assert (a.width, a.height, a.tile_w, a.tile_h) == (b.width, b.height, b.tile_w, b.tile_h)
            assert np.array_equal(a.offsets, b.offsets) and np.array_equal(a.counts, b.counts)
        assert remote.bytes_fetched < 16 * sparse.MIB                   # aligned 1 MiB blocks around the IFDs
        _assert_fetched_bytes_are_the_files(remote, tumor_108)
    finally:
        remote.part.unlink(missing_ok=True)
