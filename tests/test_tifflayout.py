import contextlib
import dataclasses
from pathlib import Path

import numpy as np
import openslide
import pytest
import tifffile
from helpers import synthetic_he, write_pyramid_tiff

from camelyon_mil import slide, tifflayout
from camelyon_mil.tifflayout import PageLayout, SparseLayoutError, TiffLayout


def _covers(ranges, need) -> bool:
    """Every (offset, length) of `need` lies inside the union of the (offset, length) `ranges`."""
    have = np.zeros(max(a + n for a, n in [*ranges, *need]) + 1, bool)
    for a, n in ranges:
        have[a:a + n] = True
    return all(have[a:a + n].all() for a, n in need)


@pytest.mark.parametrize("bigtiff", [True, False])
def test_file_layout_equals_tifffiles_parse_and_covers_every_directory_and_tag_value(tmp_path, bigtiff):
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(768, 1024, seed=1), 0.25, levels=3, bigtiff=bigtiff)
    layout = tifflayout.file_layout(path)
    with tifffile.TiffFile(path) as tf:
        entry, count, inline = (20, 8, 8) if bigtiff else (12, 2, 4)
        assert layout.bigtiff == bigtiff and layout.size == path.stat().st_size and len(layout.pages) == 3
        need = [(0, 16 if bigtiff else 8)]
        for got, page in zip(layout.pages, tf.pages, strict=True):
            assert (got.width, got.height, got.tiled, got.tile_w, got.tile_h, got.compression) == (
                page.imagewidth, page.imagelength, page.is_tiled, page.tilewidth, page.tilelength, 7)
            assert np.array_equal(got.offsets, page.dataoffsets)
            assert np.array_equal(got.counts, page.databytecounts)
            need.append((page.offset, count + entry * len(page.tags) + inline))
            need += [(t.valueoffset, t.valuebytecount) for t in page.tags.values() if t.valuebytecount > inline]
    assert _covers(layout.meta_ranges, need)


def test_a_file_that_is_not_a_tiff_or_whose_tiles_pass_its_end_raises_sparse_layout_error(tmp_path):
    gif = tmp_path / "x.gif"
    gif.write_bytes(b"GIF89a" + bytes(5000))
    with pytest.raises(SparseLayoutError, match="tifffile"):
        tifflayout.file_layout(gif)
    path = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(512, 512, seed=1), 0.25, levels=2)
    cut = tmp_path / "cut.tif"
    cut.write_bytes(path.read_bytes()[:-1000])                         # the last tiles end past the file's end
    with pytest.raises(SparseLayoutError, match="do not fit"):
        tifflayout.file_layout(cut)


def _layout_page(w, h, tile=512):
    n = -(-w // tile) * -(-h // tile)
    return PageLayout(w, h, True, tile, tile, np.arange(n, dtype=np.int64), np.ones(n, np.int64), 7)


def test_levels_map_to_pages_exactly_or_for_philips_through_the_tile_padding():
    # tumor_108: Philips pads levels to whole tiles (31744 × 27136 on disk), OpenSlide clips them (31744 × 26880)
    pages = (_layout_page(63488, 53760), _layout_page(31744, 27136), _layout_page(496 + 16, 420 + 92))
    layout = TiffLayout(0, True, pages, ())
    dims = [(63488, 53760), (31744, 26880), (496, 420)]
    assert tifflayout.map_levels(dims, layout, "philips") == list(pages)
    with pytest.raises(SparseLayoutError, match="level 1"):
        tifflayout.map_levels(dims, layout, "generic-tiff")        # generic TIFF levels are their pages exactly
    with pytest.raises(SparseLayoutError, match="level 1"):         # padded by a whole tile: not this level's page
        tifflayout.map_levels([(63488, 53760), (31744, 26624)], layout, "philips")
    twins = TiffLayout(0, True, pages + (_layout_page(31744, 27136),), ())
    with pytest.raises(SparseLayoutError, match="2 tiled TIFF pages"):
        tifflayout.map_levels(dims, twins, "philips")
    strips = TiffLayout(0, True, (PageLayout(512, 512, False, 0, 0, np.zeros(1), np.ones(1), 7),), ())
    with pytest.raises(SparseLayoutError, match="0 tiled"):
        tifflayout.map_levels([(512, 512)], strips, "generic-tiff")


_P80_LEVELS = [(155136, 78336), (77568, 39168), (38784, 19584), (19392, 9792), (9696, 4896), (4848, 2448),
               (2424, 1224), (1212, 612), (606, 306), (303, 153)]
_P80_PAGES = [(155136, 78336), (77824, 39424), (38912, 19968), (19456, 9728), (9728, 5120), (5120, 2560),
              (2560, 1536), (1536, 1024), (1024, 512), (512, 512)]


def _p80_layout(pages=_P80_PAGES, extra_tiled=()):
    tiled = tuple(_layout_page(w, h) for w, h in [*pages, *extra_tiled])
    strips = PageLayout(1756, 801, False, 0, 0, np.zeros(1), np.ones(1), 7)
    return tiled, TiffLayout(0, True, (*tiled, strips), ())


def test_philips_pages_a_little_smaller_than_their_level_map_in_file_order():
    # patient_080_node_2: level 3 is 19392 × 9792, its page 19456 × 9728 (64 px wider, 64 px shorter)
    tiled, layout = _p80_layout()
    assert tifflayout.map_levels(_P80_LEVELS, layout, "philips") == list(tiled)
    with pytest.raises(SparseLayoutError, match="level 1"):
        tifflayout.map_levels(_P80_LEVELS, layout, "generic-tiff")


def test_the_order_rule_refuses_a_page_a_whole_tile_off_or_a_tiled_page_too_many():
    pages = [*_P80_PAGES]
    pages[3] = (19456, 9728 - 512)
    _, short = _p80_layout(pages)
    with pytest.raises(SparseLayoutError, match="order rule"):
        tifflayout.map_levels(_P80_LEVELS, short, "philips")
    _, more = _p80_layout(extra_tiled=[(300, 300)])
    with pytest.raises(SparseLayoutError, match="11 tiled pages for 10 levels"):
        tifflayout.map_levels(_P80_LEVELS, more, "philips")


def test_an_ambiguous_size_match_on_a_philips_slide_is_resolved_by_file_order():
    twins = (_layout_page(1000, 1000), _layout_page(1000, 1000))
    layout = TiffLayout(0, True, twins, ())
    assert tifflayout.map_levels([(1000, 1000), (500, 500)], layout, "philips") == list(twins)
    with pytest.raises(SparseLayoutError, match="2 tiled TIFF pages"):
        tifflayout.map_levels([(1000, 1000), (500, 500)], layout, "generic-tiff")


def test_a_philips_size_match_that_disagrees_with_the_order_rule_is_refused_naming_both_mappings():
    # pages in file order 600, 1000; levels 1000, 600: by size [1, 0], by order [0, 1], both within a tile
    layout = TiffLayout(0, True, (_layout_page(600, 600), _layout_page(1000, 1000)), ())
    with pytest.raises(SparseLayoutError, match=r"disagree.*\[1, 0\].*\[0, 1\]"):
        tifflayout.map_levels([(1000, 1000), (600, 600)], layout, "philips")
    assert len(tifflayout.map_levels([(1000, 1000), (600, 600)], layout, "generic-tiff")) == 2   # no cross-check there


def test_box_tiles_on_a_page_shorter_than_its_level_stays_inside_the_pages_grid():
    page = _layout_page(19456, 9728)                     # 38 × 19 tiles; the level is 9792 px high: 20 rows
    got = tifflayout.box_tiles([(0, 9792 - 64, 19392, 64)], page)
    assert page.tiles_down == 19
    assert got and len(got) <= page.tiles_across
    assert all(0 <= o < len(page.offsets) for o, _ in got)           # offsets here are the tile indices
    assert all(o // page.tiles_across == page.tiles_down - 1 for o, _ in got)   # only the last row of the page


def copy_ranges(src: Path, dst: Path, ranges) -> Path:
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
    layout = tifflayout.file_layout(src)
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
        copy = copy_ranges(src, tmp_path / f"c{k}.tif", [*layout.meta_ranges, *tifflayout.box_tiles([box], page)])
        assert np.array_equal(read(copy, box), read(src, box)), box
    # The integer columns lx // tw .. (lx + w - 1) // tw alone miss one: OpenSlide starts at round(256 ds) / ds < 256
    tw, nx = page.tile_w, page.tiles_across
    only = [(int(page.offsets[nx + 1]), int(page.counts[nx + 1]))]                 # tile (1, 1)
    with pytest.raises(openslide.OpenSlideError, match="Not a JPEG"):
        read(copy_ranges(src, tmp_path / "int.tif", [*layout.meta_ranges, *only]), (tw, tw, 100, 100))
    full.close()


def test_covered_bytes_and_partial_tiles_agree_with_a_byte_map():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        counts = rng.integers(0, 30, n).astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts[:-1] + rng.integers(0, 5, n - 1))]).astype(np.int64)
        page = PageLayout(n, 1, True, 1, 1, offsets, counts, 7)
        have = np.zeros(int(offsets[-1] + counts[-1]) + 40, bool)
        spans, pos = [], int(rng.integers(0, 5))
        while pos < len(have):                                           # sorted, disjoint [a, b)
            b = pos + int(rng.integers(1, 15))
            spans.append((pos, b))
            have[pos:b] = True
            pos = b + int(rng.integers(1, 15))
        want = np.array([have[o:o + c].sum() for o, c in zip(offsets, counts, strict=True)])
        assert np.array_equal(tifflayout.covered_bytes(page, spans), want)
        assert list(tifflayout.partial_tiles(page, spans)) == [i for i in range(n) if 0 < want[i] < counts[i]]
    page = PageLayout(2, 1, True, 1, 1, np.array([0, 10]), np.array([10, 10]), 7)
    assert list(tifflayout.covered_bytes(page, [])) == [0, 0]


def test_a_partly_present_tile_decodes_silently_with_wrong_pixels(tmp_path):
    """Why the fetch completes partial tiles: OpenSlide refuses an absent tile, but not one cut short."""
    src = write_pyramid_tiff(tmp_path / "s.tif", synthetic_he(1024, 1024, seed=4), 0.25, levels=2)
    layout = tifflayout.file_layout(src)
    page = layout.pages[0]
    i = int(np.argmax(page.counts))
    o, n = int(page.offsets[i]), int(page.counts[i])
    col, row = i % page.tiles_across, i // page.tiles_across
    x, y = col * page.tile_w, row * page.tile_h

    def read(path):
        with contextlib.closing(slide.open_slide(path)) as r:
            return r.read_region(x, y, 0, page.tile_w, page.tile_h)

    half = copy_ranges(src, tmp_path / "half.tif", [*layout.meta_ranges, (o, n // 2)])
    assert not np.array_equal(read(half), read(src))                       # no error, other pixels
    with pytest.raises(openslide.OpenSlideError, match="Not a JPEG"):
        read(copy_ranges(src, tmp_path / "none.tif", list(layout.meta_ranges)))


def test_a_level_in_a_compression_that_may_decode_an_absent_tile_is_refused(tmp_path):
    """The sparse copy's invariant needs a decoder that refuses an all-zero tile. JPEG does; an uncompressed tile of
    zeros decodes silently, as black. map_levels refuses such a page, so the fetch falls back to the whole file."""
    dims = [(1024, 1024), (512, 512)]
    for compression in (1, 5, 8, 34712):                    # none, LZW, Deflate, JPEG 2000 (not Aperio's)
        pages = (_layout_page(1024, 1024), dataclasses.replace(_layout_page(512, 512), compression=compression))
        with pytest.raises(SparseLayoutError, match=f"level 1: TIFF compression {compression}, not JPEG"):
            tifflayout.map_levels(dims, TiffLayout(0, True, pages, ()), "generic-tiff")
    for compression in (7, 33003, 33005):
        pages = tuple(dataclasses.replace(_layout_page(*d), compression=compression) for d in dims)
        assert tifflayout.map_levels(dims, TiffLayout(0, True, pages, ()), "generic-tiff") == list(pages)
    src = write_pyramid_tiff(tmp_path / "raw.tif", synthetic_he(512, 512, seed=4), 0.25, levels=2, compression=None)
    layout = tifflayout.file_layout(src)
    assert [p.compression for p in layout.pages] == [1, 1]
    none = copy_ranges(src, tmp_path / "none.tif", list(layout.meta_ranges))     # no tile at all
    with contextlib.closing(slide.open_slide(none)) as r:
        assert (r.read_region(0, 0, 0, 256, 256) == 0).all()                    # no error: black pixels
    with contextlib.closing(slide.open_slide(src)) as r:
        assert (r.read_region(0, 0, 0, 256, 256) != 0).any()
