import functools

import numpy as np
import pytest
import torch
from helpers import synthetic_he

from camelyon_mil import extract, slide, store, tiles


class StubEncoder:
    """Mean and standard deviation per colour channel: cheap, and sensitive to every pixel."""
    name = "stub"
    dim = 6

    def __call__(self, x_uint8):
        x = x_uint8.float().cpu() / 255
        return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], 1)


def _factory(img, mpp0, _path=None):
    return slide.ArrayReader(img, mpp0=mpp0, n_levels=4)


@pytest.fixture
def synthetic():
    img = synthetic_he(384, 576, seed=3)
    return img, functools.partial(_factory, img, 4.0)


def _opts(**kw):
    return extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=4, allow_upsampling=True, **kw)


def test_extract_writes_every_variant_with_correct_tile_order(tmp_path, synthetic):
    img, factory = synthetic
    out = tmp_path / "s.h5"
    stats = extract.extract_slide("unused", "tumor_999", out, {"phikon": StubEncoder()},
                                  _opts(with_views=True, keep_jpeg=True), reader_factory=factory,
                                  device=torch.device("cpu"), extra_attrs={"md5": "abc"})
    assert store.is_complete(out)
    n = stats["n_tiles"]
    assert n > 20 and stats["macenko_error"] == ""
    assert {"phikon_raw", "macenko", "hed", "jpeg", "read_wait"} <= set(stats["timings"])
    assert set(store.feature_names(out)) == {"phikon_raw", "phikon_macenko", "phikon_hed"}
    assert store.read_features(out, "phikon_hed").shape == (4, n, 6)
    reader = factory(None)
    coords, t0 = store.read_coords(out)
    raw = store.read_features(out, "phikon_raw")
    level = slide.pick_level(reader, 0.5)
    for j in [0, n // 2, n - 1]:
        ref = tiles.read_tile_direct(reader, *coords[j], t0, level)
        want = StubEncoder()(torch.from_numpy(ref.transpose(2, 0, 1).copy())[None])[0].numpy()
        assert np.allclose(raw[j], want, atol=2e-2), f"tile {j} is out of order"
    hed = store.read_features(out, "phikon_hed")
    assert not np.allclose(hed[0], hed[1])          # views differ
    assert store.read_tile_jpeg(out, n - 1)[:2] == b"\xff\xd8"
    attrs = store.read_attrs(out)
    assert attrs["n_tiles"] == n and len(attrs["hed_views"]) == 4 and "macenko" in attrs
    assert attrs["md5"] == "abc" and attrs["macenko_failed"] is False
    assert np.allclose(store.read_coords_um(out), coords * 4.0)


def test_a_failed_macenko_estimate_falls_back_to_raw(tmp_path, synthetic, monkeypatch):
    _, factory = synthetic

    def fail(*args, **kwargs):
        raise extract.StainEstimationError("only 12 stained pixels")

    monkeypatch.setattr(extract, "macenko_estimate", fail)
    out = tmp_path / "s.h5"
    stats = extract.extract_slide("unused", "normal_999", out, {"phikon": StubEncoder()}, _opts(),
                                  reader_factory=factory, device=torch.device("cpu"))
    assert stats["macenko_error"] == "only 12 stained pixels"
    assert np.array_equal(store.read_features(out, "phikon_macenko"), store.read_features(out, "phikon_raw"))
    assert store.read_attrs(out)["macenko_failed"] is True


def test_extract_without_views_or_jpeg(tmp_path, synthetic):
    _, factory = synthetic
    out = tmp_path / "s.h5"
    extract.extract_slide("unused", "patient_000_node_0", out, {"phikon": StubEncoder()}, _opts(),
                          reader_factory=factory, device=torch.device("cpu"))
    assert set(store.feature_names(out)) == {"phikon_raw", "phikon_macenko"}
    with pytest.raises(KeyError):
        store.read_tile_jpeg(out, 0)


def test_extract_raises_on_a_blank_slide(tmp_path):
    blank = functools.partial(_factory, np.full((256, 256, 3), 255, np.uint8), 4.0)
    with pytest.raises(extract.NoTissueError):
        extract.extract_slide("unused", "x", tmp_path / "x.h5", {"phikon": StubEncoder()}, _opts(),
                              reader_factory=blank, device=torch.device("cpu"))
    assert not (tmp_path / "x.h5").exists()


def test_extract_refuses_a_slide_coarser_than_the_encoder_input(tmp_path, synthetic):
    _, factory = synthetic                       # 4 µm/px: every level is coarser than 0.5 µm/px
    opts = extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=4)
    with pytest.raises(extract.ResolutionError):
        extract.extract_slide("unused", "x", tmp_path / "x.h5", {"phikon": StubEncoder()}, opts,
                              reader_factory=factory, device=torch.device("cpu"))
    assert not (tmp_path / "x.h5").exists()


def test_encode_jpeg_returns_a_jpeg():
    tile = torch.zeros((3, 224, 224), dtype=torch.uint8)
    assert extract.encode_jpeg(tile)[:2] == b"\xff\xd8"
