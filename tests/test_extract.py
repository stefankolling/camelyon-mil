import functools
import re
import subprocess

import numpy as np
import pytest
import torch
from helpers import StubEncoder, synthetic_he

import camelyon_mil
from camelyon_mil import config, extract, slide, stain, store, tiles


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
    assert n % 16 != 0                               # the padded last batch is exercised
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
    assert attrs["mask_method"] == config.MASK_METHOD == "clam_sat8_med7_min64_fill_16um"
    plan = extract.plan_slide(factory(None), allow_upsampling=True)
    assert 0 < plan.mask.mean() < 1
    assert attrs["mask_fraction"] == stats["mask_fraction"] == pytest.approx(plan.mask.mean())
    assert np.allclose(store.read_coords_um(out), coords * 4.0)
    params = stain.MacenkoParams(he=np.asarray(attrs["macenko"]["he"]), max_c=np.asarray(attrs["macenko"]["max_c"]))
    views = [stain.HedPerturbation(tuple(v["alpha"]), tuple(v["beta"])) for v in attrs["hed_views"]]
    mac_rows = store.read_features(out, "phikon_macenko")
    for j in [0, n // 2, n - 1]:                     # the variants follow the same tile order as the raw features
        x = torch.from_numpy(tiles.read_tile_direct(reader, *coords[j], t0, level).transpose(2, 0, 1).copy())[None]
        assert np.allclose(mac_rows[j], StubEncoder()(stain.macenko_apply(x, params))[0].numpy(), atol=2e-2)
        for v, p in enumerate(views):
            assert np.allclose(hed[v, j], StubEncoder()(p.apply(x))[0].numpy(), atol=2e-2), f"view {v}, tile {j}"
    assert attrs["mpp0"] == 4.0 and attrs["level_mpp"] == 4.0 and isinstance(attrs["metadata"], dict)
    assert attrs["phikon_revision"] == "stub-revision" and attrs["code_version"] == camelyon_mil.__version__
    assert re.fullmatch(r"[0-9a-f]{40}(\+dirty)?|unknown", attrs["code_commit"])
    assert attrs["code_commit"] == extract.code_commit() != "unknown"      # the tests run from the repository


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


def test_views_and_the_macenko_sample_are_seeded_by_the_slide_id(tmp_path, synthetic):
    _, factory = synthetic

    def run(slide_id, name):
        out = tmp_path / name
        extract.extract_slide("unused", slide_id, out, {"phikon": StubEncoder()}, _opts(with_views=True),
                              reader_factory=factory, device=torch.device("cpu"))
        return store.read_features(out, "phikon_hed"), store.read_attrs(out)

    h1, a1 = run("tumor_001", "a.h5")
    h2, a2 = run("tumor_001", "b.h5")
    _, a3 = run("tumor_002", "c.h5")
    assert np.array_equal(h1, h2) and a1["hed_views"] == a2["hed_views"] and a1["macenko"] == a2["macenko"]
    assert a1["hed_views"] != a3["hed_views"]


def test_spawned_workers_give_the_same_features(tmp_path, synthetic):
    _, factory = synthetic
    outs = []
    for workers in (0, 2):
        out = tmp_path / f"w{workers}.h5"
        opts = extract.ExtractOptions(num_workers=workers, batch_size=16, region_tiles=4, allow_upsampling=True)
        extract.extract_slide("unused", "tumor_001", out, {"phikon": StubEncoder()}, opts,
                              reader_factory=factory, device=torch.device("cpu"))
        outs.append(out)
    for name in ("phikon_raw", "phikon_macenko"):
        assert np.array_equal(store.read_features(outs[0], name), store.read_features(outs[1], name))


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


def test_a_tile_that_was_never_encoded_stops_the_write(tmp_path, synthetic, monkeypatch):
    _, factory = synthetic
    real = extract.fixed_batches
    monkeypatch.setattr(extract, "fixed_batches", lambda loader, bs: iter(list(real(loader, bs))[:-1]))
    out = tmp_path / "s.h5"
    with pytest.raises(RuntimeError, match="never encoded"):
        extract.extract_slide("unused", "tumor_001", out, {"phikon": StubEncoder()}, _opts(),
                              reader_factory=factory, device=torch.device("cpu"))
    assert not out.exists()


@pytest.mark.parametrize("key", ["n_tiles", "mpp0", "macenko", "mask_method", "mask_fraction"])
def test_extra_attrs_may_not_reuse_a_core_attr(tmp_path, synthetic, key):
    _, factory = synthetic
    with pytest.raises(ValueError, match="core attrs"):
        extract.extract_slide("unused", "tumor_001", tmp_path / "s.h5", {"phikon": StubEncoder()}, _opts(),
                              reader_factory=factory, device=torch.device("cpu"), extra_attrs={key: 1})
    assert not (tmp_path / "s.h5").exists()


def test_core_attrs_lists_every_attr_extraction_writes(tmp_path, synthetic, monkeypatch):
    _, factory = synthetic
    keys = set()
    for name, opts in (("a.h5", _opts(with_views=True, keep_jpeg=True)), ("b.h5", _opts())):
        extract.extract_slide("unused", "tumor_001", tmp_path / name, {"phikon": StubEncoder()}, opts,
                              reader_factory=factory, device=torch.device("cpu"), extra_attrs={"md5": "m"})
        keys |= set(store.read_attrs(tmp_path / name))

    def fail(*args, **kwargs):
        raise extract.StainEstimationError("x")

    monkeypatch.setattr(extract, "macenko_estimate", fail)
    extract.extract_slide("unused", "tumor_001", tmp_path / "c.h5", {"phikon": StubEncoder()}, _opts(),
                          reader_factory=factory, device=torch.device("cpu"))
    keys |= set(store.read_attrs(tmp_path / "c.h5"))
    assert keys - {"md5"} == extract.CORE_ATTRS


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   check=True, capture_output=True)


def test_git_commit_reads_head_and_marks_a_dirty_tree(tmp_path):
    assert extract.git_commit(tmp_path) == "unknown"                     # not a repository
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "commit", "-q", "-m", "a")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    assert extract.git_commit(tmp_path) == head
    (tmp_path / "a.py").write_text("x = 2\n")
    assert extract.git_commit(tmp_path) == head + "+dirty"


def test_an_encoder_without_a_revision_is_recorded_as_unknown(tmp_path, synthetic):
    _, factory = synthetic

    class NoRevision:
        name, dim = "stub", 6
        __call__ = StubEncoder.__call__
    extract.extract_slide("unused", "tumor_001", tmp_path / "s.h5", {"phikon": NoRevision()}, _opts(),
                          reader_factory=factory, device=torch.device("cpu"))
    assert store.read_attrs(tmp_path / "s.h5")["phikon_revision"] == "unknown"


@pytest.mark.parametrize("mpp0_y, refused", [(4.1, True), (3.9, True), (4.02, False)])
def test_extract_refuses_pixels_that_are_not_square(tmp_path, mpp0_y, refused):
    reader = slide.ArrayReader(synthetic_he(384, 576, seed=3), mpp0=4.0, n_levels=4, mpp0_y=mpp0_y)
    out = tmp_path / "s.h5"

    def run():
        return extract.extract_slide("unused", "tumor_001", out, {"phikon": StubEncoder()}, _opts(),
                                     reader_factory=lambda _: reader, device=torch.device("cpu"))

    if refused:
        with pytest.raises(extract.ResolutionError, match="not square"):
            run()
        assert not out.exists()
    else:
        assert run()["n_tiles"] > 0


def test_extract_at_a_real_scanner_resolution(tmp_path):
    """0.226 µm/px (Utrecht-like), 7 levels, no upsampling allowed: the path production takes."""
    reader = slide.ArrayReader(synthetic_he(3000, 4000, seed=5), mpp0=0.226, n_levels=7)
    out = tmp_path / "s.h5"
    opts = extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=4)
    assert not opts.allow_upsampling
    stats = extract.extract_slide("unused", "tumor_001", out, {"phikon": StubEncoder()}, opts,
                                  reader_factory=lambda _: reader, device=torch.device("cpu"))
    n = stats["n_tiles"]
    attrs = store.read_attrs(out)
    assert attrs["level"] == 1 and attrs["level_mpp"] == pytest.approx(0.452)
    coords, t0 = store.read_coords(out)
    assert t0 == pytest.approx(112 / 0.226) and attrs["mpp0"] == 0.226
    assert np.array_equal(store.read_coords_um(out), (coords.astype(np.float64) * 0.226).astype(np.float32))
    assert n > 10
    raw = store.read_features(out, "phikon_raw")
    for j in [0, n // 2, n - 1]:
        ref = tiles.read_tile_direct(reader, *coords[j], t0, 1)
        want = StubEncoder()(torch.from_numpy(ref.transpose(2, 0, 1).copy())[None])[0].numpy()
        assert np.allclose(raw[j], want, atol=2e-2), f"tile {j} is out of order"


def test_plan_slide_is_what_extraction_decides(tmp_path, synthetic):
    _, factory = synthetic
    out = tmp_path / "s.h5"
    extract.extract_slide("unused", "tumor_001", out, {"phikon": StubEncoder()}, _opts(), reader_factory=factory,
                          device=torch.device("cpu"))
    plan = extract.plan_slide(factory(None), allow_upsampling=True)
    attrs = store.read_attrs(out)
    assert (plan.level, plan.level_mpp, plan.mask_mpp) == (attrs["level"], attrs["level_mpp"], attrs["mask_mpp"])
    assert np.array_equal(store.read_coords(out)[0], plan.grid.coords0)
    thumb, mask = store.read_mask_and_thumbnail(out)
    assert np.array_equal(thumb, plan.thumb) and np.array_equal(mask, plan.mask)
    with pytest.raises(extract.ResolutionError):
        extract.plan_slide(factory(None))                         # 4 µm/px without upsampling
    with pytest.raises(extract.NoTissueError):
        extract.plan_slide(slide.ArrayReader(np.full((256, 256, 3), 255, np.uint8), mpp0=0.25))
