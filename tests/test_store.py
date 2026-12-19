import h5py
import numpy as np
import pytest

from camelyon_mil import store


def _write(path, jpeg=None):
    rng = np.random.default_rng(0)
    feats = {"phikon_raw": rng.normal(size=(5, 1024)), "phikon_hed": rng.normal(size=(4, 5, 1024))}
    store.write_slide(path, coords0=np.arange(10).reshape(5, 2), tile_size0=495.6, mpp0=0.25,
                      features=feats, thumbnail=np.zeros((8, 8, 3), np.uint8), tissue_mask=np.eye(8, dtype=bool),
                      attrs={"slide_id": "tumor_001", "metadata": {"manufacturer": "Hamamatsu"},
                             "n_tiles": np.int64(5), "level_mpp": np.float64(0.45)},
                      tiles_jpeg=jpeg)
    return feats


def test_round_trip(tmp_path):
    p = tmp_path / "tumor_001.h5"
    feats = _write(p, jpeg=[b"\xff\xd8a", b"\xff\xd8bb", b"\xff\xd8c", b"d", b"e"])
    assert store.is_complete(p)
    assert store.feature_names(p) == ["phikon_hed", "phikon_raw"]
    raw = store.read_features(p, "phikon_raw")
    assert raw.dtype == np.float16 and np.allclose(raw, feats["phikon_raw"], atol=1e-2)
    assert store.read_features(p, "phikon_hed").shape == (4, 5, 1024)
    coords, t = store.read_coords(p)
    assert coords.tolist()[1] == [2, 3] and t == 495.6
    assert store.read_coords_um(p).tolist()[1] == [0.5, 0.75]
    a = store.read_attrs(p)
    assert a["slide_id"] == "tumor_001" and a["metadata"]["manufacturer"] == "Hamamatsu" and a["n_tiles"] == 5
    assert store.read_tile_jpeg(p, 1) == b"\xff\xd8bb"
    thumb, mask = store.read_mask_and_thumbnail(p)
    assert thumb.shape == (8, 8, 3) and mask.dtype == bool and mask.sum() == 8


def test_an_unfinished_tmp_file_is_not_complete(tmp_path):
    p = tmp_path / "x.h5"
    store.tmp_path_for(p).write_bytes(b"garbage")
    assert not store.is_complete(p)


def test_a_corrupt_file_is_not_complete(tmp_path):
    p = tmp_path / "x.h5"
    p.write_bytes(b"not hdf5")
    assert not store.is_complete(p)


def test_rewriting_replaces_the_file(tmp_path):
    p = tmp_path / "x.h5"
    _write(p)
    _write(p)
    assert store.is_complete(p) and not store.tmp_path_for(p).exists()


def _write_failing(path):
    """Fails after every dataset is written: the last attr cannot be serialised."""
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=np.zeros((2, 2, 3), np.uint8),
                      tissue_mask=np.ones((2, 2), bool), attrs={"bad": object()})


def test_a_write_that_fails_midway_leaves_no_final_file(tmp_path):
    p = tmp_path / "x.h5"
    with pytest.raises(TypeError):
        _write_failing(p)
    assert not p.exists() and store.tmp_path_for(p).exists() and not store.is_complete(p)


def test_a_failed_rewrite_keeps_the_previous_complete_file(tmp_path):
    p = tmp_path / "x.h5"
    feats = _write(p)
    with pytest.raises(TypeError):
        _write_failing(p)
    assert store.is_complete(p)
    assert np.allclose(store.read_features(p, "phikon_raw"), feats["phikon_raw"], atol=1e-2)


def test_a_file_without_the_marker_is_not_complete(tmp_path):
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("coords0", data=np.zeros((1, 2), np.int64))
    assert not store.is_complete(p)


def _write_bad(path, **kw):
    args = dict(coords0=np.zeros((3, 2)), tile_size0=1.0, mpp0=0.25, features={"phikon_raw": np.zeros((3, 4))},
                thumbnail=np.zeros((2, 2, 3), np.uint8), tissue_mask=np.ones((2, 2), bool), attrs={})
    store.write_slide(path, **{**args, **kw})


@pytest.mark.parametrize("kw, match", [
    ({"features": {"phikon_raw": np.zeros((2, 4))}}, "tile axis"),
    ({"features": {"phikon_hed": np.zeros((4, 2, 4))}}, "tile axis"),
    ({"features": {"phikon_raw": np.zeros(3)}}, "tile axis"),
    ({"tiles_jpeg": [b"a", b"b"]}, "2 JPEG tiles for 3"),
    ({"features": {"phikon_raw": np.full((3, 4), 1e5)}}, "non-finite"),     # overflows fp16
    ({"features": {"phikon_raw": np.array([[0, 0, 0, np.nan]] * 3)}}, "non-finite"),
    ({"attrs": {"complete": True}}, "reserved"),
    ({"attrs": {"mpp0": 0.5}}, "reserved"),
    ({"attrs": {"tile_size0": 2.0}}, "reserved"),
])
def test_write_slide_refuses_a_broken_file_before_writing(tmp_path, kw, match):
    p = tmp_path / "x.h5"
    with pytest.raises(ValueError, match=match):
        _write_bad(p, **kw)
    assert list(tmp_path.iterdir()) == []
