import numpy as np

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
