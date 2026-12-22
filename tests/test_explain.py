"""Contributions, maps, galleries and clusters (SAP §7.7) on synthetic roots under tmp_path."""
import csv
import io

import numpy as np
import pytest
import torch
from helpers import evaluation_root
from PIL import Image

from camelyon_mil import cli, explain, manifest, mil, store
from camelyon_mil.config import MASK_METHOD, project_paths


def _jpeg(rgb) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), tuple(int(v) for v in rgb)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _png(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def _slide(path, n, feats, coords=None, thumb=(40, 80), tiles=None):
    coords = np.stack([np.arange(n) % 5 * 224, np.arange(n) // 5 * 224], 1) if coords is None else coords
    store.write_slide(path, coords0=coords, tile_size0=224.0, mpp0=0.5, features={"phikon_raw": feats},
                      thumbnail=np.full(thumb + (3,), 200, np.uint8), tissue_mask=np.ones(thumb, bool),
                      attrs={"mask_mpp": 16.0, "mask_method": MASK_METHOD},
                      tiles_jpeg=tiles if tiles is not None else [_jpeg((i * 7 % 256, 90, 160)) for i in range(n)])


def _root(tmp_path, ids=("test_001", "test_002"), n=12, feats=None, models=True):
    paths = project_paths(tmp_path / "repo")
    rng = np.random.default_rng(0)
    recs = [manifest.SlideRecord(s, "c16", "test", 1, s, f"k/{s}", 1, "m", "") for s in ids]
    recs.append(manifest.SlideRecord("normal_001", "c16", "train", 1, "normal_001", "k/n", 1, "m", "negative"))
    manifest.write_records(paths.manifest, recs)
    for j, s in enumerate(ids):
        f = rng.normal(size=(n, 1024)) if feats is None else feats[j]
        _slide(paths.features / "c16" / f"{s}.h5", len(f), f)
    if models:
        (paths.runs / "M").mkdir(parents=True)
        for k in range(5):
            torch.manual_seed(k)
            torch.save({"state_dict": mil.ABMIL(1024, "attention").state_dict()}, paths.runs / "M" / f"fold{k}.pt")
    return paths


def test_slide_contributions_sum_to_the_ensemble_logit():
    torch.manual_seed(0)
    models = [mil.ABMIL(16, "attention") for _ in range(3)]
    for m in models:
        torch.nn.init.normal_(m.classifier.bias, std=1.0)
    h = torch.randn(9, 16).half()
    res = explain.slide_contributions(models, h)
    assert res["contrib"].shape == res["attn"].shape == (9,)
    assert abs(res["contrib"].sum() - res["logit"]) < 1e-5
    assert res["logit"] == pytest.approx(float(mil.ensemble_logit(models, h)), abs=1e-6)
    assert res["attn"].sum() == pytest.approx(1.0, abs=1e-5)
    assert all(m.training for m in models)          # the mode is restored


def test_write_contributions_writes_one_file_per_test_slide_with_matching_coords(tmp_path):
    paths = _root(tmp_path)
    files = explain.write_contributions(paths)
    assert [f.name for f in files] == ["test_001.npz", "test_002.npz"]        # no training slide
    assert files[0].parent == paths.runs / "explain" / "contrib"
    for sid in ("test_001", "test_002"):
        z = explain.read_contributions(paths, sid)
        coords, size = store.read_coords(paths.features / "c16" / f"{sid}.h5")
        assert (z["coords0"] == coords).all() and float(z["tile_size0"]) == size
        assert float(z["mpp0"]) == 0.5 and float(z["mask_mpp"]) == 16.0
        assert z["contrib"].shape == (len(coords),) and abs(z["contrib"].sum() - float(z["logit"])) < 1e-4


def test_contribution_map_is_red_where_positive_and_blue_where_negative(tmp_path):
    h5 = tmp_path / "s.h5"
    i = np.arange(20)           # 4 columns x 5 rows of 7-pixel tiles exactly fill a 28 x 35 thumbnail
    _slide(h5, 20, np.zeros((20, 1024)), coords=np.stack([i % 4 * 224, i // 4 * 224], 1), thumb=(35, 28))
    contrib = np.where(i % 4 < 2, 1.0, -1.0)                              # the left two columns tumour-ward
    npz = dict(coords0=store.read_coords(h5)[0], tile_size0=224.0, mpp0=0.5, mask_mpp=16.0, contrib=contrib)
    img = _png(explain.contribution_map(h5, npz, tmp_path / "out" / "map.png"))
    w = img.shape[1]
    axes = img[:, : int(0.88 * w)]
    left, right = axes[:, : axes.shape[1] // 2], axes[:, axes.shape[1] // 2:]
    coloured = lambda a: a[np.abs(a[..., 0] - a[..., 2]) > 30]            # noqa: E731
    lc, rc = coloured(left), coloured(right)
    assert len(lc) > 100 and len(rc) > 100
    assert (lc[:, 0] > lc[:, 2]).mean() > 0.99 and (rc[:, 2] > rc[:, 0]).mean() > 0.99   # a seam pixel may blend


def test_gallery_shows_the_top_tiles_in_order(tmp_path):
    n = 12
    colours = [(20 * i, 255 - 20 * i, 128) for i in range(n)]
    h5 = tmp_path / "s.h5"
    _slide(h5, n, np.zeros((n, 1024)), tiles=[_jpeg(c) for c in colours])
    contrib = np.array([0.1, 0.9, -0.5, 0.3, 0.8, 0.2, 0.7, 0.0, 0.6, 0.5, 0.4, 1.0])
    npz = dict(coords0=store.read_coords(h5)[0], tile_size0=224.0, mpp0=0.5, mask_mpp=16.0, contrib=contrib)
    want = [11, 1, 4, 6, 8, 9, 10, 3]
    assert explain.top_tiles(contrib) == want
    img = _png(explain.gallery(h5, npz, tmp_path / "g.png"))
    hh, ww = img.shape[:2]
    for rank, i in enumerate(want):
        r, c = divmod(rank, 4)
        px = img[int((r + 0.55) / 2 * hh), int((c + 0.5) / 4 * ww)]
        nearest = int(np.argmin([np.abs(px - np.array(col)).sum() for col in colours]))
        assert nearest == i


def _blob_root(tmp_path):
    k, n = 8, 100
    rng = np.random.default_rng(3)
    ids = [f"test_{j:03d}" for j in range(16)]
    centres = np.zeros((k, 1024))
    centres[np.arange(k), np.arange(k) * 100] = 50.0
    feats = []
    for j in range(16):
        f = rng.normal(scale=0.3, size=(n, 1024))
        f[0] += centres[j % k]                       # tile 0 is the top contributor
        feats.append(f)
    paths = _root(tmp_path, ids=ids, feats=feats, models=False)
    for sid in ids:
        c = np.linspace(0.0, 0.5, n)
        c[0] = 5.0
        d = paths.runs / "explain" / "contrib"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{sid}.npz", coords0=store.read_coords(paths.features / "c16" / f"{sid}.h5")[0],
                 tile_size0=224.0, mpp0=0.5, mask_mpp=16.0, contrib=c, attn=c, logit=c.sum())
    return paths, ids, k


def test_clusters_recover_well_separated_blobs_and_are_deterministic(tmp_path):
    paths, ids, k = _blob_root(tmp_path)
    out = paths.runs / "explain"
    res = explain.clusters(paths, out / "clusters.png", out / "clusters.csv")
    assert res["n_tiles"] == 16                      # ceil(1 % of 100) = 1 tile per slide
    by_slide = {r["slide_id"]: r["cluster"] for r in res["rows"]}
    assert all(r["tile_index"] == 0 for r in res["rows"])
    assert len({by_slide[ids[j]] for j in range(16)}) == k
    for b in range(k):
        assert by_slide[ids[b]] == by_slide[ids[b + k]]
    with open(out / "clusters.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["cluster", "slide_id", "tile_index", "distance"] and len(rows) == 16
    assert (out / "clusters.png").stat().st_size > 0
    again = explain.clusters(paths, out / "c2.png", out / "c2.csv")
    assert again["rows"] == res["rows"] and (out / "c2.csv").read_text() == (out / "clusters.csv").read_text()


def test_cm_explain_maps_refuses_before_the_gate(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path, make_stamp=False)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-maps"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm explain-maps: ") and err.count("\n") == 1
    assert not (paths.runs / "explain").exists()


def test_cm_explain_maps_writes_the_outputs_once_the_gate_passes(tmp_path, monkeypatch, capsys):
    from camelyon_mil import evaluate

    paths, ids, _ = _blob_root(tmp_path)
    (paths.runs / "M").mkdir(parents=True)
    for j in range(5):
        torch.manual_seed(j)
        torch.save({"state_dict": mil.ABMIL(1024, "attention").state_dict()}, paths.runs / "M" / f"fold{j}.pt")
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {})
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-maps"]) == 0
    out = capsys.readouterr().out
    assert "16 slides" in out and "test_00" not in out
    base = paths.runs / "explain"
    assert all((base / "maps" / f"{s}.png").exists() and (base / "galleries" / f"{s}.png").exists() for s in ids)
    assert (base / "clusters.png").exists() and (base / "clusters.csv").exists()


def test_a_single_tile_slide_adds_exactly_one_tile_to_the_cluster_pool(tmp_path):
    paths, ids, k = _blob_root(tmp_path)
    sid = "test_single"
    rec = manifest.SlideRecord(sid, "c16", "test", 1, sid, "k/s", 1, "m", "")
    manifest.write_records(paths.manifest, [*manifest.read_records(paths.manifest), rec])
    f = np.zeros((1, 1024))
    f[0, 7] = 50.0
    _slide(paths.features / "c16" / f"{sid}.h5", 1, f, coords=np.zeros((1, 2), np.int64))
    np.savez(paths.runs / "explain" / "contrib" / f"{sid}.npz", coords0=np.zeros((1, 2), np.int64), tile_size0=224.0,
             mpp0=0.5, mask_mpp=16.0, contrib=np.array([0.3]), attn=np.array([1.0]), logit=0.3)
    out = paths.runs / "explain"
    res = explain.clusters(paths, out / "c.png", out / "c.csv")
    assert res["n_tiles"] == 17
    assert [r["tile_index"] for r in res["rows"] if r["slide_id"] == sid] == [0]


def test_fewer_pooled_tiles_than_clusters_is_a_clear_error(tmp_path):
    paths = _root(tmp_path, ids=("test_001", "test_002", "test_003"), n=12, models=False)
    for sid in ("test_001", "test_002", "test_003"):
        d = paths.runs / "explain" / "contrib"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{sid}.npz", coords0=np.zeros((12, 2), np.int64), tile_size0=224.0, mpp0=0.5, mask_mpp=16.0,
                 contrib=np.arange(12.0), attn=np.arange(12.0), logit=0.0)
    out = paths.runs / "explain"
    with pytest.raises(ValueError, match="3 top tiles are too few for 8 clusters"):
        explain.clusters(paths, out / "c.png", out / "c.csv")
    assert not (out / "c.csv").exists()


def test_explain_maps_takes_model_m_only():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["explain-maps", "--arm", "A-raw"])
    assert cli.build_parser().parse_args(["explain-maps"]).arm == "M"


def _models(paths):
    (paths.runs / "M").mkdir(parents=True, exist_ok=True)
    for j in range(5):
        torch.manual_seed(j)
        torch.save({"state_dict": mil.ABMIL(1024, "attention").state_dict()}, paths.runs / "M" / f"fold{j}.pt")


def test_explain_maps_leaves_out_a_recorded_technical_failure_and_refuses_an_unrecorded_gap(tmp_path, monkeypatch):
    from camelyon_mil import evaluate
    from camelyon_mil.features import FeatureSetError, failures_csv

    paths, ids, _ = _blob_root(tmp_path)
    _models(paths)
    gone = ids[3]
    (paths.features / "c16" / f"{gone}.h5").unlink()
    (paths.runs / "explain" / "contrib" / f"{gone}.npz").unlink()
    with pytest.raises(FeatureSetError):                           # no file and no record: not a technical failure
        explain.run(paths)
    failures_csv(paths, "c16").parent.mkdir(parents=True, exist_ok=True)
    failures_csv(paths, "c16").write_text(f"slide_id,stage,error,time\n{gone},download,'timeout',t\n")
    res = explain.run(paths)
    assert res["slides"] == 15 and res["technical_failures"] == 1
    base = paths.runs / "explain"
    assert not (base / "maps" / f"{gone}.png").exists() and (base / "maps" / f"{ids[0]}.png").exists()
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {})
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-maps"]) == 0


def test_cm_explain_maps_reports_a_feature_set_error_in_one_masked_line(tmp_path, monkeypatch, capsys):
    from camelyon_mil import evaluate
    from camelyon_mil.features import FeatureSetError

    paths = _root(tmp_path)
    monkeypatch.setattr(evaluate, "check_stamp2", lambda p: {})

    def boom(p, arm="M"):
        raise FeatureSetError("data/features/c16: normal_001.h5 is incomplete,\n tumor_002.h5 was made with mask x")
    monkeypatch.setattr(explain, "run", boom)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["explain-maps"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm explain-maps: FeatureSetError: ") and err.count("\n") == 1
    assert "normal_" not in err and "tumor_" not in err and "<slide>.h5 is incomplete" in err
