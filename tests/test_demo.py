"""The demo (demo/core.py, demo/app.py) and `cm demo-assets` (release/space/): synthetic data under tmp_path. gradio is
never imported and Phikon-v2 is never downloaded: the encoder is a stub."""
import ast
import csv
import importlib
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import evaluation_root
from PIL import Image

from camelyon_mil import cli, config, encoders, evaluate, manifest, package, store
from camelyon_mil.config import MASK_METHOD, Paths

DEMO = Path(__file__).resolve().parents[1] / "demo"
UV_LOCK = DEMO.parent / "uv.lock"


def locked(name: str) -> str:
    """The version uv.lock pins for a package (the lock the tests run on, whether or not the demo group is
    installed)."""
    pkgs = tomllib.loads(UV_LOCK.read_text())["package"]
    return next(p["version"] for p in pkgs if p["name"] == name)
GATE = {"stamp_commit": "c0ffee1234567890c0ffee1234567890c0ffee12", "stamp_created": "x", "code_changed": False,
        "reason": None, "changes": [], "diffstat": ""}
IDS = ("test_001", "test_002", "test_003")
CLASSES = {"test_001": "negative", "test_002": "micro", "test_003": "macro"}


@pytest.fixture
def core(monkeypatch):
    monkeypatch.syspath_prepend(str(DEMO))
    return importlib.import_module("core")


@pytest.fixture
def app(monkeypatch, core):
    return importlib.import_module("app")


def tissue_image(w, h, seed=0, stained=True):
    """Pink stained 'tissue' with texture on white; stained=False is plain glass."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    if stained:
        img[...] = np.stack([220 + rng.integers(-8, 8, (h, w)), 120 + rng.integers(-8, 8, (h, w)),
                             170 + rng.integers(-8, 8, (h, w))], -1).astype(np.uint8)
    return Image.fromarray(img)


# --- the tiler -------------------------------------------------------------------------------------------------------

def test_the_tiler_gives_two_by_two_tiles_for_1000_px_at_a_quarter_micrometre(core):
    r = core.tile_region(tissue_image(1000, 1000), 0.25)
    assert (r["rows"], r["cols"], r["n_grid"]) == (2, 2, 4)
    assert r["tiles"].shape == (4, 3, 224, 224) and r["tiles"].dtype == np.uint8
    assert r["image"].shape == (448, 448, 3) and r["coords"].tolist() == [[0, 0], [224, 0], [0, 224], [224, 224]]


def test_partial_edge_tiles_are_dropped_and_half_micrometre_input_is_not_resampled(core):
    img = tissue_image(700, 460)                     # 3 x 2 whole tiles, 28 px and 12 px left over
    r = core.tile_region(img, 0.5)
    assert (r["rows"], r["cols"]) == (2, 3)
    assert np.array_equal(r["image"], np.asarray(img)[:448, :672])      # no resampling at 0.5 um/px


def test_a_region_over_400_tiles_is_refused_and_a_smaller_one_than_a_tile_too(core):
    with pytest.raises(core.DemoError, match="limit is 400"):
        core.tile_region(tissue_image(224 * 21, 224 * 20), 0.5)          # 420 tiles
    assert core.tile_region(tissue_image(224 * 20, 224 * 20), 0.5)["n_grid"] == 400
    with pytest.raises(core.DemoError, match="smaller than one tile"):
        core.tile_region(tissue_image(100, 100), 0.5)
    with pytest.raises(core.DemoError, match="positive"):
        core.tile_region(tissue_image(500, 500), 0)


def test_glass_gives_a_message_not_tiles(core):
    with pytest.raises(core.NoTissueError, match="no tissue"):
        core.tile_region(tissue_image(500, 500, stained=False), 0.5)


def test_only_tiles_with_enough_tissue_are_kept(core):
    img = np.full((448, 448, 3), 255, np.uint8)
    img[:, :224] = (220, 120, 170)                   # the left column of tiles is tissue, the right is glass
    r = core.tile_region(Image.fromarray(img), 0.5)
    assert r["coords"].tolist() == [[0, 0], [0, 224]] and r["tiles"].shape[0] == 2
    assert r["fraction"].tolist() == [[1.0, 0.0], [1.0, 0.0]]


def test_the_tissue_mask_is_the_projects_rule_on_a_reduced_image(core):
    from camelyon_mil import tissue

    rng = np.random.default_rng(3)
    img = np.full((448, 672, 3), 255, np.uint8)
    img[40:300, 60:500] = (225, 140, 190)
    img[100:140, 100:160] = 255                      # a hole inside the tissue: filled by both
    img[400:420, 600:620] = (230, 150, 200)          # a speck under 64 mask pixels: removed by both
    img = np.clip(img.astype(int) + rng.integers(-6, 6, img.shape), 0, 255).astype(np.uint8)
    ours = core.tissue_mask(img)
    reduced = np.asarray(Image.fromarray(img).reduce(32))
    theirs = tissue.tissue_mask(reduced, config.SAT_THRESHOLD, config.MEDIAN_PX, config.MIN_OBJECT_PX)
    assert ours.shape == theirs.shape == (14, 21)
    assert (ours != theirs).mean() <= 0.02           # float32 saturation versus ours, scipy's edge rule
    assert ours[3:9, 3:15].all() and not ours[12:, 18:].any()


# --- the copied constants and the encoder pipeline -------------------------------------------------------------------

def test_every_copied_constant_equals_the_projects_value(core):
    pairs = {"TILE_PX": config.TILE_PX, "TARGET_MPP": config.TARGET_MPP, "MIN_TISSUE_FRACTION":
             config.MIN_TISSUE_FRACTION, "MASK_UM_PER_PX": config.MASK_UM_PER_PX, "SAT_THRESHOLD":
             config.SAT_THRESHOLD, "MEDIAN_PX": config.MEDIAN_PX, "MIN_OBJECT_PX": config.MIN_OBJECT_PX,
             "MAP_ALPHA": config.MAP_ALPHA, "PHIKON_REPO": config.PHIKON_REPO, "PHIKON_REVISION":
             config.PHIKON_REVISION, "IMAGENET_MEAN": encoders.IMAGENET_MEAN, "IMAGENET_STD": encoders.IMAGENET_STD}
    for name, value in pairs.items():
        assert getattr(core, name) == value, name


def test_the_preprocessing_and_the_cls_token_match_the_projects_encoder(core):
    torch.manual_seed(0)
    x = torch.randint(0, 256, (5, 3, 224, 224), dtype=torch.uint8)
    assert torch.equal(core.imagenet_normalise(x), encoders.imagenet_normalise(x, torch.float32))

    class Stub(torch.nn.Module):
        def forward(self, pixel_values):
            n = pixel_values.shape[0]
            tokens = torch.stack([pixel_values.mean((1, 2, 3)) * (k + 1) for k in range(1024)], 1)
            return type("O", (), {"last_hidden_state": torch.stack([tokens, tokens * 0 + 7], 1)[:n]})()

    project = encoders.PhikonV2.__new__(encoders.PhikonV2)          # the real __call__, a stub model
    project.device, project.dtype, project.model = torch.device("cpu"), torch.float32, Stub()
    want = project(x).numpy()
    got = core.encode_tiles(Stub(), x.numpy(), batch_size=2)
    assert got.shape == (5, 1024) and np.allclose(got, want, atol=1e-6)


def test_the_colour_map_is_matplotlibs_rdbu_r(core):
    from matplotlib import colormaps

    v = np.linspace(-2, 2, 41)
    want = colormaps["RdBu_r"](np.clip((v + 2) / 4, 0, 1))[:, :3] * 255
    assert np.abs(core.rdbu_r(v, 2.0) - want).max() <= 1.0


def test_the_overlay_is_red_for_positive_blue_for_negative_and_leaves_other_tiles_alone(core):
    img = np.full((448, 672, 3), 128, np.uint8)
    coords = np.array([[0, 0], [224, 0], [0, 224]])
    out, limit = core.contribution_overlay(img, coords, np.array([2.0, -2.0, 0.0]))
    assert limit == 2.0
    red, blue, white = out[100, 100], out[100, 300], out[300, 100]
    assert red[0] > red[2] and blue[2] > blue[0] and abs(int(white[0]) - int(white[2])) <= 2
    assert (out[:, 448:] == 128).all() and (out[224:, 224:] == 128).all()
    full = core.rdbu_r(np.array([2.0]), 2.0)[0]
    assert np.allclose(red, np.round(0.45 * 128 + core.MAP_ALPHA * full), atol=1)


# --- scoring ---------------------------------------------------------------------------------------------------------

def make_release(tmp_path, with_results=True):
    from test_package import make_root, results_json
    paths = make_root(tmp_path, results_json() if with_results else None)
    return paths, package.run(paths, tmp_path / "release" / "model-m")


def test_score_on_stub_features_matches_the_releases_inference(tmp_path, core, monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    _, out = make_release(tmp_path)
    inf = core.load_inference(out)
    models, cfg = inf.load_model_m(out), json.loads((out / "config.json").read_text())
    feats = np.random.default_rng(0).normal(size=(9, 1024)).astype(np.float32)
    res = core.score_features(inf, models, cfg, feats)
    prob, contrib, logit = inf.score(models, feats, return_logit=True)
    assert res["prob"] == prob and res["logit"] == logit and np.array_equal(res["contributions"], contrib)
    assert res["flagged"] == inf.triage(prob, cfg) and abs(contrib.sum() - logit) < 1e-4


# --- cm demo-assets --------------------------------------------------------------------------------------------------

def write_explain_and_h5(paths, ids=IDS):
    recs = [manifest.SlideRecord(s, "c16", "test", 1, s, f"k/{s}", 1, "m", "") for s in ids]
    recs.append(manifest.SlideRecord("normal_001", "c16", "train", 1, "normal_001", "k/n", 1, "m", "negative"))
    manifest.write_records(paths.manifest, recs)
    rng = np.random.default_rng(1)
    for s in ids:
        n = 8
        thumb = rng.integers(150, 255, (900, 1500, 3), dtype=np.uint8)     # larger than 1024 px on the long side
        store.write_slide(paths.features / "c16" / f"{s}.h5", coords0=np.stack([np.arange(n) * 224, np.zeros(n)], 1),
                          tile_size0=224.0, mpp0=0.5, features={"phikon_raw": rng.normal(size=(n, 1024))},
                          thumbnail=thumb, tissue_mask=np.ones((900, 1500), bool),
                          attrs={"mask_mpp": 16.0, "mask_method": MASK_METHOD})
        for d in ("maps", "galleries"):
            (paths.runs / "explain" / d).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (30, 20), (9, 9, 9)).save(paths.runs / "explain" / d / f"{s}.png")
    d = paths.runs / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    rows = [[s, "c16-test", "unadapted", "0", p, ""] for s, p in zip(ids, (0.05, 0.6, 0.99), strict=True)]
    rows += [["normal_001", "c16-train", "unadapted", "0", "0.5", ""], ["x", "c17-held", "unadapted", "0", "0.4", ""],
             ["test_001", "c16-test", "fine-tuned", "0", "0.9", ""]]
    with open(d / "M.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "set", "stage", "logit", "prob", "fold_logits"])
        w.writerows(rows)
    (paths.sealed).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    paths, release = make_release(tmp_path)
    write_explain_and_h5(paths)
    labels = {s: (int(c != "negative"), c, i) for i, (s, c) in enumerate(CLASSES.items())}
    monkeypatch.setattr(evaluate, "read_c16_test_labels", lambda p: labels)
    from camelyon_mil import demo_assets
    out = demo_assets.run(paths, tmp_path / "space", release=release)
    return paths, out


def test_demo_assets_writes_the_space_folder_with_one_index_row_per_slide(assets):
    paths, out = assets
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "app.py", "assets", "core.py", "index.html",
                                                     "model-m", "requirements.txt"]
    assert (out / "index.html").read_text() == (DEMO / "index.html").read_text()
    assert (out / "model-m" / "inference.py").is_file() and (out / "model-m" / "config.json").is_file()
    rows = list(csv.DictReader(open(out / "assets" / "index.csv", newline="")))
    assert [r["slide_id"] for r in rows] == list(IDS)
    assert list(rows[0]) == ["slide_id", "centre", "class", "prob", "triage", "thumbnail", "map", "gallery"]
    assert [r["class"] for r in rows] == ["negative", "micro", "macro"]
    assert [r["triage"] for r in rows] == ["not flagged", "flagged", "flagged"]       # triage threshold 0.31
    assert [float(r["prob"]) for r in rows] == [0.05, 0.6, 0.99]
    for r in rows:
        for k in ("thumbnail", "map", "gallery"):
            assert (out / "assets" / r[k]).is_file()
        assert max(Image.open(out / "assets" / r["thumbnail"]).size) == 1024
        for k, d in (("map", "maps"), ("gallery", "galleries")):  # JPEG copies; the PNG originals stay in runs/explain
            assert r[k].endswith(".jpg") and Image.open(out / "assets" / r[k]).format == "JPEG"
            assert (paths.runs / "explain" / d / f"{r['slide_id']}.png").is_file()
    assert json.loads((out / "assets" / "summary.json").read_text()) == {"slides": 3, "technical_failures": []}
    hyp = json.loads((out / "assets" / "hypotheses.json").read_text())
    assert hyp["h1"] == {"hypothesis": "H1", "anchor": 0.884, "met": True, "n": 129, "n_pos": 49, "n_neg": 80,
                         "auc": {"point": 0.9512, "lo": 0.9123, "hi": 0.9811}}
    assert hyp["h2"]["status"] == "tested" and hyp["h2"]["met"] is True and hyp["h2"]["n_patients"] == 45
    assert hyp["h2"]["centres"] == [1, 3, 4] and set(hyp["h2"]["auc"]) == {"point", "lo", "hi"}
    text = (out / "assets" / "index.csv").read_text()
    assert "normal_001" not in text and not (paths.root / "release" / "space").exists()
    assert all(re.fullmatch(r"test_\d{3}", r["slide_id"]) for r in rows)


def test_demo_assets_refuses_without_stamp_2(tmp_path):
    from camelyon_mil import demo_assets
    paths = evaluation_root(tmp_path, make_stamp=False)
    with pytest.raises(evaluate.EvaluationError, match="no stamp 2"):
        demo_assets.run(paths, tmp_path / "space", release=tmp_path)
    assert not (tmp_path / "space").exists()


def test_demo_assets_refuses_before_the_evaluation_has_run_and_before_reading_labels(tmp_path, monkeypatch):
    from camelyon_mil import demo_assets
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    monkeypatch.setattr(evaluate, "read_c16_test_labels", lambda p: pytest.fail("labels were read"))
    paths, release = make_release(tmp_path, with_results=False)
    with pytest.raises(evaluate.EvaluationError, match="cm evaluate"):
        demo_assets.run(paths, tmp_path / "space", release=tmp_path)
    assert not (tmp_path / "space").exists()


def test_demo_assets_refuses_a_missing_map_and_leaves_an_existing_folder(tmp_path, monkeypatch):
    from camelyon_mil import demo_assets
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    paths, release = make_release(tmp_path)
    write_explain_and_h5(paths)
    (paths.runs / "explain" / "maps" / "test_002.png").unlink()
    monkeypatch.setattr(evaluate, "read_c16_test_labels",
                        lambda p: {s: (int(c != "negative"), c, 0) for s, c in CLASSES.items()})
    (tmp_path / "space").mkdir()
    (tmp_path / "space" / "keep.txt").write_text("x")
    with pytest.raises(FileNotFoundError, match="test_002"):
        demo_assets.run(paths, tmp_path / "space", release=release)
    assert (tmp_path / "space" / "keep.txt").read_text() == "x"


def test_thumbnails_keep_their_aspect_and_a_jpeg_is_used_only_when_clearly_smaller(tmp_path):
    from camelyon_mil import demo_assets
    rng = np.random.default_rng(0)
    flat = np.full((600, 2000, 3), 255, np.uint8)
    flat[100:300, 200:900] = (200, 90, 150)                       # flat colours: the PNG is the small one
    p = demo_assets.write_thumbnail(Image.fromarray(flat), tmp_path / "flat")
    assert p.suffix == ".png" and Image.open(p).size == (1024, 307)       # long side 1024, aspect kept
    noisy = Image.fromarray(rng.integers(0, 256, (500, 800, 3), dtype=np.uint8))
    q = demo_assets.write_thumbnail(noisy, tmp_path / "noisy")
    assert q.suffix == ".jpg" and Image.open(q).size == (800, 500)        # never enlarged; the JPEG is far smaller


def test_the_cli_reports_a_refusal_and_exits_1(tmp_path, monkeypatch, capsys):
    from camelyon_mil import demo_assets
    monkeypatch.setattr(demo_assets, "run", lambda paths: (_ for _ in ()).throw(evaluate.EvaluationError("no stamp 2")))
    monkeypatch.setattr(cli, "project_paths", lambda *a, **k: Paths(tmp_path))
    assert cli.main(["demo-assets"]) == 1
    assert "cm demo-assets: no stamp 2" in capsys.readouterr().err


# --- the app, without gradio ------------------------------------------------------------------------------------------

@pytest.fixture
def demo(assets, app, core):
    _, out = assets

    def fake_loader(revision):
        class M(torch.nn.Module):
            def forward(self, pixel_values):
                n = pixel_values.shape[0]
                h = torch.randn(n, 1, 1024, generator=torch.Generator().manual_seed(0))
                return type("O", (), {"last_hidden_state": h})()
        return M()
    return app.Demo(out, loader=fake_loader), out


def test_browse_lists_the_slides_by_score_and_needs_no_encoder(demo):
    d, out = demo

    def refuse(_):
        raise AssertionError("browse loaded the encoder")
    d.loader = refuse
    rows = d.browse_rows()
    assert [r[0] for r in rows] == ["test_003", "test_002", "test_001"]
    thumb, cmap, gal, text = d.browse_detail("test_002")
    assert Path(thumb).is_file() and Path(cmap).is_file() and Path(gal).is_file()
    assert "micro" in text and "flagged" in text
    t = d.config["thresholds"]["triage"]
    assert f"triage threshold {t:.4g}:" in text and d.browse_note() == "3 CAMELYON16 test slides."
    assert d.browse_detail("nope")[0] is None


def test_score_a_region_with_a_stub_encoder_returns_a_probability_and_an_overlay(demo):
    d, _ = demo
    msg, overlay = d.score_region(tissue_image(1000, 1000), 0.25)
    assert "Probability of tumour" in msg and "a region, not a slide: the threshold applies to whole slides" in msg
    assert overlay.shape == (448, 448, 3)
    assert d.score_region(None, 0.25)[1] is None
    assert "limit is 400" in d.score_region(tissue_image(224 * 30, 224 * 30), 0.5)[0]
    assert "no tissue" in d.score_region(tissue_image(500, 500, stained=False), 0.5)[0]


def test_an_unloadable_encoder_gives_a_clear_message_and_browse_still_works(demo, core):
    d, _ = demo

    def unloadable(revision):
        raise core.EncoderUnavailable(core.ENCODER_UNAVAILABLE)
    d.loader = unloadable
    msg, overlay = d.score_region(tissue_image(500, 500), 0.5)
    assert overlay is None and "could not be loaded" in msg and "Browse tab still works" in msg
    assert "gated" not in msg and "HF_TOKEN" not in msg
    assert d.browse_rows()


def test_load_phikon_reports_any_failure_as_the_unavailable_message_without_a_token(core, monkeypatch):
    import transformers

    def boom(*a, **k):
        raise OSError("401 Client Error: gated repo; token hf_SECRET123")
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", boom)
    with pytest.raises(core.EncoderUnavailable) as e:
        core.load_phikon()
    assert "could not be loaded" in str(e.value) and "hf_SECRET123" not in str(e.value)


def test_local_scoring_uses_the_projects_extraction_and_the_releases_scorer(demo, tmp_path):
    d, _ = demo
    n = 6
    rng = np.random.default_rng(2)

    def fake_extract(tif, out):
        store.write_slide(out, coords0=np.stack([np.arange(n) * 224, np.zeros(n)], 1), tile_size0=224.0, mpp0=0.5,
                          features={"phikon_raw": rng.normal(size=(n, 1024))},
                          thumbnail=np.full((20, 80, 3), 200, np.uint8), tissue_mask=np.ones((20, 80), bool),
                          attrs={"mask_mpp": 16.0, "mask_method": MASK_METHOD})
    msg, png = d.score_local(str(tmp_path / "slide.tif"), extract_fn=fake_extract)
    assert "Score of the slide" in msg and f"from {n} tiles" in msg and Path(png).is_file()
    assert d.score_local("")[1] is None


# --- the files -------------------------------------------------------------------------------------------------------

def test_core_imports_only_numpy_pil_torch_and_the_standard_library_and_app_imports_gradio_inside_main():
    allowed = {"numpy", "PIL", "torch"} | set(__import__("sys").stdlib_module_names)
    tree = ast.parse((DEMO / "core.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            mods.add(n.module.split(".")[0])
    assert mods - allowed <= {"transformers", "__future__"} and "camelyon_mil" not in mods
    top = ast.parse((DEMO / "app.py").read_text())
    top_level = {a.name.split(".")[0] for n in top.body if isinstance(n, ast.Import) for a in n.names}
    top_level |= {n.module.split(".")[0] for n in top.body if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert "gradio" not in top_level and "camelyon_mil" not in top_level


def test_the_space_card_has_the_required_front_matter_and_text():
    text = (DEMO / "README.md").read_text()
    front = dict(line.split(": ", 1) for line in text.split("---")[1].strip().splitlines())
    assert front == {"title": "Lymph-node metastasis detector (research demo)", "emoji": "🔬", "sdk": "static",
                     "app_file": "index.html", "license": "cc-by-nc-4.0", "pinned": "false"}
    low = text.lower()
    for needle in ("not a medical device", "physician, not a pathologist", "camelyon16 test", "cc0", "phikon-v2",
                   "non-commercial", "95 %", "not gated"):
        assert needle in low, needle
    assert "hf_token" not in low and "gated model" not in low
    reqs = (DEMO / "requirements.txt").read_text().split()
    pins = dict(r.split("==") for r in reqs)
    assert len(pins) == len(reqs)                                  # every requirement is pinned
    assert pins == {name: locked(name) for name in ("gradio", "torch", "transformers", "safetensors", "pillow",
                                                    "numpy")}
    assert "Python 3.12" in text and "python app.py" in text           # the Gradio app runs locally


def test_the_space_card_states_its_licences_limits_and_mask_approximation():
    text = " ".join((DEMO / "README.md").read_text().split())
    assert "This Space's code (`index.html`, `app.py`, `core.py`) and the model weights: CC BY-NC 4.0." in text
    assert "The limit of 400 tiles counts the whole grid of the region, glass included" in text
    assert "approximates it: on test images at most 2 % of the mask pixels differ" in text
    assert "All 129 are shown except any technical failure" in text and "`assets/summary.json`" in text
    for claim in ("unopened", "unseen", "never seen"):
        assert claim not in text.lower()


def test_the_page_reads_only_the_spaces_own_files_and_states_what_it_is():
    html = (DEMO / "index.html").read_text()
    for f in ("assets/index.csv", "model-m/config.json", "assets/hypotheses.json", "assets/summary.json"):
        assert f'"{f}"' in html, f
    # no script, style sheet or image from elsewhere
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=\"(https?:)?//", html)
    assert "fetch(\"http" not in html
    text = " ".join(re.sub(r"<[^>]+>", " ", html).split()).lower()
    for needle in ("not a medical device", "physician, not a pathologist", "camelyon16 test", "95 %", "cc0",
                   "only test slides are shown", "github.com/stefankolling/camelyon-mil"):
        assert needle in text or needle in html, needle
    for claim in ("unopened", "unseen", "never seen", "diagnos"):
        assert claim not in text.replace("must not inform a diagnosis", ""), claim
    for key in ("slide_id", "prob", "triage", "class", "centre", "thumbnail", "map", "gallery"):
        assert f"s.{key}" in html or f'"{key}"' in html, key                   # the columns of index.csv


def test_hypotheses_copies_the_decision_fields_and_never_fills_in_a_missing_one():
    from test_package import results_json

    from camelyon_mil import demo_assets
    r = results_json(h1_met=False, h2_status="not tested")
    hyp = demo_assets.hypotheses(r)
    assert hyp["h1"]["met"] is False and hyp["h2"]["status"] == "not tested" and hyp["h2"]["met"] is None
    assert "stamp" not in hyp and "slide_level" not in hyp
    del r["h2"]
    assert set(demo_assets.hypotheses(r)) == {"h1"}
    r["h1"].pop("auc")
    assert "auc" not in demo_assets.hypotheses(r)["h1"]


def test_maps_and_galleries_become_jpegs_of_at_most_1024_px(tmp_path, monkeypatch):
    from camelyon_mil import demo_assets
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    paths, release = make_release(tmp_path)
    write_explain_and_h5(paths)
    big = paths.runs / "explain" / "maps" / "test_002.png"
    rng = np.random.default_rng(2)
    Image.fromarray(rng.integers(0, 256, (1200, 2000, 3), dtype=np.uint8)).save(big)
    monkeypatch.setattr(evaluate, "read_c16_test_labels",
                        lambda p: {s: (int(c != "negative"), c, 0) for s, c in CLASSES.items()})
    out = demo_assets.run(paths, tmp_path / "space", release=release)
    with Image.open(out / "assets" / "maps" / "test_002.jpg") as im:
        assert im.format == "JPEG" and im.size == (1024, 614)
    assert big.is_file() and Image.open(big).size == (2000, 1200)          # the original is untouched
    assert (out / "assets" / "maps" / "test_002.jpg").stat().st_size < big.stat().st_size / 3


def test_a_recorded_technical_failure_is_left_out_of_the_demo_and_counted(tmp_path, monkeypatch, app):
    from camelyon_mil import demo_assets, predict
    monkeypatch.setattr(evaluate, "check_stamp2", lambda paths, allow_code_change=None: dict(GATE))
    paths, release = make_release(tmp_path)
    write_explain_and_h5(paths)                                    # test_004 has no features and no prediction
    labels = {s: (int(c != "negative"), c, 0) for s, c in {**CLASSES, "test_004": "macro"}.items()}
    monkeypatch.setattr(evaluate, "read_c16_test_labels", lambda p: labels)
    with pytest.raises(evaluate.EvaluationError, match="1 without a prediction"):
        demo_assets.run(paths, tmp_path / "space", release=release)          # not recorded: refused
    predict.companion_path(paths, "M").write_text(json.dumps({"sets": {"c16-test": {"slides": 4, "scored": 3,
                                                                                      "failed": 1}}}))
    out = demo_assets.run(paths, tmp_path / "space", release=release)
    assert json.loads((out / "assets" / "summary.json").read_text()) == {"slides": 3,
                                                                          "technical_failures": ["test_004"]}
    rows = list(csv.DictReader(open(out / "assets" / "index.csv", newline="")))
    assert [r["slide_id"] for r in rows] == list(IDS)
    note = app.Demo(out, loader=lambda r: None).browse_note()
    assert note == "3 CAMELYON16 test slides; 1 left out as technical failures (no features, no score): test_004."


def test_the_cli_reports_a_feature_set_error_in_one_masked_line(tmp_path, monkeypatch, capsys):
    from camelyon_mil import demo_assets
    from camelyon_mil.features import FeatureSetError

    def boom(paths):
        raise FeatureSetError("data/features/c16: normal_001.h5 is incomplete;\n test_002.h5 too")
    monkeypatch.setattr(demo_assets, "run", boom)
    monkeypatch.setattr(cli, "project_paths", lambda *a, **k: Paths(tmp_path))
    assert cli.main(["demo-assets"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm demo-assets: ") and err.count("\n") == 1 and "normal_" not in err
    assert "<slide>.h5 is incomplete" in err
