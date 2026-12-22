import numpy as np
import pytest
import torch

from camelyon_mil import config, features, manifest, mil, store
from camelyon_mil.config import Paths


def _model(pooling="attention", seed=0):
    torch.manual_seed(seed)
    return mil.ABMIL(pooling=pooling).eval()


def test_shapes():
    h = torch.randn(7, 1024)
    logit, w = _model()(h)
    assert logit.shape == () and w.shape == (7,)
    assert w.sum().item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("pooling", ["attention", "mean"])
def test_contributions_sum_to_logit(pooling):
    m = _model(pooling)
    h = torch.randn(11, 1024)
    with torch.no_grad():
        logit, _ = m(h)
        c = m.contributions(h)
    assert c.shape == (11,)
    assert c.sum().item() == pytest.approx(logit.item(), abs=1e-5)


def test_ensemble_contributions_sum_to_ensemble_logit():
    models = [_model(seed=s) for s in range(3)]
    h = torch.randn(9, 1024)
    total = mil.ensemble_contributions(models, h).sum().item()
    assert total == pytest.approx(mil.ensemble_logit(models, h).item(), abs=1e-5)
    singles = [m(h)[0].item() for m in models]
    assert mil.ensemble_logit(models, h).item() == pytest.approx(sum(singles) / 3, abs=1e-5)


@pytest.mark.parametrize("pooling", ["attention", "mean"])
def test_permutation_invariance(pooling):
    m = _model(pooling)
    h = torch.randn(8, 1024)
    with torch.no_grad():
        a, _ = m(h)
        b, _ = m(h[torch.randperm(8)])
    assert a.item() == pytest.approx(b.item(), abs=1e-5)


def test_mean_weights_uniform():
    _, w = _model("mean")(torch.randn(5, 1024))
    assert torch.allclose(w, torch.full((5,), 0.2))


def test_parameter_count():
    d, hid, a = 1024, 512, 256
    expected = (d * hid + hid) + 2 * (hid * a + a) + (a + 1) + (hid + 1)
    assert sum(p.numel() for p in mil.ABMIL().parameters()) == expected


def test_init_xavier_and_zero_bias():
    m = mil.ABMIL()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            assert torch.count_nonzero(mod.bias) == 0


def test_arms():
    assert list(mil.ARMS) == ["M", "A-raw", "A-mac", "B-mean", "B-r50"]
    expect = {
        "M": (("phikon_raw", "phikon_hed"), "phikon_raw", "attention"),
        "A-raw": (("phikon_raw",), "phikon_raw", "attention"),
        "A-mac": (("phikon_macenko",), "phikon_macenko", "attention"),
        "B-mean": (("phikon_raw", "phikon_hed"), "phikon_raw", "mean"),
        "B-r50": (("resnet50_raw",), "resnet50_raw", "attention"),
    }
    for name, (train, infer, pooling) in expect.items():
        arm = mil.ARMS[name]
        assert (arm.name, arm.train_features, arm.infer_feature, arm.pooling) == (name, train, infer, pooling)
        assert arm.in_dim == 1024


def _write(paths, sid, n, rng, method=config.MASK_METHOD):
    store.write_slide(
        paths.features / "c16" / f"{sid}.h5",
        coords0=np.arange(n * 2).reshape(n, 2), tile_size0=224.0, mpp0=0.5,
        features={"phikon_raw": rng.normal(size=(n, 1024)), "phikon_hed": rng.normal(size=(4, n, 1024))},
        thumbnail=np.zeros((4, 4, 3), np.uint8), tissue_mask=np.ones((4, 4), bool),
        attrs={"mask_method": method})


def test_bags(tmp_path):
    paths = Paths(tmp_path)
    rng = np.random.default_rng(0)
    _write(paths, "s1", 5, rng)
    _write(paths, "s2", 3, rng)
    bags = mil.Bags.load(paths, "c16", ["s1", "s2"], ["phikon_raw", "phikon_hed"])
    raw = bags.get("phikon_raw", "s1")
    assert raw.dtype == torch.float16 and raw.shape == (5, 1024)
    on_disk = store.read_features(paths.features / "c16" / "s1.h5", "phikon_raw")
    assert np.array_equal(raw.numpy(), on_disk)
    assert bags.get("phikon_hed", "s2").shape == (4, 3, 1024)
    arm = mil.ARMS["M"]
    hed = store.read_features(paths.features / "c16" / "s1.h5", "phikon_hed")
    assert bags.versions(arm, "s1") == 5 and bags.versions(mil.ARMS["A-raw"], "s1") == 1
    assert torch.equal(bags.train_version(arm, "s1", 0), raw)
    for v in range(1, 5):
        assert np.array_equal(bags.train_version(arm, "s1", v).numpy(), hed[v - 1])
    assert torch.equal(bags.infer(arm, "s2"), bags.get("phikon_raw", "s2"))
    assert torch.equal(bags.train_version(mil.ARMS["A-raw"], "s2", 0), bags.get("phikon_raw", "s2"))
    bags.drop("phikon_hed")
    with pytest.raises(KeyError):
        bags.get("phikon_hed", "s1")


def test_bags_reject_other_mask_method(tmp_path):
    paths = Paths(tmp_path)
    _write(paths, "s1", 4, np.random.default_rng(1), method="other_mask")
    with pytest.raises(features.FeatureSetError):
        mil.Bags.load(paths, "c16", ["s1"], ["phikon_raw"])


def test_c16_labels_and_centres(tmp_path):
    paths = Paths(tmp_path)

    def rec(sid, subset, centre, label):
        return manifest.SlideRecord(sid, "c16", subset, centre, sid, f"k/{sid}", 1, "x", label)

    manifest.write_records(paths.manifest, [
        rec("a", "train", 0, "negative"), rec("b", "train", 1, "micro"), rec("c", "train", 1, "macro"),
        rec("t", "test", 0, ""),
        manifest.SlideRecord("p", "c17", "labelled", 2, "patient_004", "k/p", 1, "x", "")])
    assert mil.c16_train_labels(paths) == {"a": 0, "b": 1, "c": 1}
    assert mil.c16_train_centres(paths) == {"a": 0, "b": 1, "c": 1}


def test_ensembles_restore_the_training_flag():
    models = [_model(seed=s) for s in range(2)]
    models[0].train()
    h = torch.randn(4, 1024)
    mil.ensemble_logit(models, h)
    assert models[0].training and not models[1].training
    mil.ensemble_contributions(models, h)
    assert models[0].training and not models[1].training


def test_xavier_weight_scale():
    torch.manual_seed(0)
    w = mil.ABMIL().fc[0].weight
    expect = (2 / (1024 + 512)) ** 0.5
    assert w.std().item() == pytest.approx(expect, rel=0.05)


def test_dropout():
    m = mil.ABMIL()
    drops = [x for x in m.modules() if isinstance(x, torch.nn.Dropout)]
    assert len(drops) == 3 and all(d.p == 0.25 for d in drops)
    h = torch.randn(30, 1024)
    m.eval()
    assert torch.equal(m(h)[0], m(h)[0])
    m.train()
    torch.manual_seed(1)
    a = m(h)[0]
    torch.manual_seed(2)
    b = m(h)[0]
    assert a.item() != b.item()


# --- the inference features and the CPU inference path (deviations entries 6 and 9) --------------------------------

def _mac_file(paths, sid, macenko):
    from helpers import write_feature_file
    write_feature_file(paths, "c17", sid, np.random.default_rng(len(sid)), macenko=macenko)
    return paths.features / "c17" / f"{sid}.h5"


@pytest.mark.parametrize("macenko, fallback", [("ok", False), ("failed", True), ("failed-no-dataset", True)])
def test_a_mac_scores_a_failed_macenko_estimate_on_the_raw_features(tmp_path, macenko, fallback):
    f = _mac_file(Paths(tmp_path), "s", macenko)
    x, fb = mil.infer_features(mil.ARMS["A-mac"], f)
    assert fb is fallback
    want = "phikon_raw" if fallback else "phikon_macenko"
    assert np.array_equal(x, store.read_features(f, want))
    for name in ("M", "A-raw", "B-mean"):                       # every other arm is unaffected
        assert mil.infer_features(mil.ARMS[name], f)[1] is False
        assert np.array_equal(mil.infer_features(mil.ARMS[name], f)[0], store.read_features(f, "phikon_raw"))
    assert np.array_equal(mil.infer_features(mil.ARMS["B-r50"], f)[0], store.read_features(f, "resnet50_raw"))


def test_a_file_without_macenko_features_or_a_recorded_failure_is_refused(tmp_path):
    f = _mac_file(Paths(tmp_path), "s", "absent")
    with pytest.raises(features.FeatureSetError, match="no phikon_macenko features and no recorded Macenko failure"):
        mil.infer_features(mil.ARMS["A-mac"], f)
    assert mil.infer_features(mil.ARMS["A-raw"], f)[1] is False


def test_bags_load_infer_names_the_fallback_slides(tmp_path):
    paths = Paths(tmp_path)
    files = {sid: _mac_file(paths, sid, m) for sid, m in (("a", "ok"), ("b", "failed-no-dataset"), ("c", "failed"))}
    bags, fallback = mil.Bags.load_infer(mil.ARMS["A-mac"], files)
    assert fallback == ["b", "c"]
    assert np.array_equal(bags.infer(mil.ARMS["A-mac"], "b").numpy(), store.read_features(files["b"], "phikon_raw"))
    assert np.array_equal(bags.infer(mil.ARMS["A-mac"], "a").numpy(),
                          store.read_features(files["a"], "phikon_macenko"))


def test_slide_logits_is_the_ensemble_logit_and_its_folds_on_the_cpu():
    models = [mil.ABMIL(16) for _ in range(3)]
    h = torch.randn(7, 16).half()
    logit, folds = mil.slide_logits(models, h)
    assert logit == float(mil.ensemble_logit(models, h))
    with torch.no_grad():
        assert folds == [float(m.eval()(h.float())[0]) for m in models]
    meta = [mil.ABMIL(16).to("meta")]
    with pytest.raises(ValueError, match="CPU"):
        mil.slide_logits(meta, h)
