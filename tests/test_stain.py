import numpy as np
import pytest
import torch
from helpers import HE_REF, synthetic_he
from skimage.color import hed2rgb, rgb2hed

from camelyon_mil import stain


def _batch(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.transpose(2, 0, 1).copy())[None]


def test_rgb_to_hed_matches_skimage():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    ours = stain.rgb_to_hed(_batch(img).float() / 255)[0].permute(1, 2, 0).numpy()
    assert np.allclose(ours, rgb2hed(img), atol=1e-5)


def test_hed_to_rgb_matches_skimage():
    hed = rgb2hed(np.random.default_rng(1).integers(0, 256, (16, 16, 3), dtype=np.uint8))
    ours = stain.hed_to_rgb(torch.from_numpy(hed.transpose(2, 0, 1)).float()[None])[0].permute(1, 2, 0).numpy()
    assert np.allclose(ours, hed2rgb(hed), atol=1e-5)


def test_identity_perturbation_keeps_the_image():
    x = _batch(synthetic_he(64, 64))
    same = stain.HedPerturbation((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)).apply(x)
    assert (same.int() - x.int()).abs().max() <= 1


def test_perturbation_draw_is_deterministic_and_bounded():
    a = stain.HedPerturbation.draw(stain.view_seed("tumor_001", 0), 0.05)
    assert a == stain.HedPerturbation.draw(stain.view_seed("tumor_001", 0), 0.05)
    assert a != stain.HedPerturbation.draw(stain.view_seed("tumor_001", 1), 0.05)
    assert all(0.95 <= v <= 1.05 for v in a.alpha) and all(-0.05 <= v <= 0.05 for v in a.beta)
    out = a.apply(_batch(synthetic_he(32, 32)))
    assert out.dtype == torch.uint8


def _cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def test_macenko_recovers_the_stain_vectors():
    params = stain.macenko_estimate(synthetic_he(256, 256).reshape(-1, 3))
    assert _cos(params.he[:, 0], HE_REF[:, 0]) > 0.99   # haematoxylin first
    assert _cos(params.he[:, 1], HE_REF[:, 1]) > 0.99


def test_macenko_apply_with_reference_params_is_identity():
    img = synthetic_he(256, 256)[96:160, 96:160]     # tissue only: glass is not in the stain plane
    params = stain.MacenkoParams(stain.MACENKO_HE_REF, stain.MACENKO_MAXC_REF)
    out = stain.macenko_apply(_batch(img), params)[0].permute(1, 2, 0).numpy()
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 2


def test_macenko_maps_foreign_stains_onto_the_reference():
    foreign = np.array([[0.65, 0.30], [0.70, 0.85], [0.29, 0.43]])   # a bluer H, a redder E
    foreign = foreign / np.linalg.norm(foreign, axis=0)
    img = synthetic_he(256, 256, he=foreign)
    normalised = stain.macenko_apply(_batch(img), stain.macenko_estimate(img.reshape(-1, 3)))
    again = stain.macenko_estimate(normalised[0].permute(1, 2, 0).numpy().reshape(-1, 3))
    assert _cos(again.he[:, 0], HE_REF[:, 0]) > 0.98 and _cos(again.he[:, 1], HE_REF[:, 1]) > 0.98


def test_macenko_refuses_a_blank_image():
    with pytest.raises(stain.StainEstimationError):
        stain.macenko_estimate(np.full((5000, 3), 250, np.uint8))


def test_sample_pixels_caps_the_count():
    tiles = np.random.default_rng(0).integers(0, 256, (10, 3, 100, 100), dtype=np.uint8)
    assert stain.sample_pixels(tiles, max_pixels=5000).shape == (5000, 3)
