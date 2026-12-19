import functools

import numpy as np
import pytest
import torch

from camelyon_mil import encoders, grid, slide, tiles, tissue


def test_imagenet_normalise_matches_the_formula():
    x = torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)
    y = encoders.imagenet_normalise(x, torch.float32)
    want = (1 - torch.tensor(encoders.IMAGENET_MEAN)) / torch.tensor(encoders.IMAGENET_STD)
    assert torch.allclose(y[0, :, 0, 0], want)


@pytest.fixture(scope="module")
def real_tiles():
    from conftest import TUMOR_108
    if not TUMOR_108.exists():
        pytest.skip("data/slides/tumor_108.tif not present")
    r = slide.open_slide(TUMOR_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    level = slide.pick_level(r, 0.5)
    ds = tiles.RegionTiles(functools.partial(slide.open_slide, TUMOR_108), g, level, r.level_downsamples[level])
    batch, _ = ds[len(ds) // 2]
    return batch[:8]


def _cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


@pytest.mark.model
@pytest.mark.data
def test_phikon_shapes_and_fp16_agreement(real_tiles):
    enc16 = encoders.PhikonV2(dtype=torch.float16)
    assert enc16.revision == encoders.PHIKON_REVISION        # the commit actually loaded is the pinned one
    f16 = enc16(real_tiles)
    f32 = encoders.PhikonV2(dtype=torch.float32)(real_tiles)
    assert f16.shape == (len(real_tiles), 1024) and f16.dtype == torch.float32
    assert _cos_rows(f16, f32).min() > 0.999


@pytest.mark.model
@pytest.mark.data
def test_phikon_matches_the_official_transformers_pipeline(real_tiles):
    """Our preprocessing + model against Owkin's published recipe: AutoImageProcessor, then CLS."""
    from PIL import Image
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(encoders.PHIKON_REPO, revision=encoders.PHIKON_REVISION)
    pils = [Image.fromarray(t.permute(1, 2, 0).numpy()) for t in real_tiles]
    pixels = proc(pils, return_tensors="pt")["pixel_values"]
    assert torch.allclose(pixels, encoders.imagenet_normalise(real_tiles, torch.float32), atol=1e-5)
    enc = encoders.PhikonV2(dtype=torch.float32)
    with torch.inference_mode():
        official = enc.model(pixel_values=pixels.to(enc.device)).last_hidden_state[:, 0].float().cpu()
    assert _cos_rows(enc(real_tiles), official).min() > 0.9999


@pytest.mark.model
@pytest.mark.data
def test_resnet50_trunc_shapes_and_fp16_agreement(real_tiles):
    f16 = encoders.ResNet50Trunc(dtype=torch.float16)(real_tiles)
    f32 = encoders.ResNet50Trunc(dtype=torch.float32)(real_tiles)
    assert f16.shape == (len(real_tiles), 1024)
    assert _cos_rows(f16, f32).min() > 0.999
    assert np.isfinite(f16.numpy()).all()
