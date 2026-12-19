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


def test_imagenet_normalise_computes_in_fp32_and_casts_once():
    x = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    y16 = encoders.imagenet_normalise(x, torch.float16)
    assert y16.dtype == torch.float16
    assert torch.equal(y16, encoders.imagenet_normalise(x, torch.float32).half())
    with pytest.raises(ValueError, match="uint8"):
        encoders.imagenet_normalise(x.float(), torch.float32)


@pytest.mark.parametrize("x", [
    torch.zeros((2, 3, 224, 224)),                          # float, not uint8
    torch.zeros((2, 3, 112, 112), dtype=torch.uint8),       # wrong tile size
    torch.zeros((3, 224, 224), dtype=torch.uint8),          # no batch axis
    torch.zeros((2, 224, 224, 3), dtype=torch.uint8),       # channels last
])
@pytest.mark.parametrize("cls", [encoders.PhikonV2, encoders.ResNet50Trunc])
def test_the_encoders_refuse_anything_but_uint8_tiles_of_224(cls, x):
    enc = cls.__new__(cls)                                  # no weights: the check comes first
    enc.device, enc.dtype = torch.device("cpu"), torch.float32
    with pytest.raises(ValueError, match="uint8 tiles of shape"):
        enc(x)


def test_check_input_accepts_a_batch_of_tiles():
    encoders.check_input(torch.zeros((5, 3, 224, 224), dtype=torch.uint8))


def test_the_default_dtype_is_fp16_on_mps_and_fp32_on_cpu():
    assert encoders.default_dtype(torch.device("mps")) == torch.float16
    assert encoders.default_dtype(torch.device("cpu")) == torch.float32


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


@pytest.mark.model
def test_resnet50_trunc_defaults_to_fp32_on_cpu():
    enc = encoders.ResNet50Trunc(device=torch.device("cpu"))
    assert enc.dtype == torch.float32 and next(enc.net.parameters()).dtype == torch.float32
