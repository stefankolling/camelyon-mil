"""The demo's pure functions: the region tiler, the Phikon-v2 preprocessing and encoder glue, the scoring glue and the
contribution overlay.

It imports only numpy, PIL, torch and the standard library, and loads the release's inference.py by path, never the
camelyon_mil package: the Hugging Face Space runs without it. Every constant below is a copy of the project's value
in src/camelyon_mil/config.py or encoders.py, and tests/test_demo.py asserts each one is still equal."""
from __future__ import annotations

import importlib.util
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# --- copies of the project's constants (tests/test_demo.py compares each with camelyon_mil) ---------------------
TILE_PX = 224                      # config.TILE_PX
TARGET_MPP = 0.5                   # config.TARGET_MPP, um per pixel fed to the encoder
MIN_TISSUE_FRACTION = 0.25         # config.MIN_TISSUE_FRACTION
MASK_UM_PER_PX = 16.0              # config.MASK_UM_PER_PX
SAT_THRESHOLD = 8 / 255            # config.SAT_THRESHOLD
MEDIAN_PX = 7                      # config.MEDIAN_PX
MIN_OBJECT_PX = 64                 # config.MIN_OBJECT_PX
MAP_ALPHA = 0.55                   # config.MAP_ALPHA
PHIKON_REPO = "owkin/phikon-v2"    # config.PHIKON_REPO
PHIKON_REVISION = "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd"   # config.PHIKON_REVISION
IMAGENET_MEAN = (0.485, 0.456, 0.406)   # encoders.IMAGENET_MEAN
IMAGENET_STD = (0.229, 0.224, 0.225)    # encoders.IMAGENET_STD

MAX_TILES = 400                    # a region of more grid tiles than this is refused
DEFAULT_MPP = 0.25
CAVEAT = "a region, not a slide: the threshold applies to whole slides"
ENCODER_UNAVAILABLE = ("The Phikon-v2 encoder could not be loaded; it is a gated model: accept its licence on "
                       "Hugging Face and give the Space a read token as the HF_TOKEN secret.")

# matplotlib's RdBu (ColorBrewer, 11 classes) from red to blue; RdBu_r is its reverse. matplotlib is not a Space
# dependency, so the map is rebuilt exactly as matplotlib does: a 256-entry table by linear interpolation.
_RDBU = ((103, 0, 31), (178, 24, 43), (214, 96, 77), (244, 165, 130), (253, 219, 199), (247, 247, 247),
         (209, 229, 240), (146, 197, 222), (67, 147, 195), (33, 102, 172), (5, 48, 97))


class DemoError(ValueError):
    """A request the demo refuses; the message is shown to the user."""


class NoTissueError(DemoError):
    pass


class EncoderUnavailable(RuntimeError):
    pass


# --- the region tiler ------------------------------------------------------------------------------------------------

def grid_shape(width: int, height: int, mpp: float) -> tuple[int, int]:
    """(rows, cols) of whole 224 px tiles the region gives at 0.5 um/px; partial edge tiles are dropped."""
    if not mpp > 0 or not math.isfinite(mpp):
        raise DemoError("the resolution must be a positive number of micrometres per pixel")
    new_w, new_h = round(width * mpp / TARGET_MPP), round(height * mpp / TARGET_MPP)
    return new_h // TILE_PX, new_w // TILE_PX


def resample(img: Image.Image, mpp: float) -> Image.Image:
    """The image at 0.5 um/px (PIL Lanczos); unchanged if it already is."""
    img = img.convert("RGB")
    new = (max(1, round(img.width * mpp / TARGET_MPP)), max(1, round(img.height * mpp / TARGET_MPP)))
    return img if new == img.size else img.resize(new, Image.Resampling.LANCZOS)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Background not connected (4-neighbourhood) to the border becomes tissue (scipy's binary_fill_holes)."""
    h, w = mask.shape
    outside = np.zeros_like(mask)
    queue: deque[tuple[int, int]] = deque()
    for y, x in [(y, x) for y in range(h) for x in (0, w - 1)] + [(y, x) for x in range(w) for y in (0, h - 1)]:
        if not mask[y, x] and not outside[y, x]:
            outside[y, x] = True
            queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                queue.append((ny, nx))
    return ~outside


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Remove 4-connected components of fewer than min_px pixels."""
    h, w = mask.shape
    seen = np.zeros_like(mask)
    out = np.zeros_like(mask)
    for sy, sx in zip(*np.nonzero(mask), strict=True):
        if seen[sy, sx]:
            continue
        seen[sy, sx] = True
        comp, queue = [(sy, sx)], deque([(sy, sx)])
        while queue:
            y, x = queue.popleft()
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    comp.append((ny, nx))
                    queue.append((ny, nx))
        if len(comp) >= min_px:
            ys, xs = zip(*comp, strict=True)
            out[list(ys), list(xs)] = True
    return out


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    """The project's rule (tissue.tissue_mask) on an RGB image at 0.5 um/px whose sides are multiples of 32: the
    image is reduced to 16 um/px by box averaging, a pixel is tissue above HSV saturation 8/255, the 7 x 7 median
    filter (for a binary mask: at least 25 of 49), holes filled and specks of fewer than 64 pixels removed."""
    factor = round(MASK_UM_PER_PX / TARGET_MPP)
    small = np.asarray(Image.fromarray(rgb).reduce(factor)).astype(np.float64) / 255
    mx, mn = small.max(-1), small.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.where(mx > 0, mx, 1), 0.0)
    binary = (sat > SAT_THRESHOLD).astype(np.int64)
    r = MEDIAN_PX // 2
    padded = np.pad(binary, r, mode="symmetric")           # scipy's "reflect"
    c = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = MEDIAN_PX
    win = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    med = win >= (n * n) // 2 + 1
    return _drop_specks(_fill_holes(med), MIN_OBJECT_PX)


def tile_region(img: Image.Image, mpp: float, max_tiles: int = MAX_TILES,
                min_tissue: float = MIN_TISSUE_FRACTION) -> dict:
    """Cut a region into the tiles the encoder reads.

    Returns {"image": the region at 0.5 um/px cropped to whole tiles (H, W, 3) uint8, "tiles": (n, 3, 224, 224)
    uint8, "coords": (n, 2) top-left (x, y) in that image, "rows", "cols", "n_grid": rows * cols, "fraction":
    (rows, cols) tissue fractions}. Raises DemoError when the grid has more than max_tiles tiles (before anything is
    resampled) or no whole tile, NoTissueError when no tile has at least min_tissue tissue."""
    rows, cols = grid_shape(img.width, img.height, mpp)
    if rows * cols == 0:
        raise DemoError(f"the region is smaller than one tile ({TILE_PX} px at {TARGET_MPP} um/px = "
                        f"{TILE_PX * TARGET_MPP:g} um)")
    if rows * cols > max_tiles:
        raise DemoError(f"the region gives {rows * cols} tiles of {TILE_PX * TARGET_MPP:g} um; the limit is "
                        f"{max_tiles}. Upload a smaller region.")
    arr = np.asarray(resample(img, mpp))[:rows * TILE_PX, :cols * TILE_PX]
    arr = np.ascontiguousarray(arr)
    block = TILE_PX // round(MASK_UM_PER_PX / TARGET_MPP)
    mask = tissue_mask(arr)
    fraction = mask.reshape(rows, block, cols, block).mean(axis=(1, 3))
    iy, ix = np.nonzero(fraction >= min_tissue)
    if len(iy) == 0:
        raise NoTissueError("no tissue found: no tile has at least "
                            f"{min_tissue:.0%} tissue (saturation above 8/255 at 16 um/px). Is this an H&E region?")
    coords = np.stack([ix * TILE_PX, iy * TILE_PX], 1).astype(np.int64)
    tiles = np.stack([arr[y:y + TILE_PX, x:x + TILE_PX].transpose(2, 0, 1) for x, y in coords])
    return {"image": arr, "tiles": tiles, "coords": coords, "rows": rows, "cols": cols, "n_grid": rows * cols,
            "fraction": fraction}


# --- the encoder -----------------------------------------------------------------------------------------------------

def imagenet_normalise(x_uint8: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(x / 255 - mean) / std in fp32, cast once at the end: encoders.imagenet_normalise."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x_uint8.float() / 255 - mean) / std).to(dtype)


@torch.inference_mode()
def encode_tiles(model, tiles: np.ndarray, batch_size: int = 16,
                 progress: Callable[[float], None] | None = None) -> np.ndarray:
    """(n, 3, 224, 224) uint8 -> (n, 1024) float32: the CLS token of model(pixel_values=...), as encoders.PhikonV2."""
    out = []
    for i in range(0, len(tiles), batch_size):
        x = imagenet_normalise(torch.from_numpy(np.ascontiguousarray(tiles[i:i + batch_size])))
        out.append(model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
        if progress:
            progress(min(1.0, (i + batch_size) / len(tiles)))
    return np.concatenate(out)


def load_phikon(revision: str = PHIKON_REVISION):
    """Phikon-v2 on CPU, in eval mode, at a pinned revision. Raises EncoderUnavailable with ENCODER_UNAVAILABLE.
    transformers reads the HF_TOKEN environment variable itself; the token is never read or logged here."""
    try:
        from transformers import AutoModel

        return AutoModel.from_pretrained(PHIKON_REPO, revision=revision).eval().to("cpu", torch.float32)
    except Exception as e:                      # gated (401/403), offline, a missing package: all one message
        raise EncoderUnavailable(ENCODER_UNAVAILABLE) from e


# --- scoring ---------------------------------------------------------------------------------------------------------

def load_inference(model_dir: str | Path):
    """The release's inference.py, loaded by path."""
    path = Path(model_dir) / "inference.py"
    spec = importlib.util.spec_from_file_location("model_m_inference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_features(inference, models, config: dict, features: np.ndarray) -> dict:
    """{"prob", "logit", "contributions" (n,), "flagged"}: inference.score and inference.triage, nothing else."""
    prob, contrib, logit = inference.score(models, features, return_logit=True)
    return {"prob": prob, "logit": logit, "contributions": contrib, "flagged": inference.triage(prob, config)}


# --- the overlay -----------------------------------------------------------------------------------------------------

def _lut() -> np.ndarray:
    anchors = np.asarray(_RDBU[::-1], np.float64) / 255          # RdBu_r
    xs = np.linspace(0, 1, len(anchors))
    grid = np.linspace(0, 1, 256)
    return np.stack([np.interp(grid, xs, anchors[:, k]) for k in range(3)], 1)


def rdbu_r(values: np.ndarray, limit: float) -> np.ndarray:
    """RGB (0-255, float) of values on matplotlib's RdBu_r, symmetric: -limit is blue, 0 white, +limit red."""
    x = (np.asarray(values, np.float64) + limit) / (2 * limit) if limit > 0 else np.full(np.shape(values), 0.5)
    idx = np.clip((x * 256).astype(int), 0, 255)
    return _lut()[idx] * 255


def contribution_overlay(image: np.ndarray, coords: np.ndarray, contrib: np.ndarray,
                         alpha: float = MAP_ALPHA) -> tuple[np.ndarray, float]:
    """The region with every scored tile as a filled square coloured by its contribution (RdBu_r, symmetric limit
    max|contrib|, opacity `alpha`), like the explain maps. Returns (RGB uint8, limit)."""
    out = image.astype(np.float64).copy()
    contrib = np.asarray(contrib, np.float64)
    limit = float(np.abs(contrib).max()) if len(contrib) else 0.0
    for (x, y), colour in zip(coords, rdbu_r(contrib, limit), strict=True):
        patch = out[y:y + TILE_PX, x:x + TILE_PX]
        out[y:y + TILE_PX, x:x + TILE_PX] = (1 - alpha) * patch + alpha * colour
    return np.clip(np.round(out), 0, 255).astype(np.uint8), limit
