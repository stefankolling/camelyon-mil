"""Tissue mask from a low-resolution level: stained tissue is saturated, glass is not."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv

from .config import MASK_UM_PER_PX, MEDIAN_PX, MIN_OBJECT_PX, SAT_THRESHOLD
from .slide import SlideReader, level_mpp, pick_level

MAX_MASK_LEVEL_PX = 200_000_000   # 600 MB as RGB: a slide without a coarse level is refused, not swapped


def tissue_mask(rgb: np.ndarray, sat_threshold: float = SAT_THRESHOLD, median_px: int = MEDIAN_PX,
                min_object_px: int = MIN_OBJECT_PX) -> np.ndarray:
    """CLAM's tissue threshold (Lu et al., Nat Biomed Eng 2021, defaults sthresh=8, mthresh=7; config.MASK_METHOD):
    the HSV saturation (0–1), median-filtered over median_px × median_px pixels, above sat_threshold (8/255); then
    holes filled and specks of fewer than min_object_px pixels removed, as before (not CLAM's closing and contour
    filters). median_px=1 skips the filter.

    It replaced saturation above Otsu's threshold (at least 0.05) after the 20-slide pilot: Otsu's threshold is set by
    the dark, saturated lymph node, and the pale tissue around it fell below it, including the pale infiltrating
    tumour of tumor_004, 6 of whose 7 lesions lay outside every kept tile (docs/notes/tissue-mask.md).

    Holes are filled, so unstained areas enclosed by tissue count as tissue: lumens (vessels, sinuses, the glands
    of a metastasis) and enclosed fat. So does glass enclosed between tissue pieces that touch (on test_001 most of
    the filled area is glass). Fat open to the background of the slide is not filled. The tile grid's 25% tissue
    fraction then decides which tiles are kept, so a tile of enclosed fat or glass is encoded too."""
    sat = rgb2hsv(rgb)[..., 1]
    if median_px > 1:
        sat = ndimage.median_filter(sat, size=median_px)
    mask = ndimage.binary_fill_holes(sat > sat_threshold)
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_object_px
        keep[0] = False
        mask = keep[labels]
    return mask


class MaskLevelError(ValueError):
    """The slide has no level coarse enough for the tissue mask."""


def mask_level(reader: SlideReader, um_per_px: float = MASK_UM_PER_PX) -> int:
    """The level the tissue mask is computed from. The sparse fetcher (sparse.py) fetches it and every coarser level
    whole, so it must be the level mask_level_image reads."""
    return pick_level(reader, um_per_px)


def mask_level_image(reader: SlideReader, um_per_px: float = MASK_UM_PER_PX) -> tuple[np.ndarray, float]:
    level = mask_level(reader, um_per_px)
    w, h = reader.level_dimensions[level]
    if w * h > MAX_MASK_LEVEL_PX:
        raise MaskLevelError(f"the tissue-mask level {level} ({level_mpp(reader, level):.2f} µm/px) is {w} × {h} px, "
                             f"over {MAX_MASK_LEVEL_PX // 1_000_000} M px: the slide has no coarse enough level")
    return reader.read_region(0, 0, level, w, h), level_mpp(reader, level)
