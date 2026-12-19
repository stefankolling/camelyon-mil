"""Tissue mask from a low-resolution level: stained tissue is saturated, glass is not."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu

from .config import MASK_UM_PER_PX
from .slide import SlideReader, level_mpp, pick_level


def tissue_mask(rgb: np.ndarray, sat_floor: float = 0.05, min_object_px: int = 64) -> np.ndarray:
    sat = rgb2hsv(rgb)[..., 1]
    thr = sat_floor
    if sat.max() > sat.min():
        thr = max(float(threshold_otsu(sat)), sat_floor)
    mask = ndimage.binary_fill_holes(sat > thr)
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_object_px
        keep[0] = False
        mask = keep[labels]
    return mask


def mask_level_image(reader: SlideReader, um_per_px: float = MASK_UM_PER_PX) -> tuple[np.ndarray, float]:
    level = pick_level(reader, um_per_px)
    w, h = reader.level_dimensions[level]
    return reader.read_region(0, 0, level, w, h), level_mpp(reader, level)
