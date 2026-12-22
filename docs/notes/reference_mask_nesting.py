"""How CAMELYON16's tumour reference masks treat tumour drawn wholly inside an exclusion (docs/notes/tissue-mask.md).

Reads the train annotations in data/qc/annotations/ and the challenge's train reference masks, which are public
(`CAMELYON16/masks/<id>_mask.tif`), from data/qc/reference_masks/. It fetches nothing.

Usage, from the repo root:  uv run python docs/notes/reference_mask_nesting.py tumor_088 tumor_110"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from skimage.measure import points_in_poly

from camelyon_mil.qc import read_annotation

ROOT = Path(__file__).resolve().parents[2]


def raster(poly: np.ndarray, ref: np.ndarray, ds: float) -> np.ndarray:
    im = Image.new("1", (ref.shape[1], ref.shape[0]))
    ImageDraw.Draw(im).polygon([tuple(p / ds) for p in poly], fill=1)
    return np.asarray(im)


def values(polys: list[np.ndarray], ref: np.ndarray, ds: float) -> dict[int, int]:
    out: dict[int, int] = {}
    for poly in polys:
        for v, n in zip(*np.unique(ref[raster(poly, ref, ds)], return_counts=True), strict=True):
            out[int(v)] = out.get(int(v), 0) + int(n)
    return out


for sid in sys.argv[1:]:
    ann = read_annotation(ROOT / f"data/qc/annotations/{sid}.xml")
    with tifffile.TiffFile(ROOT / f"data/qc/reference_masks/{sid}_mask.tif") as tf:
        w0 = tf.pages[0].shape[1]
        page = next(p for p in sorted(tf.pages, key=lambda p: p.shape[1]) if p.shape[1] >= w0 / 16)   # ~16× down
        ref = page.asarray()
    ref = ref[..., 0] if ref.ndim == 3 else ref
    ds = w0 / ref.shape[1]
    inside = [any(points_in_poly(t, e).all() for e in ann.exclusion) for t in ann.tumour]
    nested = [t for t, i in zip(ann.tumour, inside, strict=True) if i]
    other = [t for t, i in zip(ann.tumour, inside, strict=True) if not i]
    print(f"{sid}: reference page {ref.shape} (÷{ds:.0f}), label values {np.unique(ref).tolist()}")
    print(f"  mask values under the tumour lesions: {values(other, ref, ds)}; "
          f"under the exclusions: {values(ann.exclusion, ref, ds)}")
    for t in nested:
        print(f"  a lesion wholly inside an exclusion: mask values {values([t], ref, ds)}")
