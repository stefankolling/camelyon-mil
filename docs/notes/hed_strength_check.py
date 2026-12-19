"""Reproduce the HED-light strength table in docs/notes/hed-augmentation.md.

Compares our HedPerturbation (current scikit-image stain units, no clamp) with the scikit-image <= 0.17
formula that Tellez et al. ran in 2018-2019 (separate_stains: -log10(rgb + 2); combine_stains: 10**(-x) - 2).
Needs the tumor_108 slide in data/slides. Run: uv run python docs/notes/hed_strength_check.py
"""

import numpy as np
import torch
from skimage.color import hed_from_rgb, rgb_from_hed

from camelyon_mil import config, grid, slide, tiles, tissue
from camelyon_mil.stain import HedPerturbation

N_TILES, N_DRAWS = 48, 60


def old_skimage(img01: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    stains = -np.log10(img01 + 2) @ hed_from_rgb
    rgb = np.power(10, -((stains * alpha + beta) @ rgb_from_hed)) - 2
    return np.clip(rgb, 0, 1)


def ours(x_nchw: torch.Tensor, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    y = HedPerturbation(tuple(alpha.tolist()), tuple(beta.tolist())).apply(x_nchw)
    return y.numpy().transpose(0, 2, 3, 1).astype(np.float64) / 255


def strength(fn, x01: np.ndarray, sigma: float) -> tuple[float, float]:
    d = []
    for k in range(N_DRAWS):
        rng = np.random.default_rng(k)
        alpha, beta = rng.uniform(1 - sigma, 1 + sigma, 3), rng.uniform(-sigma, sigma, 3)
        d.append(np.abs(fn(alpha, beta) - x01).mean() * 255)
    return float(np.mean(d)), float(np.percentile(d, 90))


def main() -> None:
    reader = slide.open_slide(config.project_paths().slides / "tumor_108.tif")
    thumb, mask_mpp = tissue.mask_level_image(reader)
    g = grid.make_grid(reader.level_dimensions[0], reader.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    level = slide.pick_level(reader, config.TARGET_MPP)
    ids = np.random.default_rng(0).choice(len(g), N_TILES, replace=False)
    x = np.stack([tiles.read_tile_direct(reader, *g.coords0[i], g.tile_size0, level) for i in ids])
    x01 = x.astype(np.float64) / 255
    x_nchw = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
    rows = [("scikit-image <= 0.17 formula", 0.05, lambda a, b: old_skimage(x01, a, b)),
            ("ours (HedPerturbation)", 0.05, lambda a, b: ours(x_nchw, a, b)),
            ("scikit-image <= 0.17 formula, HED-strong", 0.20, lambda a, b: old_skimage(x01, a, b))]
    print(f"{N_TILES} tiles of tumor_108, {N_DRAWS} draws: mean abs change per pixel (grey levels), 90th percentile")
    for name, sigma, fn in rows:
        mean, p90 = strength(fn, x01, sigma)
        print(f"{name:45s} sigma {sigma:.2f}  {mean:6.1f}  {p90:6.1f}")


if __name__ == "__main__":
    main()
