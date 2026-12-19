"""Stain transforms in torch, so they run on the GPU inside the extraction batch.

HED: colour deconvolution after Ruifrok & Johnston, the same maths as skimage.color.rgb2hed and
hed2rgb. Augmentation after Tellez et al. 2019 (definition: docs/notes/hed-augmentation.md).
Macenko et al. 2009: stain vectors estimated once per slide, then applied to every tile."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from skimage.color.colorconv import hed_from_rgb, rgb_from_hed

_LOG_ADJUST = math.log(1e-6)   # negative; skimage's normalisation constant

MACENKO_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MACENKO_MAXC_REF = np.array([1.9705, 1.0308])
IO = 240.0


def rgb_to_hed(x: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    m = torch.as_tensor(hed_from_rgb, dtype=torch.float32, device=x.device)
    logs = torch.log(x.float().clamp_min(1e-6)) / _LOG_ADJUST
    stains = torch.einsum("bchw,cd->bdhw", logs, m)
    return stains.clamp_min(0) if clamp else stains


def hed_to_rgb(stains: torch.Tensor) -> torch.Tensor:
    m = torch.as_tensor(rgb_from_hed, dtype=torch.float32, device=stains.device)
    log_rgb = -torch.einsum("bchw,cd->bdhw", stains * (-_LOG_ADJUST), m)
    return torch.exp(log_rgb).clamp(0, 1)


@dataclass(frozen=True)
class HedPerturbation:
    alpha: tuple[float, float, float]
    beta: tuple[float, float, float]

    @staticmethod
    def draw(seed: int, sigma: float) -> HedPerturbation:
        rng = np.random.default_rng(seed)
        return HedPerturbation(tuple(rng.uniform(1 - sigma, 1 + sigma, 3).tolist()),
                               tuple(rng.uniform(-sigma, sigma, 3).tolist()))

    def apply(self, x_uint8: torch.Tensor) -> torch.Tensor:
        dev = x_uint8.device
        a = torch.tensor(self.alpha, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        b = torch.tensor(self.beta, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        y = hed_to_rgb(rgb_to_hed(x_uint8.float() / 255, clamp=False) * a + b)
        return (y * 255).round().clamp(0, 255).to(torch.uint8)


def view_seed(slide_id: str, view: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{slide_id}:{view}".encode()).digest()[:8], "little")


class StainEstimationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MacenkoParams:
    he: np.ndarray      # (3, 2): haematoxylin column, then eosin column
    max_c: np.ndarray   # (2,): 99th-percentile concentrations


def macenko_estimate(pixels: np.ndarray, io: float = IO, alpha: float = 1.0, beta: float = 0.15,
                     min_pixels: int = 1000) -> MacenkoParams:
    od = -np.log((pixels.reshape(-1, 3).astype(np.float64) + 1) / io)
    od_hat = od[np.all(od > beta, axis=1)]
    if len(od_hat) < min_pixels:
        raise StainEstimationError(f"only {len(od_hat)} stained pixels")
    _, eig = np.linalg.eigh(np.cov(od_hat.T))
    plane = eig[:, 1:3]
    plane = plane * np.where(plane.sum(axis=0, keepdims=True) < 0, -1.0, 1.0)  # fix eigenvector signs
    proj = od_hat @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)
    he = he / np.linalg.norm(he, axis=0, keepdims=True)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    max_c = np.percentile(conc, 99, axis=1)
    if np.any(max_c <= 0) or np.any(he.sum(axis=0) <= 0):
        raise StainEstimationError("degenerate stain vectors")
    return MacenkoParams(he, max_c)


def macenko_apply(x_uint8: torch.Tensor, params: MacenkoParams, he_ref: np.ndarray = MACENKO_HE_REF,
                  maxc_ref: np.ndarray = MACENKO_MAXC_REF, io: float = IO) -> torch.Tensor:
    dev = x_uint8.device
    b, _, h, w = x_uint8.shape
    od = -torch.log((x_uint8.float() + 1) / io).reshape(b, 3, -1)
    pinv = torch.as_tensor(np.linalg.pinv(params.he), dtype=torch.float32, device=dev)          # (2, 3)
    conc = torch.einsum("kc,bcn->bkn", pinv, od)
    conc = conc * torch.as_tensor(maxc_ref / params.max_c, dtype=torch.float32, device=dev).view(1, 2, 1)
    ref = torch.as_tensor(he_ref, dtype=torch.float32, device=dev)
    # "- 1" inverts the "+ 1" in the optical density, so a slide already at the reference is unchanged
    out = io * torch.exp(-torch.einsum("ck,bkn->bcn", ref, conc)) - 1
    return out.clamp(0, 255).round().to(torch.uint8).reshape(b, 3, h, w)


def sample_pixels(tiles: np.ndarray, max_pixels: int = 200_000, seed: int = 0) -> np.ndarray:
    px = tiles.transpose(0, 2, 3, 1).reshape(-1, 3)
    if len(px) > max_pixels:
        px = px[np.random.default_rng(seed).choice(len(px), max_pixels, replace=False)]
    return px
