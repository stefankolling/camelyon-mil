"""Extract all feature sets for one slide: tissue → 112 µm grid → regions → fixed batches → encoders."""
from __future__ import annotations

import functools
import io
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import __version__
from .config import (
    BATCH_SIZE,
    HED_SIGMA,
    JPEG_QUALITY,
    MASK_METHOD,
    N_AUG_VIEWS,
    NUM_WORKERS,
    REGION_TILES,
    TARGET_MPP,
    TILE_PX,
    TILE_UM,
)
from .encoders import Encoder, pick_device
from .grid import TileGrid, make_grid
from .slide import SlideReader, level_mpp, open_slide, pick_level
from .stain import (
    HedPerturbation,
    MacenkoParams,
    StainEstimationError,
    macenko_apply,
    macenko_estimate,
    sample_pixels,
    view_seed,
)
from .store import RESERVED_ATTRS, write_slide
from .tiles import RegionTiles, collate_regions, fixed_batches, read_tile_direct
from .tissue import mask_level_image, tissue_mask


@dataclass(frozen=True)
class ExtractOptions:
    with_views: bool = False       # HED-augmented views: CAMELYON16 training slides
    keep_jpeg: bool = False        # keep the tiles themselves: CAMELYON16 test slides
    macenko: bool = True
    batch_size: int = BATCH_SIZE
    region_tiles: int = REGION_TILES
    num_workers: int = NUM_WORKERS
    n_views: int = N_AUG_VIEWS
    hed_sigma: float = HED_SIGMA
    macenko_sample_tiles: int = 64
    allow_upsampling: bool = False  # tests only: their synthetic slides are deliberately coarse


# Every attr extract_slide writes. extra_attrs must not reuse one (tests check the list stays complete).
CORE_ATTRS = frozenset({
    "slide_id", "level", "level_mpp", "mask_mpp", "mask_method", "mask_fraction", "tile_um", "tile_px", "n_tiles",
    "phikon_revision", "metadata", "code_version", "code_commit", "macenko", "macenko_error", "macenko_failed",
    "hed_views", "seconds", "timings",
}) | RESERVED_ATTRS


_REPO_ROOT = Path(__file__).resolve().parents[2]       # src/camelyon_mil/extract.py -> the repository


def git_commit(root: Path = _REPO_ROOT) -> str:
    """HEAD of the repository at root, with "+dirty" if `git status --porcelain` lists anything; else "unknown"."""
    if not (root / ".git").exists():                  # e.g. installed from a wheel: no repository of our own
        return "unknown"
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                                  timeout=30).stdout.strip()
        head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return head + ("+dirty" if status else "")


@functools.cache
def code_commit() -> str:
    """git_commit() of the running code, computed once per process."""
    return git_commit()


MAX_PIXEL_ANISOTROPY = 0.01   # |mpp_x - mpp_y| / mpp_x: the micrometre grid assumes square pixels


class NoTissueError(RuntimeError):
    pass


class ResolutionError(ValueError):
    pass


@dataclass(frozen=True, eq=False)   # compared by identity: it holds arrays
class SlidePlan:
    level: int              # the extraction level
    level_mpp: float
    thumb: np.ndarray       # the tissue-mask level, RGB
    mask_mpp: float
    mask: np.ndarray
    grid: TileGrid


def plan_slide(reader: SlideReader, allow_upsampling: bool = False, slide_id: str = "slide") -> SlidePlan:
    """Level, tissue mask and tile grid of a slide: everything extraction decides before it reads a tile.

    Raises ResolutionError (pixels not square, or the finest level coarser than TARGET_MPP unless allow_upsampling),
    tissue.MaskLevelError (no level coarse enough for the mask) and NoTissueError (an empty grid). Shared by
    extract_slide and the sparse fetcher (sparse.py), so the tiles fetched are the tiles extraction reads."""
    if abs(reader.mpp0 - reader.mpp0_y) / reader.mpp0 > MAX_PIXEL_ANISOTROPY:
        raise ResolutionError(f"{slide_id}: pixels are not square ({reader.mpp0:.4f} × {reader.mpp0_y:.4f} µm); "
                              "the 112 µm grid assumes they are")
    level = pick_level(reader, TARGET_MPP)
    lmpp = level_mpp(reader, level)
    if lmpp > TARGET_MPP * 1.05 and not allow_upsampling:
        raise ResolutionError(f"{slide_id}: the finest level is {lmpp:.3f} µm/px, coarser than {TARGET_MPP} µm/px; "
                              "tiles would be upsampled")
    thumb, mask_mpp = mask_level_image(reader)
    mask = tissue_mask(thumb)
    grid = make_grid(reader.level_dimensions[0], reader.mpp0, mask, mask_mpp)
    if len(grid) == 0:
        raise NoTissueError(f"{slide_id}: no tissue found")
    return SlidePlan(level, lmpp, thumb, mask_mpp, mask, grid)


def encode_jpeg(tile_chw_uint8: torch.Tensor, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(tile_chw_uint8.permute(1, 2, 0).numpy()).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def estimate_slide_macenko(reader: SlideReader, grid: TileGrid, level: int, slide_id: str,
                           n_sample: int = 64) -> MacenkoParams:
    """Stain vectors from a fixed random sample of the slide's tissue tiles (seeded by the slide ID).
    Raises StainEstimationError. Used by extraction and by the QC gallery, so both show the same colours."""
    rng = np.random.default_rng(view_seed(slide_id, -1))
    pick = rng.choice(len(grid), min(len(grid), n_sample), replace=False)
    sample = np.stack([read_tile_direct(reader, *grid.coords0[i], grid.tile_size0, level).transpose(2, 0, 1)
                       for i in pick])
    return macenko_estimate(sample_pixels(sample, seed=0))


def extract_slide(slide_path: Path | str, slide_id: str, out_path: Path, encoders: dict[str, Encoder],
                  opts: ExtractOptions | None = None,
                  reader_factory: Callable[[Path | str], SlideReader] = open_slide,
                  device: torch.device | None = None, variant_encoder: str = "phikon",
                  extra_attrs: dict | None = None) -> dict:
    opts = opts or ExtractOptions()
    if clash := CORE_ATTRS & set(extra_attrs or {}):
        raise ValueError(f"{slide_id}: extra_attrs reuse core attrs {sorted(clash)}")
    device = device or pick_device()
    timings: dict[str, float] = defaultdict(float)
    t_start = time.perf_counter()
    reader = reader_factory(slide_path)
    plan = plan_slide(reader, opts.allow_upsampling, slide_id)
    level, lmpp, thumb, mask_mpp, mask, grid = (plan.level, plan.level_mpp, plan.thumb, plan.mask_mpp, plan.mask,
                                                plan.grid)
    n = len(grid)
    attrs: dict = {
        "slide_id": slide_id, "level": level, "level_mpp": lmpp,          # mpp0: set by write_slide
        "mask_mpp": mask_mpp, "mask_method": MASK_METHOD,     # runner.is_done: a file made otherwise is redone
        "mask_fraction": float(mask.mean()),                    # the share of the mask-level image that is tissue
        "tile_um": TILE_UM, "tile_px": TILE_PX, "n_tiles": n,
        "phikon_revision": getattr(encoders.get("phikon"), "revision", "unknown"),   # what was actually loaded
        "metadata": reader.metadata(), "code_version": __version__, "code_commit": code_commit(),
        **(extra_attrs or {}),
    }
    timings["setup"] = time.perf_counter() - t_start

    mac, mac_error = None, ""
    if opts.macenko:
        t = time.perf_counter()
        try:
            mac = estimate_slide_macenko(reader, grid, level, slide_id, opts.macenko_sample_tiles)
            attrs["macenko"] = {"he": mac.he, "max_c": mac.max_c}
        except StainEstimationError as e:
            mac_error = str(e)
            attrs["macenko_error"] = mac_error
        attrs["macenko_failed"] = mac is None
        timings["macenko_estimate"] = time.perf_counter() - t

    views = ([HedPerturbation.draw(view_seed(slide_id, v), opts.hed_sigma) for v in range(opts.n_views)]
             if opts.with_views else [])
    if views:
        attrs["hed_views"] = [{"alpha": p.alpha, "beta": p.beta} for p in views]

    var = encoders[variant_encoder]
    feats = {f"{name}_raw": np.zeros((n, enc.dim), np.float16) for name, enc in encoders.items()}
    if mac is not None:
        feats[f"{variant_encoder}_macenko"] = np.zeros((n, var.dim), np.float16)
    if views:
        feats[f"{variant_encoder}_hed"] = np.zeros((len(views), n, var.dim), np.float16)
    jpegs: list[bytes] | None = [b""] * n if opts.keep_jpeg else None
    written = np.zeros(n, bool)                   # every row must be filled before the file is written

    dataset = RegionTiles(functools.partial(reader_factory, slide_path), grid, level,
                          reader.level_downsamples[level], opts.region_tiles)
    loader = DataLoader(dataset, batch_size=4, num_workers=opts.num_workers, collate_fn=collate_regions,
                        prefetch_factor=4 if opts.num_workers else None)
    batches = iter(fixed_batches(loader, opts.batch_size))
    while True:
        t = time.perf_counter()
        nxt = next(batches, None)
        timings["read_wait"] += time.perf_counter() - t
        if nxt is None:
            break
        batch, idx, n_valid = nxt
        real = idx[:n_valid].numpy()
        written[real] = True
        x = batch.to(device)
        for name, enc in encoders.items():        # .numpy() waits for the GPU, so the timings are honest
            t = time.perf_counter()
            feats[f"{name}_raw"][real] = enc(x)[:n_valid].numpy()
            timings[f"{name}_raw"] += time.perf_counter() - t
        if mac is not None:
            t = time.perf_counter()
            feats[f"{variant_encoder}_macenko"][real] = var(macenko_apply(x, mac))[:n_valid].numpy()
            timings["macenko"] += time.perf_counter() - t
        if views:
            t = time.perf_counter()
            for v, p in enumerate(views):
                feats[f"{variant_encoder}_hed"][v, real] = var(p.apply(x))[:n_valid].numpy()
            timings["hed"] += time.perf_counter() - t
        if jpegs is not None:
            t = time.perf_counter()
            for k, i in enumerate(real):
                jpegs[i] = encode_jpeg(batch[k])
            timings["jpeg"] += time.perf_counter() - t

    if not written.all():
        raise RuntimeError(f"{slide_id}: {int((~written).sum())} of {n} tiles were never encoded")
    if opts.macenko and mac is None:              # no normalisation possible: A-mac sees raw features
        feats[f"{variant_encoder}_macenko"] = feats[f"{variant_encoder}_raw"]
    seconds = time.perf_counter() - t_start
    attrs["seconds"] = seconds
    attrs["timings"] = {k: round(v, 2) for k, v in timings.items()}
    write_slide(out_path, coords0=grid.coords0, tile_size0=grid.tile_size0, mpp0=reader.mpp0, features=feats,
                thumbnail=thumb, tissue_mask=mask, attrs=attrs, tiles_jpeg=jpegs)
    return {"slide_id": slide_id, "n_tiles": n, "seconds": round(seconds, 1),
            "tiles_per_s": round(n / seconds, 1), "macenko_error": mac_error, "timings": attrs["timings"],
            "mask_fraction": attrs["mask_fraction"]}
