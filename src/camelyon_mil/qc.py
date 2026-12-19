"""Quality checks: tissue masks against the official CAMELYON16 masks, contact sheets, stain galleries."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from .config import HED_SIGMA, N_AUG_VIEWS, TARGET_MPP, TILE_PX
from .extract import ExtractOptions, NoTissueError, estimate_slide_macenko
from .grid import make_grid
from .slide import SlideReader, open_slide, pick_level
from .stain import HedPerturbation, StainEstimationError, macenko_apply, view_seed
from .store import read_mask_and_thumbnail
from .tiles import read_tile_direct
from .tissue import mask_level_image, tissue_mask

_LABEL_H = 18
_OUTLINE = (0, 170, 0)  # green: a red outline disappears into eosin pink


def official_mask_key(slide_id: str) -> str:
    return f"CAMELYON16/background_tissue/{slide_id}_tissue.tif"


def load_official_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Official tissue mask (values > 0 = tissue), resized with nearest neighbour to `shape` (rows, cols)."""
    with tifffile.TiffFile(path) as tf:
        pages = sorted(tf.pages, key=lambda p: p.shape[0])
        page = next((p for p in pages if p.shape[0] >= shape[0]), pages[-1])
        arr = page.asarray() > 0
    img = Image.fromarray(arr.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(img) > 127


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int(np.logical_and(a, b).sum()) / s


def tissue_dice(h5_path: Path, official_mask_path: Path) -> float:
    _, mask = read_mask_and_thumbnail(h5_path)
    return dice(mask, load_official_mask(official_mask_path, mask.shape))


def _grid_sheet(cells: list[Image.Image], cols: int, cell_w: int, cell_h: int) -> Image.Image:
    rows = math.ceil(len(cells) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * cell_w, (i // cols) * cell_h))
    return sheet


def contact_sheet(h5_paths: list[Path], out_png: Path, cols: int = 6, cell: int = 320) -> Path:
    if not h5_paths:
        raise ValueError("contact_sheet needs at least one feature file")
    cells = []
    for p in h5_paths:
        thumb, mask = read_mask_and_thumbnail(p)
        im = Image.fromarray(thumb).convert("RGB")
        im.thumbnail((cell, cell))                   # shrink first, so the outline stays one crisp pixel wide
        small = np.asarray(Image.fromarray(mask).resize(im.size, Image.NEAREST))
        arr = np.asarray(im).copy()
        arr[small & ~ndimage.binary_erosion(small)] = _OUTLINE
        canvas = Image.new("RGB", (cell, cell + _LABEL_H), "white")
        canvas.paste(Image.fromarray(arr), (0, _LABEL_H))
        ImageDraw.Draw(canvas).text((4, 2), p.stem, fill="black")
        cells.append(canvas)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _grid_sheet(cells, cols, cell, cell + _LABEL_H).save(out_png)
    return out_png


def augmentation_columns(reader: SlideReader, slide_id: str, n_tiles: int = 6,
                         seed: int = 0) -> list[tuple[str, torch.Tensor]]:
    """Random tissue tiles (at most n_tiles, fewer on a small slide) as raw, Macenko and HED views 0–3,
    from the extraction's own estimate and seeds."""
    level = pick_level(reader, TARGET_MPP)
    thumb, mask_mpp = mask_level_image(reader)
    grid = make_grid(reader.level_dimensions[0], reader.mpp0, tissue_mask(thumb), mask_mpp)
    if len(grid) == 0:
        raise NoTissueError(f"{slide_id}: no tissue found")
    ids = np.random.default_rng(seed).choice(len(grid), min(n_tiles, len(grid)), replace=False)
    shown = torch.from_numpy(np.stack([
        read_tile_direct(reader, *grid.coords0[i], grid.tile_size0, level).transpose(2, 0, 1) for i in ids]))
    try:
        params = estimate_slide_macenko(reader, grid, level, slide_id, ExtractOptions().macenko_sample_tiles)
        columns = [("raw", shown), ("Macenko", macenko_apply(shown, params))]
    except StainEstimationError:                     # extraction stores the raw features in this case
        columns = [("raw", shown), ("Macenko failed: raw", shown)]
    columns += [(f"HED view {v}", HedPerturbation.draw(view_seed(slide_id, v), HED_SIGMA).apply(shown))
                for v in range(N_AUG_VIEWS)]
    return columns


def augmentation_sheet(slide_path: Path, slide_id: str, out_png: Path, n_tiles: int = 6, seed: int = 0) -> Path:
    """Rows: random tissue tiles. Columns: raw, Macenko, HED views 0–3, exactly as extraction computes them."""
    columns = augmentation_columns(open_slide(slide_path), slide_id, n_tiles, seed)
    n_rows = len(columns[0][1])                      # fewer than n_tiles on a small slide
    sheet = Image.new("RGB", (len(columns) * TILE_PX, 20 + n_rows * TILE_PX), "white")
    draw = ImageDraw.Draw(sheet)
    for c, (label, batch) in enumerate(columns):
        draw.text((c * TILE_PX + 4, 4), label, fill="black")
        for r in range(n_rows):
            sheet.paste(Image.fromarray(batch[r].permute(1, 2, 0).numpy()), (c * TILE_PX, 20 + r * TILE_PX))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png
