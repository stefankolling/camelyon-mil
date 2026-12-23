"""Quality checks: tissue masks against the official CAMELYON16 masks, the annotated tumour of the CAMELYON16 train
slides against the tissue mask and the kept tiles, contact sheets, stain galleries."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from .config import HED_SIGMA, N_AUG_VIEWS, TARGET_MPP, TILE_PX, Paths
from .extract import ExtractOptions, NoTissueError, estimate_slide_macenko
from .grid import make_grid
from .slide import SlideReader, open_slide, pick_level
from .stain import HedPerturbation, StainEstimationError, macenko_apply, view_seed
from .store import read_attrs, read_coords, read_mask_and_thumbnail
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


@dataclass(frozen=True)
class TissueAgreement:
    dice: float
    precision: float     # |ours ∩ official| / |ours|: the share of our mask that is tissue (1.0 if ours is empty)
    recall: float        # |ours ∩ official| / |official|: the share of the tissue we find (1.0 if there is none)


def agreement(ours: np.ndarray, official: np.ndarray) -> TissueAgreement:
    """Dice alone hides the direction of the error: precision falls when our mask claims glass, recall when it
    misses tissue."""
    inter, n_ours, n_off = int(np.logical_and(ours, official).sum()), int(ours.sum()), int(official.sum())
    return TissueAgreement(dice(ours, official), inter / n_ours if n_ours else 1.0, inter / n_off if n_off else 1.0)


def tissue_agreement(h5_path: Path, official_mask_path: Path) -> TissueAgreement:
    _, mask = read_mask_and_thumbnail(h5_path)
    return agreement(mask, load_official_mask(official_mask_path, mask.shape))


def tissue_dice(h5_path: Path, official_mask_path: Path) -> float:
    return tissue_agreement(h5_path, official_mask_path).dice


# ---------------------------------------------------------------- tumour coverage (CAMELYON16 train annotations)

TUMOUR_GROUPS = frozenset({"Tumor", "_0", "_1"})         # CAMELYON16's ASAP annotation groups
EXCLUSION_GROUPS = frozenset({"Exclusion", "_2"})        # normal tissue inside an annotated tumour: subtracted
RASTER_FACTOR = 4                                        # the annotations are rasterised at mask resolution × 4
_TRAIN_TUMOUR_ID = re.compile(r"tumor_\d{3}")


class AnnotationRefused(ValueError):
    """An annotation of a slide other than a CAMELYON16 train tumour slide was asked for. This module reads no
    hidden label: tests/test_manifest.py allows only config, bucket and manifest to name their directory."""


class AnnotationError(ValueError):
    """An annotation file that cannot be read as CAMELYON16's ASAP XML: not XML, a coordinate that is not a number,
    or an unknown group."""


def is_train_tumour(slide_id: str) -> bool:
    return _TRAIN_TUMOUR_ID.fullmatch(slide_id) is not None


def _require_train_tumour(slide_id: str) -> str:
    """The sealing rule: only the train tumour slides' annotations (tumor_NNN) are ever requested, read or stored.
    The test_* annotations would reveal which CAMELYON16 test slides hold tumour, i.e. the test labels, which stay
    hidden until the evaluation."""
    if not is_train_tumour(slide_id):
        raise AnnotationRefused(f"{slide_id!r}: only the annotations of CAMELYON16 train tumour slides (tumor_NNN) "
                                "are used; the test annotations would reveal the hidden test labels")
    return slide_id


def annotation_key(slide_id: str) -> str:
    """The bucket key of a train tumour slide's annotation; refuses any other slide (AnnotationRefused)."""
    return f"CAMELYON16/annotations/{_require_train_tumour(slide_id)}.xml"


@dataclass(frozen=True)
class Annotation:
    tumour: list[np.ndarray]      # one (K, 2) array of level-0 (x, y) pixels per annotated lesion
    exclusion: list[np.ndarray]   # the same, for the areas subtracted from the tumour


def read_annotation(path: Path) -> Annotation:
    """An ASAP annotation file (CAMELYON16): groups Tumor, _0 and _1 are tumour, Exclusion and _2 are subtracted.
    The file must be named after a train tumour slide (AnnotationRefused, raised before it is opened). A file that
    cannot be read raises AnnotationError (any other group, a coordinate that is not a number, not XML)."""
    _require_train_tumour(Path(path).stem)
    return _parse_asap(path)


def _parse_asap(path: Path) -> Annotation:
    """The ASAP XML of any annotation file, with no check of whose slide it is: the callers own that rule
    (read_annotation: train tumour slides; explain.read_test_annotation: behind the stamp-2 gate)."""
    name = Path(path).name
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise AnnotationError(f"{name}: not XML ({e})") from e
    tumour, exclusion = [], []
    for a in root.iter("Annotation"):
        group = a.get("PartOfGroup")
        try:
            pts = np.array([(float(c.get("X")), float(c.get("Y"))) for c in a.iter("Coordinate")],
                           float).reshape(-1, 2)
        except (TypeError, ValueError) as e:
            raise AnnotationError(f"{name}: a coordinate of {a.get('Name')!r} is not a number ({e})") from e
        if group in TUMOUR_GROUPS:
            tumour.append(pts)
        elif group in EXCLUSION_GROUPS:
            exclusion.append(pts)
        else:
            raise AnnotationError(f"{name}: unknown annotation group {group!r}")
    return Annotation(tumour, exclusion)


@dataclass(frozen=True)
class TumourCoverage:
    slide_id: str
    mask_method: str          # the feature file's tissue mask ("none": recorded none, i.e. the Otsu mask)
    lesions: int              # annotated tumour regions
    tumour_mm2: float         # annotated tumour area, exclusions subtracted
    pct_in_mask: float        # % of that area inside the tissue mask (nan without tumour area)
    pct_in_tiles: float       # % inside the kept tiles
    lesions_missed: int       # lesions that no kept tile touches
    lesions_unmeasured: int   # lesions without a pixel in the mask's raster (e.g. after a scale error)
    lesions_excluded: int     # lesions wholly inside exclusions: counted as tumour for the criterion
    lesions_excluded_missed: int  # of those, the ones whose own polygon no kept tile touches: they fail it


class Coverage(NamedTuple):
    """tumour_coverage's result: TumourCoverage without the slide and its mask method."""
    lesions: int
    tumour_mm2: float
    pct_in_mask: float
    pct_in_tiles: float
    lesions_missed: int
    lesions_unmeasured: int
    lesions_excluded: int
    lesions_excluded_missed: int


def _window(pts: np.ndarray, w: int, h: int) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1): the raster pixels around points given in raster pixels, with a margin for the pixels a
    polygon's edge fills, clipped to w × h."""
    if not len(pts):
        return 0, 0, 0, 0
    lo, hi = np.floor(pts.min(0)) - 1, np.ceil(pts.max(0)) + 2
    return (int(np.clip(lo[0], 0, w)), int(np.clip(lo[1], 0, h)), int(np.clip(hi[0], 0, w)),
            int(np.clip(hi[1], 0, h)))


def _raster(polygons: list[np.ndarray], size: tuple[int, int], origin: tuple[int, int],
            minus: list[np.ndarray] = ()) -> np.ndarray:
    """The polygons (raster pixels) filled into a (cols, rows) image whose top-left pixel is origin, then `minus`
    cleared. A single point fills its pixel."""
    im = Image.new("1", size)
    draw = ImageDraw.Draw(im)
    for value, polys in ((1, polygons), (0, minus)):
        for p in polys:
            q = [(x - origin[0], y - origin[1]) for x, y in p]
            if len(q) == 1:
                draw.point(q, fill=value)
            elif q:
                draw.polygon(q, fill=value)
    return np.asarray(im)


def tumour_coverage(ann: Annotation, mask: np.ndarray, mask_mpp: float, coords0: np.ndarray, tile_size0: float,
                    mpp0: float, factor: int = RASTER_FACTOR) -> Coverage:
    """The annotation against a tissue mask (at mask_mpp µm/px) and the kept tiles (level-0 top-left corners coords0,
    edge tile_size0 level-0 px).

    The tumour (exclusions subtracted) is rasterised at factor × the mask resolution, over the window its lesions
    span. A raster pixel is in a tile if it overlaps the tile at all. Each lesion falls into one of three classes:
    - measured: some of its tumour pixels survive the exclusions; it is missed if none of them is in a tile;
    - excluded: its own polygon has pixels in the raster, but none survive the exclusions. The challenge's reference
      masks disagree on such lesions (tumor_088's erases its one, tumor_110's keeps both as tumour), so it is taken
      as tumour for the criterion, conservatively: it is excluded-missed if no tile touches its own polygon,
      exclusions ignored. It adds no tumour area;
    - unmeasured: its polygon has no pixel in the raster at all (coordinates beyond the slide, e.g. after a scale
      error). A gate on the missed lesions alone would pass it unseen, so `cm qc-tumour` requires 0 of these."""
    scale = mpp0 / mask_mpp * factor                       # raster pixels per level-0 pixel
    h, w = mask.shape[0] * factor, mask.shape[1] * factor
    tumour_px = [p * scale for p in ann.tumour]
    exclusion_px = [p * scale for p in ann.exclusion]
    n = len(tumour_px)
    x0, y0, x1, y1 = _window(np.concatenate(tumour_px) if n else np.zeros((0, 2)), w, h)
    if x1 <= x0 or y1 <= y0:
        return Coverage(n, 0.0, math.nan, math.nan, 0, n, 0, 0)
    tumour = _raster(tumour_px, (x1 - x0, y1 - y0), (x0, y0), exclusion_px)
    tiles = np.zeros_like(tumour)
    for tx, ty in np.asarray(coords0, float).reshape(-1, 2):
        c0, c1 = math.floor(tx * scale) - x0, math.ceil((tx + tile_size0) * scale) - x0
        r0, r1 = math.floor(ty * scale) - y0, math.ceil((ty + tile_size0) * scale) - y0
        if c1 > 0 and r1 > 0 and c0 < tiles.shape[1] and r0 < tiles.shape[0]:
            tiles[max(r0, 0):r1, max(c0, 0):c1] = True
    missed = unmeasured = excluded = excluded_missed = 0
    for p in tumour_px:
        a0, b0, a1, b1 = _window(p, w, h)
        a0, b0, a1, b1 = max(a0, x0) - x0, max(b0, y0) - y0, min(a1, x1) - x0, min(b1, y1) - y0
        own = (_raster([p], (a1 - a0, b1 - b0), (x0 + a0, y0 + b0)) if a1 > a0 and b1 > b0
               else np.zeros((0, 0), bool))
        in_tiles = tiles[b0:b1, a0:a1]
        if not own.any():
            unmeasured += 1
        elif (lesion := own & tumour[b0:b1, a0:a1]).any():
            missed += not (lesion & in_tiles).any()
        else:
            excluded += 1
            excluded_missed += not (own & in_tiles).any()
    counts = missed, unmeasured, excluded, excluded_missed
    rr, cc = np.nonzero(tumour)
    area = len(rr)
    if not area:
        return Coverage(n, 0.0, math.nan, math.nan, *counts)
    in_mask = int(mask[(rr + y0) // factor, (cc + x0) // factor].sum())
    in_tiles = int(tiles[rr, cc].sum())
    return Coverage(n, area * (mask_mpp / factor / 1000) ** 2, 100.0 * in_mask / area, 100.0 * in_tiles / area,
                    *counts)


def slide_tumour_coverage(h5_path: Path, annotation_path: Path, factor: int = RASTER_FACTOR) -> TumourCoverage:
    """tumour_coverage of a feature file's stored tissue mask and kept tiles, against the slide's annotation."""
    _, mask = read_mask_and_thumbnail(h5_path)
    attrs = read_attrs(h5_path)
    coords0, tile_size0 = read_coords(h5_path)
    cov = tumour_coverage(read_annotation(annotation_path), mask, attrs["mask_mpp"], coords0, tile_size0,
                          attrs["mpp0"], factor)
    return TumourCoverage(Path(h5_path).stem, attrs.get("mask_method") or "none", *cov)


def _grid_sheet(cells: list[Image.Image], cols: int, cell_w: int, cell_h: int) -> Image.Image:
    rows = math.ceil(len(cells) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * cell_w, (i // cols) * cell_h))
    return sheet


def contact_sheet_cells(items: Iterable[tuple[str, np.ndarray | None, np.ndarray | None]], out_png: Path,
                        cols: int = 6, cell: int = 320) -> Path:
    """A grid of cells (slide_id, thumbnail, mask), each labelled with its slide id and the mask's outline drawn on the
    thumbnail. An item whose thumbnail or mask is None is a grey cell labelled "no image". Items are read one at a time
    (a generator keeps only the cells in memory)."""
    cells = []
    for slide_id, thumb, mask in items:
        canvas = Image.new("RGB", (cell, cell + _LABEL_H), "white")
        if thumb is None or mask is None:
            canvas.paste(Image.new("RGB", (cell, cell), (200, 200, 200)), (0, _LABEL_H))
            ImageDraw.Draw(canvas).text((4, 2), f"{slide_id}  no image", fill="black")
            cells.append(canvas)
            continue
        im = Image.fromarray(thumb).convert("RGB")
        im.thumbnail((cell, cell))                   # shrink first, so the outline stays one crisp pixel wide
        small = np.asarray(Image.fromarray(mask).resize(im.size, Image.NEAREST))
        arr = np.asarray(im).copy()
        arr[small & ~ndimage.binary_erosion(small)] = _OUTLINE
        canvas.paste(Image.fromarray(arr), (0, _LABEL_H))
        ImageDraw.Draw(canvas).text((4, 2), slide_id, fill="black")
        cells.append(canvas)
    if not cells:
        raise ValueError("a contact sheet needs at least one cell")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _grid_sheet(cells, cols, cell, cell + _LABEL_H).save(out_png)
    return out_png


def contact_sheet(h5_paths: list[Path], out_png: Path, cols: int = 6, cell: int = 320) -> Path:
    if not h5_paths:
        raise ValueError("contact_sheet needs at least one feature file")
    return contact_sheet_cells(((p.stem, *read_mask_and_thumbnail(p)) for p in h5_paths), out_png, cols, cell)


C17_SHEET_SLIDES = 100       # slides per CAMELYON17 contact sheet page


def c17_contact_sheets(paths: Paths, per_page: int = C17_SHEET_SLIDES, cols: int = 10, cell: int = 256) -> list[Path]:
    """Contact sheets of every CAMELYON17 slide's probe image (spec §4.5, check 5): data/qc/contact_sheet_c17_<n>.png,
    per_page slides each in slide-id order, cells drawn as contact_sheet draws CAMELYON16's. A slide whose probe has no
    image (not probed, or its JSON records none) is a grey cell labelled "no image". Every probed slide's mask
    method is checked, then the pages of an earlier run are removed and the new ones drawn: a mismatch leaves the
    earlier pages untouched. A probe image made with another tissue mask raises probe.ProbeMaskError."""
    from .manifest import read_records
    from .probe import check_mask_method, is_probed, load_image, probe_dir

    out17 = probe_dir(paths, "c17")
    ids = sorted(r.slide_id for r in read_records(paths.manifest) if r.dataset == "c17")
    if not ids:
        raise ValueError(f"no CAMELYON17 slides in {paths.manifest}")

    def items(chunk: list[str]):
        for sid in chunk:
            if is_probed(out17, sid, coarse=True) and (out17 / f"{sid}.npz").exists():
                yield (sid, *load_image(out17, sid))
            else:
                yield sid, None, None

    for sid in ids:                                  # refuse before deleting anything: no partial set
        if is_probed(out17, sid, coarse=True) and (out17 / f"{sid}.npz").exists():
            check_mask_method(out17, sid)
    for old in paths.qc.glob("contact_sheet_c17_*.png"):
        old.unlink()
    return [contact_sheet_cells(items(ids[i:i + per_page]), paths.qc / f"contact_sheet_c17_{n}.png", cols, cell)
            for n, i in enumerate(range(0, len(ids), per_page), 1)]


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
