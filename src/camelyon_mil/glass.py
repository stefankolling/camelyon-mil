"""Tinted glass (spec §4.5, check 5; review item M3): how often the CLAM tissue mask takes glass for tissue.

The mask keeps the pixels whose median-filtered saturation exceeds SAT_THRESHOLD (8/255). Clear glass lies at about
0.016–0.030; tinted glass lies above the threshold (test_116's beige glass: about 34/255), and the mask covers the
whole image. A slide's glass level is the most common median-filtered saturation (the mode of a 255-bin histogram):
on a slide that is mostly glass, that is the glass.

Black padding is not slide: CAMELYON17 centres 0, 1 and 3 store only the scanned regions, and their absent tiles decode
as black (saturation 0), so the mode would be the padding. The glass level and the mask fraction are therefore measured
over the slide pixels only (some channel >= BLACK_RGB_MAX); `black_fraction` records how much was left out. If nothing
is slide, all pixels are used. The guard mask needs no change: black has saturation 0 and is never tissue.

Two flags, kept apart in the table:
- `tinted`: the glass level reaches SAT_THRESHOLD. This is the glass problem itself.
- `flagged`: tinted, or the mask covers more than MASK_FRACTION_WARN of the image. A slide that is mostly tissue is
  flagged by the fraction alone, and then its glass level is the tissue's, not the glass's. Flagged slides are the
  ones the sheet shows.

For the owner's decision, each tinted slide is also masked with a candidate guard: the threshold raised to the glass
level + SAT_THRESHOLD (8/255 above the glass, as the fixed threshold is 8/255 above zero). A slide that is not tinted
gets no guard: its guard_threshold is SAT_THRESHOLD and its guard columns are blank. Nothing here changes a feature
file or config.MASK_METHOD: whether CAMELYON17 gets a guard is decided before stamp 1, and any change to the
extraction is Plan 3's."""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2hsv

from .config import BLACK_RGB_MAX, MASK_FRACTION_WARN, MEDIAN_PX, SAT_THRESHOLD, Paths
from .features import feature_files
from .manifest import read_records
from .probe import check_mask_method, is_probed, load_image, probe_dir
from .qc import agreement, load_official_mask
from .store import read_mask_and_thumbnail
from .tissue import tissue_mask

BINS = 255
CELL = 260                 # a sheet panel's edge, in pixels
LABEL_H = 16               # the label strip above each sheet row
COLUMNS = ["dataset", "slide_id", "center", "glass", "mask_fraction", "black_fraction", "flagged", "tinted",
           "guard_threshold", "guard_mask_fraction", "dice", "precision", "recall", "guard_dice",
           "guard_precision", "guard_recall"]
AGREEMENT = ["dice", "precision", "recall", "guard_dice", "guard_precision", "guard_recall"]


def median_saturation(rgb: np.ndarray) -> np.ndarray:
    """The saturation tissue_mask thresholds: HSV saturation (0–1), median-filtered over MEDIAN_PX pixels."""
    # Runs over any black padding too: a rim about 3 px wide at the black/slide edge is pulled toward 0, negligible
    # against a padded region hundreds of pixels across (the rim is not measured: it is outside the glass mode).
    return ndimage.median_filter(rgb2hsv(rgb)[..., 1], size=MEDIAN_PX)


def glass_level(sat: np.ndarray) -> float:
    h, edges = np.histogram(sat, bins=BINS, range=(0.0, 1.0))
    i = int(h.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def guard_threshold(level: float) -> float:
    return SAT_THRESHOLD if level < SAT_THRESHOLD else level + SAT_THRESHOLD


def assess(thumb: np.ndarray, mask: np.ndarray) -> dict:
    """The glass measures of one slide, over its non-black pixels (see the module docstring); black_fraction is the
    share left out. guard_mask is computed only for a tinted slide (else None)."""
    slide = thumb.max(axis=2) >= BLACK_RGB_MAX
    keep = slide if slide.any() else np.ones_like(slide)
    level = glass_level(median_saturation(thumb)[keep])
    fraction = float(mask[keep].mean())
    tinted = level >= SAT_THRESHOLD
    flagged = tinted or fraction > MASK_FRACTION_WARN
    t = guard_threshold(level)                 # SAT_THRESHOLD when the glass is clear
    guard = tissue_mask(thumb, sat_threshold=t) if tinted else None
    return {"glass": level, "mask_fraction": fraction,
            "black_fraction": float(1 - slide.mean()), "flagged": flagged, "tinted": tinted,
            "guard_threshold": t, "guard_mask": guard,
            "guard_mask_fraction": float(guard[keep].mean()) if guard is not None else None}


def _dimmed(thumb: np.ndarray, keep: np.ndarray) -> np.ndarray:
    arr = thumb.copy()
    arr[~keep] = (arr[~keep] * 0.35).astype(np.uint8)     # dim what the mask leaves out
    return arr


def _panels(thumb: np.ndarray, mask: np.ndarray, guard: np.ndarray | None) -> list[np.ndarray | None]:
    """The sheet's three panels, already at sheet size: the image, the image under the current mask, and under the
    guard mask (None when the slide is not tinted). Downsizing happens before the result leaves the worker."""
    im = Image.fromarray(thumb)
    im.thumbnail((CELL, CELL))
    size = im.size

    def small_mask(m: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127

    small = np.asarray(im)
    return [small.copy(), _dimmed(small, small_mask(mask)),
            _dimmed(small, small_mask(guard)) if guard is not None else None]


def _one(job: tuple[str, str, int, str, str]) -> tuple[dict, list[np.ndarray | None] | None]:
    """One slide, in a worker process: (row, sheet panels for a flagged slide, else None)."""
    dataset, sid, center, source, official = job
    if dataset == "c16":
        thumb, mask = read_mask_and_thumbnail(Path(source))
    else:
        thumb, mask = load_image(Path(source), sid)
    a = assess(thumb, mask)
    row = {"dataset": dataset, "slide_id": sid, "center": center, "glass": round(a["glass"], 4),
           "mask_fraction": round(a["mask_fraction"], 4),
           "black_fraction": round(a["black_fraction"], 4), "flagged": a["flagged"], "tinted": a["tinted"],
           "guard_threshold": round(a["guard_threshold"], 4), "guard_mask_fraction": ""}
    row.update(dict.fromkeys(AGREEMENT, ""))
    if not a["flagged"]:
        return row, None
    if a["tinted"]:
        row["guard_mask_fraction"] = round(a["guard_mask_fraction"], 4)
    if official and Path(official).exists():
        off = load_official_mask(Path(official), mask.shape)
        before = agreement(mask, off)
        row.update(dice=round(before.dice, 4), precision=round(before.precision, 4), recall=round(before.recall, 4))
        if a["tinted"]:
            after = agreement(a["guard_mask"], off)
            row.update(guard_dice=round(after.dice, 4), guard_precision=round(after.precision, 4),
                       guard_recall=round(after.recall, 4))
    return row, _panels(thumb, mask, a["guard_mask"])


def _sheet(flagged: list[tuple[dict, list[np.ndarray | None]]], out_png: Path) -> Path:
    """One row per flagged slide, in the order given: a label line, then the three panels."""
    sheet = Image.new("RGB", (3 * CELL, len(flagged) * (CELL + LABEL_H)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (row, panels) in enumerate(flagged):
        y = k * (CELL + LABEL_H)
        state = f"tinted → guard {row['guard_mask_fraction']:.2f}" if row["tinted"] else "not tinted"
        draw.text((4, y + 2), f"{row['slide_id']}  glass {row['glass']:.3f}  mask {row['mask_fraction']:.2f}  {state}",
                  fill="black")
        for j, panel in enumerate(panels):
            if panel is not None:
                sheet.paste(Image.fromarray(panel), (j * CELL, y + LABEL_H))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def run(paths: Paths, jobs: int = 4) -> dict:
    """Every CAMELYON16 feature file and every CAMELYON17 probe image. Writes data/qc/glass.csv and, for the flagged
    slides, data/qc/glass_flagged.png (image | current mask | guard mask, what a mask leaves out dimmed; a row per
    slide). A CAMELYON17 probe image made with another tissue mask than config.MASK_METHOD raises
    probe.ProbeMaskError. Returns {"rows": one dict per slide, "c17_missing": the CAMELYON17 slides with no probe
    image}."""
    records = sorted(read_records(paths.manifest), key=lambda r: r.slide_id)
    centre = {r.slide_id: r.center for r in records}
    jobs_list = []
    for sid, p in feature_files(paths, "c16").items():
        if sid not in centre:
            raise ValueError(f"feature file for {sid} has no record in the manifest ({paths.manifest})")
        jobs_list.append(("c16", sid, centre[sid], str(p), str(paths.qc / "official_masks" / f"{sid}_tissue.tif")))
    out17 = probe_dir(paths, "c17")
    missing = []
    for r in records:
        if r.dataset != "c17":
            continue
        if is_probed(out17, r.slide_id, coarse=True) and (out17 / f"{r.slide_id}.npz").exists():
            check_mask_method(out17, r.slide_id)          # the reader rule: before any worker starts
            jobs_list.append(("c17", r.slide_id, r.center, str(out17), ""))
        else:
            missing.append(r.slide_id)
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        results = list(ex.map(_one, jobs_list, chunksize=4))
    rows = [r for r, _ in results]
    paths.qc.mkdir(parents=True, exist_ok=True)
    with open(paths.qc / "glass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    flagged = [(r, p) for r, p in results if r["flagged"]]
    sheet = paths.qc / "glass_flagged.png"
    if flagged:
        _sheet(flagged, sheet)
    else:
        sheet.unlink(missing_ok=True)          # a sheet from an earlier run would describe slides no longer flagged
    return {"rows": rows, "c17_missing": missing}
