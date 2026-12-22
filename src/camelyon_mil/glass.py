"""Tinted glass (spec §4.5, check 5; review item M3): how often the CLAM tissue mask takes glass for tissue.

The mask keeps the pixels whose median-filtered saturation exceeds SAT_THRESHOLD (8/255). Clear glass lies at about
0.016–0.030; tinted glass lies above the threshold (test_116's beige glass: about 34/255), and the mask covers the
whole image. A slide's glass level is the most common median-filtered saturation (the mode of a 255-bin histogram):
on a slide that is mostly glass, that is the glass. A slide is flagged if its glass level reaches SAT_THRESHOLD or
its mask covers more than MASK_FRACTION_WARN of the image; a slide that is mostly tissue is flagged too, and its
glass level is then the tissue's (the sheet shows which).

For the owner's decision, each flagged slide is also masked with a candidate guard: the threshold raised to the glass
level + SAT_THRESHOLD (8/255 above the glass, as the fixed threshold is 8/255 above zero). The guard changes nothing on
a slide whose glass level is below SAT_THRESHOLD. Nothing here changes a feature file or config.MASK_METHOD: whether
CAMELYON17 gets a guard is decided before stamp 1, and any change to the extraction is Plan 3's."""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2hsv

from .config import MASK_FRACTION_WARN, MEDIAN_PX, SAT_THRESHOLD, Paths
from .features import feature_files
from .manifest import read_records
from .probe import is_probed, load_image, probe_dir
from .qc import agreement, load_official_mask
from .store import read_mask_and_thumbnail
from .tissue import tissue_mask

BINS = 255
COLUMNS = ["dataset", "slide_id", "center", "glass", "mask_fraction", "flagged", "guard_threshold",
           "guard_mask_fraction", "dice", "precision", "recall", "guard_dice", "guard_precision", "guard_recall"]


def median_saturation(rgb: np.ndarray) -> np.ndarray:
    """The saturation tissue_mask thresholds: HSV saturation (0–1), median-filtered over MEDIAN_PX pixels."""
    return ndimage.median_filter(rgb2hsv(rgb)[..., 1], size=MEDIAN_PX)


def glass_level(sat: np.ndarray) -> float:
    h, edges = np.histogram(sat, bins=BINS, range=(0.0, 1.0))
    i = int(h.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def guard_threshold(level: float) -> float:
    return SAT_THRESHOLD if level < SAT_THRESHOLD else level + SAT_THRESHOLD


def assess(thumb: np.ndarray, mask: np.ndarray) -> dict:
    level = glass_level(median_saturation(thumb))
    fraction = float(mask.mean())
    flagged = level >= SAT_THRESHOLD or fraction > MASK_FRACTION_WARN
    t = guard_threshold(level)
    return {"glass": level, "mask_fraction": fraction, "flagged": flagged, "guard_threshold": t,
            "guard_mask": tissue_mask(thumb, sat_threshold=t) if flagged else None}


def _one(job: tuple[str, str, int, str, str]) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """One slide, in a worker process: (row, thumbnail, guard mask); the images only for a flagged slide."""
    dataset, sid, center, source, official = job
    if dataset == "c16":
        thumb, mask = read_mask_and_thumbnail(Path(source))
    else:
        thumb, mask = load_image(Path(source), sid)
    a = assess(thumb, mask)
    row = {"dataset": dataset, "slide_id": sid, "center": center, "glass": round(a["glass"], 4),
           "mask_fraction": round(a["mask_fraction"], 4), "flagged": a["flagged"],
           "guard_threshold": round(a["guard_threshold"], 4), "guard_mask_fraction": ""}
    row.update(dict.fromkeys(COLUMNS[8:], ""))
    if not a["flagged"]:
        return row, None, None
    row["guard_mask_fraction"] = round(float(a["guard_mask"].mean()), 4)
    if official and Path(official).exists():
        off = load_official_mask(Path(official), mask.shape)
        before, after = agreement(mask, off), agreement(a["guard_mask"], off)
        row.update(dice=round(before.dice, 4), precision=round(before.precision, 4), recall=round(before.recall, 4),
                   guard_dice=round(after.dice, 4), guard_precision=round(after.precision, 4),
                   guard_recall=round(after.recall, 4))
    return row, thumb, a["guard_mask"]


def _sheet(flagged: list[tuple[dict, np.ndarray, np.ndarray]], masks: dict[str, np.ndarray], out_png: Path,
           cell: int = 260) -> Path:
    rows = []
    for row, thumb, guard in flagged:
        canvas = Image.new("RGB", (3 * cell, cell + 16), "white")
        for k, overlay in enumerate((None, masks[row["slide_id"]], guard)):
            arr = thumb.copy()
            if overlay is not None:
                arr[~overlay] = (arr[~overlay] * 0.35).astype(np.uint8)     # dim what the mask leaves out
            im = Image.fromarray(arr)
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"{row['slide_id']}  glass {row['glass']:.3f}  mask "
                                    f"{row['mask_fraction']:.2f} → guard {row['guard_mask_fraction']:.2f}",
                                    fill="black")
        rows.append(canvas)
    sheet = Image.new("RGB", (3 * cell, max(1, len(rows)) * (cell + 16)), "white")
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * (cell + 16)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def run(paths: Paths, jobs: int = 4) -> list[dict]:
    """Every CAMELYON16 feature file and every CAMELYON17 probe image: writes data/qc/glass.csv and, for the
    flagged slides, data/qc/glass_flagged.png (image | current mask | guard mask; what a mask leaves out is
    dimmed)."""
    records = sorted(read_records(paths.manifest), key=lambda r: r.slide_id)
    centre = {r.slide_id: r.center for r in records}
    jobs_list = [("c16", sid, centre[sid], str(p), str(paths.qc / "official_masks" / f"{sid}_tissue.tif"))
                 for sid, p in feature_files(paths, "c16").items()]
    out17 = probe_dir(paths, "c17")
    jobs_list += [("c17", r.slide_id, r.center, str(out17), "") for r in records
                  if r.dataset == "c17" and is_probed(out17, r.slide_id, coarse=True)
                  and (out17 / f"{r.slide_id}.npz").exists()]
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        results = list(ex.map(_one, jobs_list, chunksize=4))
    rows = [r for r, _, _ in results]
    with open(paths.qc / "glass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    flagged = [(r, t, g) for r, t, g in results if r["flagged"]]
    if flagged:
        masks = {}
        for r, _, _ in flagged:
            if r["dataset"] == "c16":
                masks[r["slide_id"]] = read_mask_and_thumbnail(paths.features / "c16" / f"{r['slide_id']}.h5")[1]
            else:
                masks[r["slide_id"]] = load_image(out17, r["slide_id"])[1]
        _sheet(flagged, masks, paths.qc / "glass_flagged.png")
    return rows
