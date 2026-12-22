"""Near-duplicate slides across CAMELYON16 and CAMELYON17 (spec §4.5, check 4), by perceptual hashes of the
tissue-mask-level images.

A CAMELYON17 patient with a slide that is a near duplicate of a CAMELYON16 slide moves from held-out to excluded (the
SAP's rule); split.py applies the owner's confirmed list, docs/data/c17_duplicates.csv. The hash (pHash, Zauner 2010,
as the imagehash package computes it, without the dependency): the tissue's bounding box (from the tissue mask),
glass set to white, greyscale, resized to 32 × 32, its 2-D DCT, the 8 × 8 lowest frequencies, each bit = above their
median. The same section scanned or converted twice differs in colour, compression and the glass around it, but hardly
in this. A slide may also lie rotated or mirrored, so each image is hashed in its 8 orientations, and the distance
between slides a and b is the smaller of the two directions: a's upright hash against any of b's 8 orientations, and b's
upright hash against any of a's (bits that differ, of 64). Pairs at most MAX_DISTANCE apart are candidates, which the
owner judges side by side. Also compared: CAMELYON17 slides of different patients (a duplicate there would put one
section in adaptation and held-out), and CAMELYON16 slides among themselves."""
from __future__ import annotations

import csv
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

from .config import Paths
from .features import feature_files
from .manifest import read_records
from .probe import is_probed, load_image, probe_dir
from .store import read_mask_and_thumbnail

HASH = 8                  # bits per side: 64-bit hashes
HIGHFREQ = 4              # the image is resized to HASH * HIGHFREQ = 32 px a side before the DCT
MAX_DISTANCE = 10         # candidates: at most 10 of 64 bits differ
SHEET_PAIRS = 12          # pairs shown when there is no candidate: the nearest CAMELYON16–17 pairs
SHEET_MAX = 60            # at most this many pairs on the sheet (the CSV has them all)
_LUMA = np.array([0.299, 0.587, 0.114])


def prepared(thumb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The greyscale tissue: cropped to the mask's bounding box, everything outside the mask white (255). A slide
    without tissue in its mask keeps the whole image."""
    grey = thumb.astype(np.float32) @ _LUMA.astype(np.float32)
    if not mask.any():
        return grey
    ys, xs = np.nonzero(mask)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    out = grey[sl].copy()
    out[~mask[sl]] = 255.0
    return out


def phash(grey: np.ndarray) -> np.ndarray:
    side = HASH * HIGHFREQ
    small = Image.fromarray(np.clip(grey, 0, 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
    d = dctn(np.asarray(small, np.float64), norm="ortho")[:HASH, :HASH]
    return (d > np.median(d)).ravel()


def orientations(a: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(a, k) for k in range(4)] + [np.rot90(np.fliplr(a), k) for k in range(4)]


def slide_hashes(thumb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.stack([phash(o) for o in orientations(prepared(thumb, mask))])


def distances(a: np.ndarray, b: np.ndarray, chunk: int = 64) -> np.ndarray:
    """a: (n, 8, 64), b: (m, 8, 64) → (n, m): per pair, min over b's orientations of the Hamming distance to a's
    upright hash (orientation 0)."""
    up = a[:, 0, :]
    out = np.empty((len(a), len(b)), np.int16)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = (up[i:i + chunk, None, None, :] != b[None, :, :, :]).sum(-1).min(-1)
    return out


def _c16_thumb(path: Path) -> np.ndarray:
    return read_mask_and_thumbnail(path)[0]


def _c17_thumb(out_dir: Path, slide_id: str) -> np.ndarray:
    return load_image(out_dir, slide_id)[0]


def _pairs_sheet(pairs: list[tuple[str, str, int]], sources: dict[str, Callable[[], np.ndarray]], out_png: Path,
                 cell: int = 300) -> Path:
    """One row per pair; each image is loaded when its row is drawn, so only the shown slides are read again."""
    rows = []
    for a, b, d in pairs:
        canvas = Image.new("RGB", (2 * cell, cell + 16), "white")
        for k, sid in enumerate((a, b)):
            im = Image.fromarray(sources[sid]()).convert("RGB")
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"{a}  ·  {b}  ·  distance {d}", fill="black")
        rows.append(canvas)
    sheet = Image.new("RGB", (2 * cell, max(1, len(rows)) * (cell + 16)), "white")
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * (cell + 16)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def _write(path: Path, header: list[str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(paths: Paths, max_distance: int = MAX_DISTANCE) -> dict:
    sources: dict[str, Callable[[], np.ndarray]] = {}     # slide_id → how to reload its thumbnail for the sheet
    c16_ids, c16_h = [], []
    for sid, p in feature_files(paths, "c16").items():
        thumb, mask = read_mask_and_thumbnail(p)
        c16_ids.append(sid)
        c16_h.append(slide_hashes(thumb, mask))
        sources[sid] = partial(_c16_thumb, p)
        del thumb, mask                                   # only the hash is kept
    out17 = probe_dir(paths, "c17")
    c17 = [r for r in read_records(paths.manifest) if r.dataset == "c17"]
    have = [r for r in c17 if is_probed(out17, r.slide_id, coarse=True) and (out17 / f"{r.slide_id}.npz").exists()]
    have_ids = {r.slide_id for r in have}
    missing = sorted(r.slide_id for r in c17 if r.slide_id not in have_ids)
    c17_ids, c17_h, patient = [], [], {}
    for r in have:
        thumb, mask = load_image(out17, r.slide_id)
        c17_ids.append(r.slide_id)
        c17_h.append(slide_hashes(thumb, mask))
        sources[r.slide_id], patient[r.slide_id] = partial(_c17_thumb, out17, r.slide_id), r.patient_id
        del thumb, mask
    h16 = np.stack(c16_h) if c16_h else np.zeros((0, 8, 64), bool)
    h17 = np.stack(c17_h) if c17_h else np.zeros((0, 8, 64), bool)

    candidates, nearest = [], []
    d1617 = np.minimum(distances(h17, h16), distances(h16, h17).T)   # rows: c17, columns: c16; both directions
    for i, a in enumerate(c17_ids):
        if len(c16_ids):
            j = int(d1617[i].argmin())
            nearest.append((a, patient[a], c16_ids[j], int(d1617[i, j])))
        candidates += [("c16-c17", c16_ids[j], a, int(d1617[i, j])) for j in np.flatnonzero(d1617[i] <= max_distance)]
    d1717 = distances(h17, h17)
    for i in range(len(c17_ids)):
        for j in range(i + 1, len(c17_ids)):
            if patient[c17_ids[i]] != patient[c17_ids[j]] and min(d1717[i, j], d1717[j, i]) <= max_distance:
                candidates.append(("c17-c17", c17_ids[i], c17_ids[j], int(min(d1717[i, j], d1717[j, i]))))
    d1616 = distances(h16, h16)
    for i in range(len(c16_ids)):
        for j in range(i + 1, len(c16_ids)):
            if min(d1616[i, j], d1616[j, i]) <= max_distance:
                candidates.append(("c16-c16", c16_ids[i], c16_ids[j], int(min(d1616[i, j], d1616[j, i]))))

    candidates.sort(key=lambda c: (c[3], c[0], c[1], c[2]))
    _write(paths.qc / "overlap_candidates.csv", ["kind", "a", "b", "distance"], candidates)
    _write(paths.qc / "overlap_nearest.csv", ["c17_slide", "patient_id", "nearest_c16", "distance"],
           sorted(nearest, key=lambda n: (n[3], n[0])))
    shown = ([(a, b, d) for _, a, b, d in candidates] if candidates
             else [(c, a, d) for a, _, c, d in sorted(nearest, key=lambda n: n[3])[:SHEET_PAIRS]])
    if shown:
        _pairs_sheet(shown[:SHEET_MAX], sources, paths.qc / "overlap_pairs.png")
    return {"c16": len(c16_ids), "c17": len(c17_ids), "c17_missing": missing, "candidates": len(candidates)}
