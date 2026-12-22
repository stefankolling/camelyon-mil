"""Near-duplicate slides across CAMELYON16 and CAMELYON17 (spec §4.5, check 4), by a registration score.

A CAMELYON17 patient with a slide that is a near duplicate of a CAMELYON16 slide moves from held-out to excluded (the
SAP's rule); split.py applies the owner's confirmed list, docs/data/c17_duplicates.csv.

The score. Each slide becomes a mask-free stain signal at a fixed physical scale (UM_PER_PX): the optical density of
green minus that of blue, against the slide's own glass, so that the tissue layout is compared and not the colour. The
score of two slides is the best normalised cross-correlation (cosine) over the 8 orientations of the second and all
translations. The same section scanned or converted twice scores near 1 (a slide against its own transformed copy:
rotation or flip, scale ±3 %, absorbance ±15 % per channel, tint ±8, JPEG quality 70: median 0.997, 5th percentile 0.80,
failing only on near-empty slides). Different sections score low (6,000 random pairs of different slides: median 0.42,
at most 0.84), so pairs from MIN_SCORE up are candidates, which the owner judges side by side on the sheet.

Why not a perceptual hash. A 64-bit pHash of the tissue crop was tried first. On the real slides it was dominated by the
slide's frame and background: 276 candidates at 10 bits or less, none of them real on inspection. Every input that
depended on a tissue mask was unstable too: re-masking after a mild colour change moved a slide's own hash by a median
of 18 of 64 bits.

Which pairs. Every pair of slides in the union of CAMELYON16 and CAMELYON17 is scored, except two CAMELYON17 slides of
the same patient: a duplicate across CAMELYON16 and CAMELYON17 is a held-out patient to exclude, a duplicate across two
CAMELYON17 patients would put one section in adaptation and held-out, and one inside CAMELYON16 is a leak among the
training slides. The score is symmetric (the 8 orientations form a group, so b against a's orientations equals a against
b's), and one direction is enough."""
from __future__ import annotations

import csv
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import irfft2, next_fast_len, rfft2

from .config import BLACK_RGB_MAX, Paths
from .features import feature_files
from .manifest import read_records
from .probe import is_probed, load_image, probe_dir
from .store import read_attrs, read_mask_and_thumbnail

UM_PER_PX = 256.0        # the signal's scale: tissue layout (lymph node sections are mm wide), not cells
GLASS_PERCENTILE = 95    # each channel's glass level, over the slide's non-black pixels
OD_MARGIN = 0.02         # optical density below this counts as glass
MIN_SCORE = 0.85         # candidates: random pairs of different slides reached 0.84 at most (6,000 pairs)
SHEET_MAX = 60           # the sheet shows the top pairs by score, candidates or not
Source = Callable[[], tuple[np.ndarray, float]]   # a slide's (thumbnail, µm per thumbnail pixel), read when called


def signal(thumb: np.ndarray, mpp: float) -> np.ndarray:
    """The stain signal of a slide thumbnail (RGB uint8, mpp µm per pixel) at UM_PER_PX: a float32 2-D array, cropped to
    the bounding box of its non-zero part (an all-zero signal is a 4 × 4 zero array).

    Why this signal: haematoxylin and eosin both absorb green more than blue, so the optical density of green minus that
    of blue is positive on stained tissue. Grey (the frame, shadows, black ink) absorbs evenly and gives 0. Dividing by
    the slide's own glass level removes the tint and the scanner's white balance. The absent-tile padding of CAMELYON17
    (black, all channels below BLACK_RGB_MAX) is not slide: it gives 0 and stays out of the glass level."""
    f = mpp / UM_PER_PX
    h, w = max(4, round(thumb.shape[0] * f)), max(4, round(thumb.shape[1] * f))
    img = np.asarray(Image.fromarray(np.ascontiguousarray(thumb)).resize((w, h), Image.BOX), np.float32)
    slide = img.max(axis=2) >= BLACK_RGB_MAX
    pix = img[slide] if slide.any() else img.reshape(-1, 3)
    glass = np.percentile(pix, GLASS_PERCENTILE, axis=0)
    od = -np.log((img + 1) / (glass + 1))
    sig = np.clip(od[..., 1] - od[..., 2] - OD_MARGIN, 0, None)
    sig[~slide] = 0
    ys, xs = np.nonzero(sig)
    if not len(ys):
        return np.zeros((4, 4), np.float32)
    return np.ascontiguousarray(sig[ys.min():ys.max() + 1, xs.min():xs.max() + 1], np.float32)


def orientations(a: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(a, k) for k in range(4)] + [np.rot90(np.fliplr(a), k) for k in range(4)]


def score(a: np.ndarray, b: np.ndarray) -> float:
    """The best cosine of a and b over the 8 orientations of b and all translations (zero-padded FFT correlation); 0.0
    if either is all zero. Symmetric (b's orientations against a are a's against b's, inverted): no second direction."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    cache: dict[tuple[int, int], np.ndarray] = {}
    best = 0.0
    for o in orientations(b):
        shape = (next_fast_len(a.shape[0] + o.shape[0], real=True), next_fast_len(a.shape[1] + o.shape[1], real=True))
        if shape not in cache:
            cache[shape] = rfft2(a, shape)
        corr = irfft2(cache[shape] * np.conj(rfft2(o, shape)), shape)
        best = max(best, float(corr.max()))
    return min(1.0, best / (na * nb))


def _c16_source(path: Path) -> tuple[np.ndarray, float]:
    return read_mask_and_thumbnail(path)[0], float(read_attrs(path)["mask_mpp"])


def _c17_source(out_dir: Path, slide_id: str) -> tuple[np.ndarray, float]:
    mpp = float(json.loads((out_dir / f"{slide_id}.json").read_text())["mask_mpp"])
    return load_image(out_dir, slide_id)[0], mpp


def _pairs_sheet(pairs: list[tuple[str, str, str, float]], sources: dict[str, Source], out_png: Path,
                 cell: int = 300) -> Path:
    """One row per pair; each image is loaded when its row is drawn, so only the shown slides are read again."""
    rows = []
    for kind, a, b, sc in pairs:
        canvas = Image.new("RGB", (2 * cell, cell + 16), "white")
        for k, sid in enumerate((a, b)):
            im = Image.fromarray(sources[sid]()[0]).convert("RGB")
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"{kind}  ·  {a}  ·  {b}  ·  score {sc:.3f}", fill="black")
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


_SIGNALS: list[np.ndarray] = []      # the worker processes' copy of every slide's signal


def _init_worker(signals: list[np.ndarray]) -> None:
    _SIGNALS[:] = signals


def _score_row(i: int, js: list[int]) -> list[float]:
    return [score(_SIGNALS[i], _SIGNALS[j]) for j in js]


def _kind(a: str, b: str, c17: set[str]) -> str:
    return "-".join(sorted("c17" if x in c17 else "c16" for x in (a, b)))


def run(paths: Paths, min_score: float = MIN_SCORE, jobs: int = 4) -> dict:
    sources: dict[str, Source] = {}                       # slide_id → how to reload its thumbnail for the sheet
    sig: dict[str, np.ndarray] = {}
    for sid, p in feature_files(paths, "c16").items():
        src = partial(_c16_source, p)
        sources[sid], sig[sid] = src, signal(*src())      # only the signal is kept
    c16_ids = list(sig)
    out17 = probe_dir(paths, "c17")
    c17 = [r for r in read_records(paths.manifest) if r.dataset == "c17"]
    have = [r for r in c17 if is_probed(out17, r.slide_id, coarse=True) and (out17 / f"{r.slide_id}.npz").exists()]
    have_ids = {r.slide_id for r in have}
    missing = sorted(r.slide_id for r in c17 if r.slide_id not in have_ids)
    patient = {}
    for r in have:
        src = partial(_c17_source, out17, r.slide_id)
        sources[r.slide_id], sig[r.slide_id], patient[r.slide_id] = src, signal(*src()), r.patient_id
    c17_ids = [r.slide_id for r in have]
    ids = c16_ids + c17_ids
    c17_set = set(c17_ids)

    n = len(ids)
    mat = np.full((n, n), np.nan, np.float32)             # mat[i, j] for i < j; NaN: not compared
    todo = [(i, [j for j in range(i + 1, n)
                 if not (ids[i] in c17_set and ids[j] in c17_set and patient[ids[i]] == patient[ids[j]])])
            for i in range(n)]
    todo = [t for t in todo if t[1]]
    signals = [sig[s] for s in ids]
    if jobs <= 1 or not todo:
        _init_worker(signals)
        results = [_score_row(i, js) for i, js in todo]
    else:
        with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(signals,)) as pool:
            results = list(pool.map(_score_row, [i for i, _ in todo], [js for _, js in todo], chunksize=1))
    for (i, js), scores in zip(todo, results, strict=True):
        mat[i, js] = scores
    del sig, signals

    ii, jj = np.nonzero(~np.isnan(mat))
    pairs = sorted(((float(mat[i, j]), ids[i], ids[j]) for i, j in zip(ii, jj, strict=True)),
                   key=lambda t: (-t[0], t[1], t[2]))
    candidates = [(_kind(a, b, c17_set), a, b, round(s, 3)) for s, a, b in pairs if s >= min_score]
    others = [s for s, _, _ in pairs if s < min_score]

    full = np.where(np.isnan(mat), mat.T, mat)            # symmetric: either triangle holds a pair's score
    n16 = len(c16_ids)
    nearest = []
    for k, a in enumerate(c17_ids):
        row = n16 + k
        b16 = max(range(n16), key=lambda j: full[row, j], default=None)
        own = [j for j in range(n16, n) if j != row and not np.isnan(full[row, j])]
        b17 = max(own, key=lambda j: full[row, j], default=None)
        nearest.append((a, patient[a], ids[b16] if b16 is not None else "",
                        f"{full[row, b16]:.3f}" if b16 is not None else "",
                        ids[b17] if b17 is not None else "", f"{full[row, b17]:.3f}" if b17 is not None else ""))
    _write(paths.qc / "overlap_candidates.csv", ["kind", "a", "b", "score"], candidates)
    _write(paths.qc / "overlap_nearest.csv",
           ["c17_slide", "patient_id", "nearest_c16", "score_c16", "nearest_c17", "score_c17"],
           sorted(nearest, key=lambda r: (-float(r[3] or -1), r[0])))
    if pairs:
        _pairs_sheet([(_kind(a, b, c17_set), a, b, s) for s, a, b in pairs[:SHEET_MAX]], sources,
                     paths.qc / "overlap_pairs.png")
    return {"c16": n16, "c17": len(c17_ids), "c17_missing": missing, "candidates": len(candidates),
            "top_score_other": max(others) if others else None}
