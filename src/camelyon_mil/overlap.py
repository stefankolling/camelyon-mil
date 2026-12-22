"""Near-duplicate slides across CAMELYON16 and CAMELYON17 (spec §4.5, check 4), by a two-stage registration score.

A CAMELYON17 patient with a slide that is a near duplicate of a CAMELYON16 slide moves from held-out to excluded (the
SAP's rule); split.py applies the owner's confirmed list, docs/data/c17_duplicates.csv.

The signal. Each slide becomes a mask-free stain signal (`signal`): the optical density of green minus that of blue,
against the slide's own glass, at a physical scale. The score of two signals (`score`) is the best normalised
cross-correlation (cosine) over the 8 orientations of the second and all translations.

Stage 1, coarse, every pair, at UM_PER_PX = 256: a slide against its own altered copy (rotation or flip, scale ±3 %,
absorbance ±15 % per channel, tint ±8, JPEG quality 70) scores a median of 0.997 (5th percentile 0.80, failing only on
near-empty slides); 6,000 random pairs of different slides: median 0.42, at most 0.84. That alone is not a decision:
the cosine of two non-negative densities rewards any two blobs of similar size. On the real slides 18 pairs scored
0.85–0.89, all different slides that each hold one small round lymph node. So the coarse score only selects pairs.
The gate is REFINE_MIN = 0.70, safely under the altered copies' 5th percentile. In addition, whatever their score, the
REFINE_TOP best pairs of three kinds are refined: each CAMELYON17 slide's best CAMELYON16 pairs, each CAMELYON17 slide's
best other-patient CAMELYON17 pairs, and each CAMELYON16 test slide's best CAMELYON16 training pairs (a test slide
against a training slide bears on H1). That catches the altered copies the gate misses, but only among those pairs: two
CAMELYON16 training slides, or two test slides, that score below the gate are never refined, nor is any pair beyond a
slide's REFINE_TOP best. Near-empty slides (little stain at 256 µm/px) are a stated blind
spot of the coarse stage.

Stage 2, fine, the refined pairs only, at FINE_UM_PER_PX = 64 (`fine_signal`): the signal minus its Gaussian blur at
BANDPASS_SIGMA_PX = 4 px (about 256 µm), zero-padded first, so that what remains is the structure inside a node
(follicles, sinuses, fat) and not the blob. The signal is signed there. The 18 coarse top pairs score 0.04–0.24; 40
slides against their own altered copies (rotated or flipped, scale ±1 %, absorbance ±15 % per channel, JPEG quality
70) score a median of 0.916, 10th percentile 0.788, minimum 0.435. Pairs from MIN_SCORE = 0.35 up are candidates, which
the owner judges side by side on the sheet.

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
from scipy.ndimage import gaussian_filter

from .config import BLACK_RGB_MAX, Paths
from .features import feature_files
from .manifest import read_records
from .probe import check_mask_method, is_probed, load_image, probe_dir
from .store import read_attrs, read_mask_and_thumbnail

UM_PER_PX = 256.0        # the coarse signal's scale: tissue layout (lymph node sections are mm wide), not cells
GLASS_PERCENTILE = 95    # each channel's glass level, over the slide's non-black pixels
OD_MARGIN = 0.02         # optical density below this counts as glass
FINE_UM_PER_PX = 64.0    # the decision's scale: follicles, sinuses, fat — the structure inside a node
BANDPASS_SIGMA_PX = 4.0  # at FINE_UM_PER_PX, about 256 µm: what is left is structure, not the blob
REFINE_MIN = 0.70        # coarse score from which a pair is re-scored at the fine scale
REFINE_TOP = 3           # and the 3 best pairs per CAMELYON17 slide (to CAMELYON16, to other patients' CAMELYON17) and
#                          per CAMELYON16 test slide (to CAMELYON16 training slides), whatever their score
MIN_SCORE = 0.35         # candidates, on the fine score: different slides 0.04–0.24 (the 18 coarse top pairs); a slide
#                          against its altered copy 0.44–0.99, median 0.92
SHEET_MAX = 60           # the sheet shows the top refined pairs by fine score, candidates or not
Source = Callable[[], tuple[np.ndarray, float]]   # a slide's (thumbnail, µm per thumbnail pixel), read when called


def signal(thumb: np.ndarray, mpp: float, um_per_px: float = UM_PER_PX) -> np.ndarray:
    """The stain signal of a slide thumbnail (RGB uint8, mpp µm per pixel) at um_per_px: a float32 2-D array, cropped to
    the bounding box of its non-zero part (an all-zero signal is a 4 × 4 zero array).

    Why this signal: haematoxylin and eosin both absorb green more than blue, so the optical density of green minus that
    of blue is positive on stained tissue. Grey (the frame, shadows, black ink) absorbs evenly and gives 0. Dividing by
    the slide's own glass level removes the tint and the scanner's white balance. The absent-tile padding of CAMELYON17
    (black, all channels below BLACK_RGB_MAX) is not slide: it gives 0 and stays out of the glass level."""
    f = mpp / um_per_px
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


def fine_signal(thumb: np.ndarray, mpp: float) -> np.ndarray:
    """The band-passed signal at FINE_UM_PER_PX: the signal minus its Gaussian blur (BANDPASS_SIGMA_PX), padded first
    with 3 sigma + 2 px of zeros so that the blur does not clip at the crop. Float32 and signed."""
    sig = signal(thumb, mpp, FINE_UM_PER_PX)
    sig = np.pad(sig, 3 * int(BANDPASS_SIGMA_PX) + 2)
    return (sig - gaussian_filter(sig, BANDPASS_SIGMA_PX)).astype(np.float32)


def orientations(a: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(a, k) for k in range(4)] + [np.rot90(np.fliplr(a), k) for k in range(4)]


def score(a: np.ndarray, b: np.ndarray) -> float:
    """The best cosine of a and b over the 8 orientations of b and all translations (zero-padded FFT correlation); 0.0
    if either is all zero. a and b may be signed. The padding includes shifts with no overlap, whose correlation is 0,
    so the maximum is never below 0: a pair that anti-correlates everywhere scores 0.0, never negative. Symmetric (b's
    orientations against a are a's against b's, inverted): no second direction."""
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


TRAIN_LABEL = "c16-train"       # what a CAMELYON16 training slide is called wherever it is shown beside a test slide


def display_pair(kind: str, a: str, b: str) -> tuple[str, str]:
    """The ids of a pair as written to any output. A pair of a CAMELYON16 test slide and a training slide shows the
    training side as TRAIN_LABEL, never its id, so no output ties a test slide to a named training slide. Train-train,
    test-test and every pair with a CAMELYON17 slide keep their ids. This is the one place every writer goes through."""
    if kind == "c16-c16" and a.startswith("test_") != b.startswith("test_"):
        return (a, TRAIN_LABEL) if a.startswith("test_") else (TRAIN_LABEL, b)
    return a, b


def _pair_label(kind: str, a: str, b: str, sc: float, coarse: float) -> str:
    a, b = display_pair(kind, a, b)
    return f"{kind}  ·  {a}  ·  {b}  ·  score {sc:.3f}  ·  coarse {coarse:.3f}"


def _pairs_sheet(pairs: list[tuple[str, str, str, float, float]], sources: dict[str, Source], out_png: Path,
                 cell: int = 300) -> Path:
    """One row per pair; each image is loaded when its row is drawn, so only the shown slides are read again."""
    rows = []
    for kind, a, b, sc, coarse in pairs:
        canvas = Image.new("RGB", (2 * cell, cell + 16), "white")
        for k, sid in enumerate((a, b)):
            im = Image.fromarray(sources[sid]()[0]).convert("RGB")
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), _pair_label(kind, a, b, sc, coarse), fill="black")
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


_SIGNALS: list[np.ndarray | None] = []      # the worker processes' copy of every slide's signal (None: not needed)


def _init_worker(signals: list[np.ndarray | None]) -> None:
    _SIGNALS[:] = signals


def _score_row(i: int, js: list[int]) -> list[float]:
    return [score(_SIGNALS[i], _SIGNALS[j]) for j in js]


def _score_pairs(signals: list[np.ndarray | None], rows: list[tuple[int, list[int]]], jobs: int) -> list[list[float]]:
    """Per (i, js) row, the scores of signal i against each j, over a process pool (jobs > 1) or in this process."""
    if jobs <= 1 or not rows:
        _init_worker(signals)
        try:
            return [_score_row(i, js) for i, js in rows]
        finally:
            _SIGNALS.clear()
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(signals,)) as pool:
        return list(pool.map(_score_row, [i for i, _ in rows], [js for _, js in rows], chunksize=1))


def _kind(a: str, b: str, c17: set[str]) -> str:
    return "-".join(sorted("c17" if x in c17 else "c16" for x in (a, b)))


def _rows_of(pairs: list[tuple[int, int]]) -> list[tuple[int, list[int]]]:
    by: dict[int, list[int]] = {}
    for i, j in sorted(pairs):
        by.setdefault(i, []).append(j)
    return list(by.items())


def _fmt(x: float | None) -> str:
    return "" if x is None else f"{x:.3f}"


def run(paths: Paths, min_score: float = MIN_SCORE, jobs: int = 4) -> dict:
    sources: dict[str, Source] = {}                       # slide_id → how to reload its thumbnail
    sig: dict[str, np.ndarray] = {}
    for sid, p in feature_files(paths, "c16").items():
        src = partial(_c16_source, p)
        sources[sid], sig[sid] = src, signal(*src())      # only the signal is kept
    c16_ids = list(sig)
    out17 = probe_dir(paths, "c17")
    c17 = [r for r in read_records(paths.manifest) if r.dataset == "c17"]
    have = [r for r in c17 if is_probed(out17, r.slide_id, coarse=True) and (out17 / f"{r.slide_id}.npz").exists()]
    for r in have:
        check_mask_method(out17, r.slide_id)              # the reader rule for probe images, before any scoring
    have_ids = {r.slide_id for r in have}
    missing = sorted(r.slide_id for r in c17 if r.slide_id not in have_ids)
    patient = {}
    for r in have:
        src = partial(_c17_source, out17, r.slide_id)
        sources[r.slide_id], sig[r.slide_id], patient[r.slide_id] = src, signal(*src()), r.patient_id
    c17_ids = [r.slide_id for r in have]
    ids = c16_ids + c17_ids
    n, n16 = len(ids), len(c16_ids)
    c17_set = set(c17_ids)

    # stage 1: every pair at the coarse scale
    coarse = np.full((n, n), np.nan, np.float32)          # coarse[i, j] for i < j; NaN: not compared
    todo = [(i, [j for j in range(i + 1, n)
                 if not (ids[i] in c17_set and ids[j] in c17_set and patient[ids[i]] == patient[ids[j]])])
            for i in range(n)]
    todo = [t for t in todo if t[1]]
    for (i, js), scores in zip(todo, _score_pairs([sig[s] for s in ids], todo, jobs), strict=True):
        coarse[i, js] = scores
    del sig
    full = np.where(np.isnan(coarse), coarse.T, coarse)   # symmetric: either triangle holds a pair's score

    # the pairs to refine: the coarse gate; each CAMELYON17 slide's best CAMELYON16 and other-patient CAMELYON17 pairs;
    # each CAMELYON16 test slide's best CAMELYON16 training pairs
    refine: set[tuple[int, int]] = {(int(i), int(j)) for i, j in zip(*np.nonzero(coarse >= REFINE_MIN), strict=True)}
    train = [k for k in range(n16) if not ids[k].startswith("test_")]
    best_of = [(row, group) for row in range(n16, n) for group in (range(n16), [j for j in range(n16, n) if j != row])]
    best_of += [(row, [j for j in train if j != row]) for row in range(n16) if ids[row].startswith("test_")]
    for row, group in best_of:
        cand = [j for j in group if not np.isnan(full[row, j])]
        for j in sorted(cand, key=lambda j: -full[row, j])[:REFINE_TOP]:
            refine.add((min(row, j), max(row, j)))
    fine: dict[tuple[int, int], float] = {}
    if refine:
        fsig: list[np.ndarray | None] = [None] * n
        for k in sorted({k for pair in refine for k in pair}):
            fsig[k] = fine_signal(*sources[ids[k]]())
        rows = _rows_of(list(refine))
        for (i, js), scores in zip(rows, _score_pairs(fsig, rows, jobs), strict=True):
            fine.update({(i, j): sc for j, sc in zip(js, scores, strict=True)})
        del fsig

    ranked = sorted(fine.items(), key=lambda kv: (-kv[1], ids[kv[0][0]], ids[kv[0][1]]))
    candidates = [(kind, *display_pair(kind, ids[i], ids[j]), _fmt(float(full[i, j])), _fmt(sc))
                  for (i, j), sc in ranked if sc >= min_score for kind in (_kind(ids[i], ids[j], c17_set),)]
    others = [sc for _, sc in ranked if sc < min_score]

    nearest: list[tuple[float, tuple]] = []         # (sort key: the CAMELYON16 fine score, -1 if none; the row)
    for k, a in enumerate(c17_ids):
        row = n16 + k
        cells: list[str] = []
        best16 = -1.0
        for is_c16, in_group in ((True, lambda j: j < n16), (False, lambda j: j >= n16)):
            mine = [(j, fine[min(row, j), max(row, j)]) for j in range(n)
                    if j != row and in_group(j) and (min(row, j), max(row, j)) in fine]
            b = max(mine, key=lambda t: t[1]) if mine else None
            if b and is_c16:
                best16 = b[1]
            cells += [ids[b[0]], _fmt(float(full[row, b[0]])), _fmt(b[1])] if b else ["", "", ""]
        nearest.append((best16, (a, patient[a], *cells)))
    _write(paths.qc / "overlap_candidates.csv", ["kind", "a", "b", "coarse", "score"], candidates)
    _write(paths.qc / "overlap_nearest.csv",
           ["c17_slide", "patient_id", "nearest_c16", "coarse_c16", "score_c16", "nearest_c17", "coarse_c17",
            "score_c17"],
           [row for _, row in sorted(nearest, key=lambda kr: (-kr[0], kr[1][0]))])
    sheet = paths.qc / "overlap_pairs.png"
    if not ranked:
        sheet.unlink(missing_ok=True)               # a sheet of an earlier run would show pairs this run did not score
    else:
        _pairs_sheet([(_kind(ids[i], ids[j], c17_set), ids[i], ids[j], sc, float(full[i, j]))
                      for (i, j), sc in ranked[:SHEET_MAX]], sources, sheet)
    return {"c16": n16, "c17": len(c17_ids), "c17_missing": missing, "candidates": len(candidates),
            "refined": len(fine), "top_score_other": max(others) if others else None}
