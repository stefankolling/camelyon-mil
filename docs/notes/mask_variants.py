"""Reproduce the variants table in docs/notes/tissue-mask.md.

Each tissue-mask variant is computed from the thumbnails stored in the pilot's Otsu-era feature files (the mask
level, ~16 µm/px; the same image whatever mask a file was made with), then compared with the official tissue masks
(Dice, precision, recall), turned into the 112 µm tile grid (tiles relative to the Otsu mask), and checked against
the annotated tumour of the train tumour slides (lesions no kept tile touches; % of the tumour area in tiles).

The table was measured on 2026-12-20 on the 20 pilot slides, from the files the Otsu run wrote. Those files now lie
in data/features/superseded/c16/<id>.unknown.h5 (they record no mask method); data/features/c16/ holds the CLAM
files of all 399 slides. So the script reads the pilot slides (runner.pilot_ids) from there, and checks that its
Otsu variant equals each file's stored mask.

Needs those 20 files, data/meta/manifest.csv, data/qc/official_masks/<id>_tissue.tif (`cm qc-tissue` downloads
them) and data/qc/annotations/tumor_NNN.xml (`cm qc-tumour` downloads them; only train tumour annotations are ever
read). Run: uv run python docs/notes/mask_variants.py [--superseded DIR]
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu

from camelyon_mil import config, grid, manifest, qc, runner, store, tissue

PATHS = config.project_paths()
SUPERSEDED = PATHS.features / runner.SUPERSEDED / "c16"     # where the runner moved the pilot's Otsu files
OFFICIAL = PATHS.qc / "official_masks"
ANNOTATIONS = PATHS.qc / "annotations"


def clean(mask: np.ndarray, min_px: int = 64) -> np.ndarray:
    """Holes filled, specks under min_px removed: the post-processing every variant shares."""
    mask = ndimage.binary_fill_holes(mask)
    labels, n = ndimage.label(mask)
    if not n:
        return mask
    keep = np.bincount(labels.ravel()) >= min_px
    keep[0] = False
    return keep[labels]


def otsu(rgb: np.ndarray) -> np.ndarray:
    """The mask before Task 16: saturation above max(Otsu, 0.05)."""
    sat = rgb2hsv(rgb)[..., 1]
    thr = max(float(threshold_otsu(sat)), 0.05) if sat.max() > sat.min() else 0.05
    return clean(sat > thr)


def fixed(threshold: float):
    return lambda rgb: clean(rgb2hsv(rgb)[..., 1] > threshold)


VARIANTS = {
    "current (Otsu, floor .05)": otsu,
    "fixed sat > .05": fixed(0.05),
    "fixed sat > .03": fixed(0.03),
    "CLAM (median 7, sat > 8/255)": lambda rgb: tissue.tissue_mask(rgb, sat_threshold=8 / 255, median_px=7,
                                                                   min_object_px=64),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--superseded", type=Path, default=SUPERSEDED,
                    help=f"the directory of the pilot's Otsu-era files <id>.unknown.h5 (default {SUPERSEDED})")
    args = ap.parse_args()
    pilot = sorted(runner.pilot_ids(manifest.read_records(PATHS.manifest)))
    res: dict[str, list] = {name: [] for name in VARIANTS}
    otsu_matches_stored = []
    for sid in pilot:
        h5 = args.superseded / f"{sid}.unknown.h5"
        thumb, stored = store.read_mask_and_thumbnail(h5)
        attrs = store.read_attrs(h5)
        if attrs.get("mask_method") is not None:
            raise SystemExit(f"{h5} records the mask method {attrs['mask_method']}: not an Otsu-era pilot file")
        mpp0, mask_mpp = attrs["mpp0"], attrs["mask_mpp"]
        dims0 = (int(round(thumb.shape[1] * mask_mpp / mpp0)), int(round(thumb.shape[0] * mask_mpp / mpp0)))
        official = qc.load_official_mask(OFFICIAL / f"{sid}_tissue.tif", stored.shape)
        ann = qc.read_annotation(ANNOTATIONS / f"{sid}.xml") if qc.is_train_tumour(sid) else None
        for name, fn in VARIANTS.items():
            mask = fn(thumb)
            if name.startswith("current"):                                       # the Otsu mask, as stored
                otsu_matches_stored.append(bool(np.array_equal(mask, stored)))
            g = grid.make_grid(dims0, mpp0, mask, mask_mpp)
            a = qc.agreement(mask, official)
            cov = qc.tumour_coverage(ann, mask, mask_mpp, g.coords0, g.tile_size0, mpp0) if ann else None
            res[name].append((sid, a, len(g), cov))
    base = {sid: n for sid, _, n, _ in res["current (Otsu, floor .05)"]}
    n_tumour = sum(qc.is_train_tumour(sid) for sid in pilot)
    print(f"{len(pilot)} pilot slides from {args.superseded}\n")
    print("| Variant | Median Dice | Min Dice | Median precision | Median recall | Tiles × | Normal slides × "
          f"| Tumour lesions missed ({n_tumour} slides) | Min % tumour area in tiles |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, rows in res.items():
        dice = np.array([a.dice for _, a, _, _ in rows])
        prec = np.array([a.precision for _, a, _, _ in rows])
        rec = np.array([a.recall for _, a, _, _ in rows])
        tiles = sum(n for _, _, n, _ in rows) / sum(base.values())
        normal = (sum(n for sid, _, n, _ in rows if sid.startswith("normal_"))
                  / sum(n for sid, n in base.items() if sid.startswith("normal_")))
        covs = [c for _, _, _, c in rows if c is not None]
        print(f"| {name} | {np.median(dice):.3f} | {dice.min():.3f} | {np.median(prec):.3f} | {np.median(rec):.3f} "
              f"| {tiles:.2f} | {normal:.2f} | {sum(c.lesions_missed for c in covs)} of {sum(c.lesions for c in covs)} "
              f"({len(covs)} slides) | {min(c.pct_in_tiles for c in covs):.1f} |")
    print(f"\ntiles of the Otsu mask (grid recomputed on the thumbnails): {sum(base.values())}")
    print(f"the Otsu variant equals the stored mask on {sum(otsu_matches_stored)} of "
          f"{len(otsu_matches_stored)} pilot files")
    print("\nCLAM, per train tumour slide: lesions, tumour mm², % in mask, % in tiles, lesions missed, unmeasured, "
          "wholly inside exclusions (of them touched by no tile)")
    for sid, _, _, c in res["CLAM (median 7, sat > 8/255)"]:
        if c is not None:
            print(f"  {sid}: {c.lesions}, {c.tumour_mm2:.3f}, {c.pct_in_mask:.1f}, {c.pct_in_tiles:.1f}, "
                  f"{c.lesions_missed}, {c.lesions_unmeasured}, {c.lesions_excluded} ({c.lesions_excluded_missed})")


if __name__ == "__main__":
    main()
