"""Reproduce the variants table in docs/notes/tissue-mask.md.

Each tissue-mask variant is computed from the thumbnails stored in the CAMELYON16 feature files (the mask level,
~16 µm/px; the same image whatever mask a file was made with), then compared with the official tissue masks
(Dice, precision, recall), turned into the 112 µm tile grid (tiles relative to the Otsu mask), and checked against
the annotated tumour of the train tumour slides (lesions no kept tile touches; % of the tumour area in tiles).

Needs data/features/c16/*.h5, data/qc/official_masks/<id>_tissue.tif (`cm qc-tissue` downloads them) and
data/qc/annotations/tumor_NNN.xml (`cm qc-tumour` downloads them; only train tumour annotations are ever read).
Run: uv run python docs/notes/mask_variants.py
"""

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu

from camelyon_mil import config, grid, qc, store, tissue

ROOT = config.find_root()
FEATURES = ROOT / "data" / "features" / "c16"
OFFICIAL = ROOT / "data" / "qc" / "official_masks"
ANNOTATIONS = ROOT / "data" / "qc" / "annotations"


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
    res: dict[str, list] = {name: [] for name in VARIANTS}
    otsu_matches_stored = []
    for h5 in sorted(FEATURES.glob("*.h5")):
        sid = h5.stem
        thumb, stored = store.read_mask_and_thumbnail(h5)
        attrs = store.read_attrs(h5)
        mpp0, mask_mpp = attrs["mpp0"], attrs["mask_mpp"]
        dims0 = (int(round(thumb.shape[1] * mask_mpp / mpp0)), int(round(thumb.shape[0] * mask_mpp / mpp0)))
        official = qc.load_official_mask(OFFICIAL / f"{sid}_tissue.tif", stored.shape)
        ann = qc.read_annotation(ANNOTATIONS / f"{sid}.xml") if qc.is_train_tumour(sid) else None
        for name, fn in VARIANTS.items():
            mask = fn(thumb)
            if name.startswith("current") and attrs.get("mask_method") is None:     # a pilot file: Otsu mask
                otsu_matches_stored.append(bool(np.array_equal(mask, stored)))
            g = grid.make_grid(dims0, mpp0, mask, mask_mpp)
            a = qc.agreement(mask, official)
            cov = qc.tumour_coverage(ann, mask, mask_mpp, g.coords0, g.tile_size0, mpp0) if ann else None
            res[name].append((sid, a, len(g), cov))
    base = {sid: n for sid, _, n, _ in res["current (Otsu, floor .05)"]}
    print("| Variant | Median Dice | Min Dice | Median precision | Median recall | Tiles × | Normal slides × "
          "| Tumour lesions missed (8 slides) | Min % tumour area in tiles |")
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
              f"| {tiles:.2f} | {normal:.2f} | {sum(c[4] for c in covs)} of {sum(c[0] for c in covs)} "
              f"({len(covs)} slides) | {min(c[3] for c in covs):.1f} |")
    print(f"\ntiles of the Otsu mask (grid recomputed on the thumbnails): {sum(base.values())}")
    if otsu_matches_stored:
        print(f"the Otsu variant equals the stored mask on {sum(otsu_matches_stored)} of "
              f"{len(otsu_matches_stored)} pilot files")
    print("\nCLAM, per train tumour slide: lesions, tumour mm², % in mask, % in tiles, lesions missed")
    for sid, _, _, c in res["CLAM (median 7, sat > 8/255)"]:
        if c is not None:
            print(f"  {sid}: {c[0]}, {c[1]:.3f}, {c[2]:.1f}, {c[3]:.1f}, {c[4]}")


if __name__ == "__main__":
    main()
