# Tissue mask: CLAM's saturation threshold replaces Otsu

Task 16, 2026-12-20, after the 20-slide pilot. Status: adopted by the owner on 2026-12-20; the pilot was
re-extracted and confirmed (47 of 47 lesions touched by kept tiles); the full CAMELYON16 run found 2,171 lesions
and 0 missed, 3 of them wholly inside exclusions and touched by kept tiles (see *The QC criterion*;
`docs/pilot-report.md`). Code: `src/camelyon_mil/tissue.py` (the mask), `src/camelyon_mil/qc.py` and
`cm qc-tumour` / `cm qc-tissue` (the checks), `docs/notes/mask_variants.py` (the variants table). Tests:
`tests/test_tissue_grid.py`, `tests/test_qc.py`, `tests/test_cli.py`, `tests/test_runner.py`.

This change was made before any model was trained and before the SAP was written, on QC data only: the
official CAMELYON16 tissue masks (`background_tissue/`, which hold no labels) and the public annotations of the
CAMELYON16 train tumour slides. No test label and no test annotation was read.

## The pilot finding

The pilot ran end to end (20 done, 0 failed), but its tissue mask failed the QC. The mask was the HSV saturation
above max(Otsu, 0.05), holes filled, specks under 64 px removed. Against the official masks (`cm qc-tissue
--any-mask`: the pilot files record no mask method, and the QC commands refuse such files by default):

- Dice: median 0.576, min 0.153 (normal_008).
- Precision (our mask inside the official one): median 0.998, min 0.957. What we called tissue was tissue.
- Recall (the official tissue we found): median 0.405, min 0.083 (normal_008). We missed most of it.

The overlays show what was missed: mostly pale perinodal fat and loose connective tissue.

The check that matters is whether the kept tiles cover the annotated tumour. `cm qc-tumour --any-mask` on the 8
pilot tumour slides (train annotations; the pilot files, made with the old mask):

| Slide | Lesions | Tumour mm² | % in mask | % in tiles | Lesions missed |
|---|---|---|---|---|---|
| tumor_001 | 2 | 0.684 | 100.0 | 100.0 | 0 |
| tumor_002 | 1 | 0.060 | 90.0 | 97.3 | 0 |
| tumor_003 | 13 | 0.435 | 99.1 | 99.9 | 0 |
| **tumor_004** | 7 | 1.977 | 40.7 | **51.3** | **6** |
| tumor_005 | 4 | 0.147 | 99.7 | 99.8 | 0 |
| tumor_006 | 5 | 0.147 | 98.2 | 98.6 | 0 |
| tumor_007 | 8 | 0.153 | 98.8 | 98.4 | 0 |
| tumor_008 | 7 | 0.041 | 100.0 | 100.0 | 0 |

On **tumor_004, 6 of its 7 lesions lay entirely outside the kept tiles**, and only 51 % of its tumour area was in
tiles. The tumour infiltrates a pale, loosely cellular area. Its saturation is below Otsu's threshold on that
slide (0.139), and the threshold is set by the dark, saturated lymph node. A metastasis the tiles do not cover
cannot be detected, whatever the model. The other 7 slides were at 97–100 %.

## Variants measured

On the 20 stored thumbnails (the mask level, ~16 µm/px), against the official masks; tiles from the 112 µm grid
with the 25 % tissue rule, relative to the Otsu mask; lesions from the 8 tumour slides' train annotations (47
lesions). `uv run python docs/notes/mask_variants.py` reproduces the table from the pilot's Otsu-era files, now in
`features/superseded/c16/` (on 2026-12-20, and again on 2026-12-22: every number below; its Otsu variant equals
the stored mask on all 20 pilot files):

| Variant | Median Dice | Min Dice | Median precision | Median recall | Tiles × | Normal slides × | Tumour lesions missed (8 slides) | Min % tumour area in tiles |
|---|---|---|---|---|---|---|---|---|
| current (Otsu, floor .05) | 0.576 | 0.153 | 0.998 | 0.405 | 1.00 | 1.00 | 6 | 51.3 |
| fixed sat > .05 | 0.730 | 0.232 | 0.974 | 0.579 | 1.42 | 1.52 | 1 | 99.7 |
| fixed sat > .03 | 0.800 | 0.320 | 0.941 | 0.685 | 1.74 | 1.99 | 0 | 100.0 |
| **CLAM (median 7, sat > 8/255)** | 0.790 | 0.305 | 0.958 | 0.664 | 1.63 | 1.84 | **0** | **100.0** |

## The decision

The mask now uses CLAM's saturation threshold with its default parameters (Lu et al., "Data-efficient and weakly
supervised computational pathology on whole-slide images", Nat Biomed Eng 2021; `sthresh=8`, `mthresh=7`, no
Otsu):

1. the HSV saturation, on the 0–1 scale;
2. a median filter over 7 × 7 mask pixels (~112 µm), which removes isolated saturated pixels (dust, noise);
3. tissue where the filtered saturation is above 8/255 (0.031);
4. holes filled: unstained areas enclosed by tissue count as tissue (lumens, sinuses, enclosed fat);
5. specks under 64 px removed.

Steps 4 and 5 are the post-processing the Otsu mask had. The parameters are `config.SAT_THRESHOLD`,
`config.MEDIAN_PX`, `config.MIN_OBJECT_PX` and `config.MASK_UM_PER_PX`. The method's name is built from all of
them: `config.MASK_METHOD = "clam_sat8_med7_min64_fill_16um"`, so changing any of them renames it (a test checks
each one).

What is taken from CLAM is the threshold step only. CLAM's patching script (`create_patches_fp.py`, defaults
`sthresh=8, mthresh=7, close=4, use_otsu=False` and `a_t=100, a_h=16, max_n_holes=8`) then closes the mask and
filters its contours and holes by area; those steps are not used here. CLAM thresholds OpenCV's 8-bit saturation
(`> 8`, so ≥ 9/255 after rounding); this mask thresholds the 0–1 saturation at 8/255, which is about 0.002 more
inclusive. The coverage numbers below were measured with exactly this mask.

Why CLAM rather than a fixed threshold: it covers all annotated tumour, as sat > .03 does, with fewer tiles
(1.63× rather than 1.74×) and a higher precision, and it is a published default used widely, not a threshold
tuned on this pilot. Sat > .05 still misses a lesion.

With the CLAM mask recomputed from the pilot thumbnails (`docs/notes/mask_variants.py`, which measures through
`qc.tumour_coverage`, the code of `cm qc-tumour`), all 47 lesions are touched by a kept tile and 100.0 % of the
tumour area is in tiles on all 8 slides. Dice median 0.790 (min 0.305, normal_008), precision median 0.958 (min
0.871, test_001), recall median 0.664 (min 0.185, normal_008). This was a recomputation on the stored thumbnails,
with the grid rebuilt from them. `cm qc-tumour` then confirmed it on the files extraction wrote: on the
re-extracted pilot, 47 of 47 lesions touched and 100 % of the tumour area in tiles on every slide; on all 111
train tumour slides of the full run, 2,171 lesions and 0 missed (`docs/pilot-report.md`).

The cost is tiles: 117,445 → 191,421 on the pilot (1.63×; normal slides 1.84×). tumor_108 goes from 10,557 to
27,839 tiles (2.6×): the new mask keeps the wide perinodal fat around its four nodes. Extraction time grows about
with the tiles, and the range fetch reads more: tumor_108's sparse copy is 19.1 % of the file, from 14.2 %.

## The QC criterion

The plan's criterion, a median Dice ≥ 0.85 against the official masks, was miscalibrated. No saturation
threshold reaches it, because the official masks also count very pale fat, which is close to the colour of
glass (normal_008 with the CLAM mask: what is still missed is that fat).

The criterion now is: **every annotated lesion of the CAMELYON16 train tumour slides is touched by a kept tile**
(`cm qc-tumour`: 0 lesions missed, 0 unmeasured, 0 wholly excluded ones that no tile touches, and every slide
measured; its last line states the verdict). The % of tumour area in the tiles is reported with it. Dice,
precision and recall (`cm qc-tissue`) are reported descriptively, not as a gate. Only train annotations are used:
`qc.annotation_key` and `qc.read_annotation` refuse any slide ID that is not `tumor_NNN`, so a `test_*`
annotation, which would reveal the test labels, is never requested, read or stored.

How `cm qc-tumour` measures, per slide: groups `Tumor`, `_0` and `_1` are tumour, `Exclusion` and `_2` are
subtracted; the tumour is rasterised at 4 × the mask resolution (~4 µm/px); a raster pixel is in the tiles when
it overlaps a kept tile. Each lesion then falls into one of three classes:
- **Measured:** some of its tumour pixels survive the exclusions. It is missed when none of them is in a tile.
- **Excluded:** its own outline has pixels in the raster, but none survive the exclusions. It adds no tumour
  area, but it counts as tumour for the criterion (see below): it fails if no tile touches its own outline,
  exclusions ignored.
- **Unmeasured:** its outline has no pixel in the raster at all (coordinates beyond the slide, e.g. after a scale
  error). It is neither missed nor covered, so a count of the missed alone would pass it unseen; the criterion
  fails on it, as on a slide with no tumour to measure or one skipped for its annotation.

The reference script of the pilot gave the same numbers, except tumor_002's tiles (98.0 % there, 97.3 % here: it
drew each tile one pixel larger).

**Tumour drawn wholly inside an exclusion counts as tumour, for coverage.** On the full run, 3 of the 2,171
lesions are excluded, none on the pilot: small tumour annotations lying wholly inside a larger exclusion
(tumor_088: 1; tumor_110: 2). The challenge's reference masks disagree on them. tumor_088's mask erases its one:
all of it carries the label that mask gives exclusions. tumor_110's mask keeps both as tumour (92.8 % and 84.6 %
of their pixels, read at 16× downsampling; `docs/notes/reference_mask_nesting.py`). So the rule here is the conservative one: such a lesion is tumour,
and fails the criterion when no kept tile touches its own outline. The tumour area and its % in tiles still
subtract every exclusion. With the exclusions ignored, all three lie entirely in kept tiles, so the criterion is
met: 0 missed, 0 unmeasured, 0 excluded ones untouched. The classes were added after the run and computed
offline from its files. The bucket's 111 train annotation files name their groups `Tumor` (2,171 annotations)
and `Exclusion` (425), none `_0`–`_2`.

## No mixing of masks

Every feature file records `mask_method`. What is guaranteed:

- `cm extract` counts a complete file as done only if it records the current method (`runner.is_done`). Before it
  fetches anything, it moves every file of its jobs made with another mask, or recording none (the 20 pilot
  files), to `features/superseded/<set>/<id>.<method or "unknown">.h5`, logs it, and extracts the slide again. A
  slide superseded again with the same method gets `<id>.<method>.2.h5`, then `.3.h5`, and so on: no old file is
  overwritten. So from the start of a run, each of its slides has in `features/<set>/` a file made with the
  current mask or no file at all, even if a re-extraction fails or the run stops. The superseded files lie
  outside `features/<set>/`, so a reader of the set's features cannot take them in, not even one that searches
  recursively.
- A run with `--only` touches only its own slides: the files of other slides stay where they are, whatever their
  mask, until a run includes them.
- `cm qc-tissue` and `cm qc-tumour` read the features through `features.feature_files`: a file made with another
  mask (or none recorded), or incomplete, is an error naming it. `--any-mask` is the deliberate exception: it
  includes them with a warning line each, and each CSV row records the file's `mask_method`.
- A sparse slide copy records the mask it was planned with, and is fetched again for another one.

Code that reads the feature files later (Plan 2 on) follows the reader rule of the spec (§4.5): it reads
`features/<set>/*.h5`, not recursively, and requires `mask_method == config.MASK_METHOD` of every file.

## Known limits

- **The glass margin is small on some slides.** The median-filtered saturation of the glass (99th percentile) is
  0.016–0.025 on 18 pilot slides, but 0.030 on test_004 and test_001 and 0.027 on tumor_108, against a
  threshold of 0.031. A slide whose glass is tinted a little more would turn background into tissue. In the full
  run this happened once: test_116's glass has a beige tint of about 34/255, and its mask covers the whole image.
  It is kept as extracted, by owner decision (`docs/pilot-report.md`, *QC on all 399 slides*). Each feature
  file records `mask_fraction` (the share of the mask-level image that is tissue), and `cm extract` logs a
  warning above 0.6. The CLAM mask covers 1–20 % of the image on 18 pilot slides, 47 % on test_004 and 61 % on
  test_001 (which would get the warning), and 49 % on tumor_108. A slide with large unscanned
  white areas could run away below 0.6; the precision of `cm qc-tissue` and the contact sheet show it too.
- **Filled holes can be glass.** Where tissue pieces touch, the glass they enclose is filled: on test_001 the
  filled area is 95 % glass, and adds 3.8 % tiles. Over the 20 pilot slides, filling adds 2.5 % tiles. CLAM itself
  keeps large holes as holes; this mask keeps the post-processing of the Otsu mask, as decided.
- Pen marks, debris and the edge of the cover glass are kept as tissue when saturated, as before (CLAM's
  defaults have no pen filter). The CAMELYON17 contact sheets (`cm qc-contact --set c17`, skimmed 2026-12-22)
  show the same in other forms: the star-shaped corner marks of centre 1's slides, faint horizontal scan stripes on
  some centre-2 slides, and scan or cover-glass edges in centres 0 and 3. They add background tiles; no node was seen
  outside a mask.
- **The challenge's tumour reference masks are not uniform.** They encode their labels differently between
  slides (tumor_088's uses 0/1/2 with 2 = tumour, tumor_110's uses 0/2) and treat tumour drawn inside an
  exclusion inconsistently (see *The QC criterion*), so any later use of them, such as localisation in Plan 4,
  must normalise the labels and settle that rule explicitly.

## CAMELYON17: the tinted-glass decision (2026-12-22)

**Decision (owner): no guard. CAMELYON17 uses the CAMELYON16 mask unchanged** (`MASK_METHOD =
clam_sat8_med7_min64_fill_16um`). Every feature file of both datasets uses one mask method, so the model is trained and
tested on features from the same tiling rule, and no CAMELYON16 file is re-extracted.

**The evidence (`cm qc-glass`, `data/qc/glass.csv`, all 899 slides):**

- **CAMELYON17 has no tinted slide.** The glass level (`glass.glass_level`) is the most common value of the
  median-filtered saturation, the quantity the mask thresholds, in a histogram of 255 bins of width 1/255. It is
  taken over the slide pixels only, leaving out the black of absent tiles (the probe images of centres 0, 1 and 3
  are 59–80 % black at the median, and a glass level measured over the black was the black). Its maximum over the
  500 slides is 0.0294, the centre of the bin [7/255, 8/255): on every slide the glass's most common saturation lies
  below the mask threshold of 8/255 = 0.0314.
  - The 27 slides closest to the threshold (glass 0.0255–0.0294) do not have more tissue mask than the others: a
    median mask fraction of 0.38 against 0.36. A glass that crossed into the mask would push that up.
  - 34 slides are flagged because the mask covers more than 0.6 of their non-black area. That is large tissue, not
    glass: none of them is tinted. They are listed in the table and on the contact sheet.
- **CAMELYON16 has one tinted slide, test_116**, glass 0.135 (a beige tint of about 34/255), mask over 99.8 % of the
  image. Against the challenge's tissue reference the candidate guard (threshold 0.167 for this slide) would raise its
  Dice from 0.54 to 0.86 but lower its recall from 1.00 to 0.75: it would also drop a quarter of the tissue. The
  owner kept test_116 as extracted in Plan 1 (`docs/pilot-report.md`).
- On the CAMELYON16 slides with a reference mask whose glass is within 0.006 of the threshold (glass 0.0294), the
  mask's precision is 0.77–0.89 and its recall at least 0.996. A margin that thin costs some precision, and no
  tissue.

**Why not the other two options.**

- *(b) One guard for both.* It would change only test_116, whose recall it cuts to 0.75. It would also add a rule
  to `MASK_METHOD` that no CAMELYON17 slide needs.
- *(c) A guard for CAMELYON17 only.* It changes no CAMELYON17 slide today, and it would give the two datasets
  different mask methods for no gain. The reader rule (`features.feature_files`) would then need two methods, and
  every comparison across datasets would carry that difference.

**What it costs if wrong.** A CAMELYON17 slide with tinted glass would be tiled over its glass. Its bag would hold
background tiles, which dilute an attention model's tumour signal and slow extraction. The table makes such a slide
visible (mask fraction and the contact sheet), and the rule's definition is kept (`glass.guard_threshold`) in case
the SAP needs a sensitivity analysis.
