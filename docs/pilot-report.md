# Pilot report: extraction on 20 CAMELYON16 slides (Plan 1, Task 14)

The pilot ran on 2026-12-19/20 on the M5 Max (MPS, 4 reader workers).
- **Slides:** the first 8 `normal_`, the first 8 `tumor_` (all training slides) and the first 4 `test_` slides of CAMELYON16.
- **Mask runs:** the Otsu mask run was at code commit `c4b609c`, the CLAM mask run at `3058967`.
- **Labels:** no test label was read. The tumour-coverage check uses the **training** annotations, which are public and not sealed.

## Verdict

**The pipeline works:** 20 of 20 slides were done and 0 failed, and every network error recovered on its own.

**The first tissue mask failed its QC.** It missed pale, infiltrating tumour, so it was replaced by CLAM's saturation threshold (owner decision, 2026-12-20; `docs/notes/tissue-mask.md`). The pilot was then re-extracted with the new mask, and passed:
- `cm qc-tumour`: all **47 annotated lesions on the 8 tumour slides are touched by kept tiles**, with 100 % of the tumour area in tiles.

**The full CAMELYON16 run passed:** 399 of 399 slides, 0 failed, in 30.2 h of work. On all 111 training tumour slides, `cm qc-tumour` found **2,171 lesions and 0 missed**; 3 of them lie wholly inside exclusions, and kept tiles touch those too (see *QC on all 399 slides*). One test slide (test_116, tinted glass) is kept with a mask that covers the whole image, by owner decision. See *The full CAMELYON16 run* below.

## Three attempts

1. **2026-12-19 22:45: 0 of 20 slides.** About 8 minutes in, the Wi-Fi dropped: a read timeout, then about 5 minutes of DNS failures. The runner marked every slide as failed within those minutes. Two things came out of this:
   - **The fix wave of the final review.** An outage now pauses the run. It retries for up to 30 minutes with backoff and resumes at the first byte not yet written. A longer outage stops the run cleanly, and the same command resumes it.
   - **Task 15, range reads.** The router is in a neighbour's flat, which gives 2–6 MB/s with drops, so whole-file downloads of CAMELYON16 (753 GB) would take 1.5–3 days. Now only the bytes extraction reads are fetched, into a sparse local copy that OpenSlide reads unchanged (`docs/notes/range-reads.md`).
2. **2026-12-20 01:30–02:14, Otsu mask: 20 of 20 slides, 0 failed.** There were 10 transient network errors: 8 connection resets and 2 TLS handshake timeouts. Each recovered in 3–9 s.
3. **2026-12-20 11:00–13:36, CLAM mask: 20 of 20 slides, 0 failed, about 66 minutes of work.**
   - **Old files:** the runner moved the 20 Otsu files to `features/c16/superseded/`. They have since moved to `features/superseded/c16/`, where the runner now puts superseded files: outside the set's directory, so that no reader of the set's features can take them in.
   - **Network:** there were 11 transient errors: 4 connection resets, 4 read timeouts, 2 TLS handshake timeouts and 1 remote disconnect. Each recovered in 3–5 s.
   - **Sleep:** the laptop slept from 11:57 to 13:27 UTC, after its charger had been unplugged at 10:46. `caffeinate -i` prevents idle sleep, not sleep on a flat battery. The run resumed without an error when power came back. The per-slide seconds come from a monotonic clock that stops during sleep, so they exclude it.

## Per slide

Tiles are shown for both masks. The other columns are for the CLAM run.

| Slide | Tiles (Otsu) | Tiles (CLAM) | Seconds | Tiles/s | Fetched % | File GB | HDF5 MB |
|---|---|---|---|---|---|---|---|
| normal_001 | 1,988 | 3,188 | 79 | 40.3 | 6.8 | 1.26 | 49 |
| normal_002 | 2,210 | 5,707 | 139 | 41.1 | 7.5 | 1.57 | 86 |
| normal_003 | 5,076 | 7,693 | 178 | 43.2 | 7.6 | 2.16 | 116 |
| normal_004 | 1,458 | 2,088 | 64 | 32.8 | 5.2 | 0.99 | 32 |
| normal_005 | 1,776 | 4,506 | 110 | 40.9 | 6.1 | 1.52 | 69 |
| normal_006 | 1,160 | 1,491 | 52 | 28.6 | 4.1 | 1.22 | 24 |
| normal_007 | 3,068 | 5,408 | 130 | 41.7 | 8.0 | 1.63 | 82 |
| normal_008 | 594 | 1,755 | 58 | 30.2 | 4.6 | 1.21 | 29 |
| test_001 | 5,485 | 19,426 | 162 | 119.9 | 21.4 | 1.14 | 383 |
| test_002 | 8,454 | 11,191 | 105 | 106.2 | 12.0 | 2.13 | 328 |
| test_003 | 4,314 | 8,922 | 88 | 101.2 | 10.9 | 1.82 | 240 |
| test_004 | 7,621 | 20,807 | 177 | 117.6 | 20.5 | 1.62 | 459 |
| tumor_001 | 7,699 | 13,746 | 332 | 41.4 | 9.4 | 3.26 | 208 |
| tumor_002 | 4,024 | 5,605 | 147 | 38.2 | 8.7 | 1.68 | 85 |
| tumor_003 | 6,494 | 9,977 | 247 | 40.3 | 10.1 | 2.35 | 150 |
| tumor_004 | 12,288 | 16,337 | 402 | 40.6 | 14.2 | 2.65 | 242 |
| tumor_005 | 3,696 | 4,481 | 123 | 36.5 | 7.6 | 1.47 | 68 |
| tumor_006 | 15,532 | 21,058 | 608 | 34.6 | 16.2 | 2.98 | 311 |
| tumor_007 | 11,120 | 12,878 | 433 | 29.7 | 11.9 | 2.36 | 191 |
| tumor_008 | 13,388 | 15,157 | 338 | 44.8 | 12.3 | 2.77 | 226 |

**By type (CLAM):**

| Type | Median tiles | Mean time | Mean fetched | Mean HDF5 |
|---|---|---|---|---|
| Normal | 3,847 | 101 s | 6.2 % | 61 MB |
| Tumour | 13,312 | 329 s | 11.3 % | 185 MB |
| Test | 15,308 | 133 s | 16.2 % | 353 MB |

**Why train and test slides differ in pace:** training slides also get 4 HED-augmented views and run at about 40 tiles/s. Test slides have no views but keep their tiles as JPEG, and run at about 110 tiles/s.

**Totals:**

| Measure | Otsu | CLAM |
|---|---|---|
| Tiles | 117,445 | 191,421 (1.63×) |
| Seconds | 2,547 | 3,974 |
| Fetched | 3.26 GB (8.6 %) | 4.06 GB (10.7 %) |

Both runs fetched from the same 37.8 GB of slides. Macenko estimation failed on 0 of 20 slides in both runs.

**Speed (smoke test on tumor_108, 10,557 tiles with the Otsu mask, 226 s):**
- Phikon-v2 (raw tiles) ran at 334 tiles/s. The bar is ≥ 150, and the random-weight benchmark gave 204.
- Macenko adds 32 s, the 4 HED views 133 s and ResNet-50 4.6 s.
- Waiting for the readers took 22 s, so the readers keep up.

## Tissue mask: the first QC failed, and why

**Dice against the official `background_tissue` masks** was median 0.576 (worst: normal_008 at 0.153), against the planned sanity bar of 0.85. Splitting it shows what happened:
- **Precision was 0.96–1.00:** what we called tissue was tissue.
- **Recall was 0.08–0.87:** we missed a lot.

The overlays show that most of the miss is pale perinodal fat and loose connective tissue, which the official masks count as tissue.

**Coverage of annotated tumour is the check that matters for this task.** It was run on the 8 pilot tumour slides with their public training annotations, and it found a real defect:
- **On tumor_004, 6 of the 7 annotated lesions lay entirely outside the kept tiles**, and only 51 % of the tumour area was encoded.
- The cause: the tumour infiltrates a pale, loosely cellular area whose saturation lies below the Otsu threshold (0.139) that the dark node sets.
- The other 7 slides were 97–100 % covered.

Mask variants, measured on the 20 stored thumbnails (`docs/notes/mask_variants.py`):

| Mask | Median Dice | Median recall | Tiles × | Lesions missed |
|---|---|---|---|---|
| Otsu on saturation (old) | 0.576 | 0.405 | 1.00 | 6 |
| Fixed saturation > 0.05 | 0.730 | 0.579 | 1.42 | 1 |
| Fixed saturation > 0.03 | 0.800 | 0.685 | 1.74 | 0 |
| **CLAM: median filter 7, saturation > 8/255** | 0.790 | 0.664 | 1.63 | **0** |

**The decision (owner, 2026-12-20).**
- **The new mask** is CLAM's threshold, the field's standard for MIL pipelines.
- **The Dice bar was miscalibrated.** No saturation threshold reaches 0.85, because the official masks include very pale fat.
- **The new criterion** is the one the task needs: every annotated training lesion is touched by a kept tile (`cm qc-tumour`).
- **Dice, precision and recall** are still reported (`cm qc-tissue`), but only descriptively.
- **Timing:** the change was made on QC data only, before any model training and before the statistical analysis plan.

## Tissue mask: the re-extracted pilot (CLAM)

**`cm qc-tumour`: 8 slides, 47 lesions, 0 missed. On every slide, 100 % of the tumour area lies in kept tiles.** This was measured on the files extraction actually wrote, not on recomputed thumbnails. It confirms the variants table.

**`cm qc-tissue`:**

| Measure | Median | Worst |
|---|---|---|
| Dice | 0.790 | 0.305 (normal_008) |
| Precision | 0.958 | 0.871 (test_001) |
| Recall | 0.664 | 0.185 (normal_008) |

The two weak ends, read on the overlays:
- **Low recall on normal_008 is nearly unstained perinodal fat.** The node, the stroma strands and the vessel walls are kept. What the official mask adds is adipocytes with thin, almost colourless septa.
- **Low precision on test_001 is glass.** The slide holds four tissue pieces close together. Hole filling turns the glass enclosed between them into tissue, and scanner tint just above 8/255 adds blocky patches at the scan-region edges. About 13 % of its mask lies outside the official mask, and its mask covers 61 % of the image. This tripped the runner's `mask_fraction` warning (threshold 60 %), the only warning in the pilot. test_004 behaves similarly (10 %) without tripping it. The cost is extra glass tiles: compute, disk and some empty instances in the MIL bags. No tissue is lost.

## The full CAMELYON16 run (CLAM)

**399 of 399 slides are complete, 0 failed.** Every file carries the mask method `clam_sat8_med7_min64_fill_16um`, and no failures CSV was written. The run started on 2026-12-20 at 13:38 UTC and ended on 2026-12-21 at 22:24 UTC. It extracted 379 slides; the 20 pilot slides were already complete and were skipped.

| Item | Projection from the pilot | Actual |
|---|---|---|
| Work | about 21 h for 399 slides | 30.2 h for 399 (29.1 h for the 379 of this run) |
| Fetched | about 81 GB | 107 GB of 753 GB (14.2 %) |
| HDF5 | about 67 GB | 101 GB |
| Tiles | — | 5,694,812 |

**Wall time was 32.8 h.** Of that, the run was paused by hand for 2.9 h (the laptop moved to another network) and the laptop slept for 0.7 h. The remaining 29.2 h of wall time match the 29.1 h of summed per-slide work, so downloading never held extraction up. One slide, tumor_020, was paused mid-extraction; its `seconds` attr includes about 2,370 s of the pause, which the numbers here subtract.

**How the slides were fetched.** MD5 verified: 1 of 399 (tumor_108, downloaded whole). Range-fetched: 398, with `md5_verified = false`; their integrity rests on the checks in `docs/notes/range-reads.md`. Whole-file fallbacks: 0 (no file records a `fallback_reason`, and no log line reports one). All 398 range-fetched slides record a multipart S3 ETag (39–474 parts), which is not the file's MD5, so it cannot stand in for the check. Counted from the HDF5 attrs with `docs/notes/fetch_provenance.py`.

### Why the projection was low: the pilot sampled one hospital

The pilot took the first 8 `normal_` and the first 8 `tumor_` slides, and all of them come from Radboud. Utrecht's slides (`normal_101`–`160`, `tumor_071`–`111`) have tighter scan regions holding more tissue, so they carry about twice as many tiles:

| Group | Slides | Tiles, median | Tiles, total | Work, h | Tiles/s | Fetched | HDF5, GB | Mask fraction, median |
|---|---|---|---|---|---|---|---|---|
| normal, Radboud | 99 | 7,657 | 922,111 | 6.3 | 41.0 | 11.5 % | 13.7 | 0.07 |
| normal, Utrecht | 60 | 18,024 | 1,152,962 | 7.6 | 42.3 | 15.9 % | 16.9 | 0.37 |
| tumor, Radboud | 70 | 11,738 | 870,983 | 5.8 | 41.5 | 12.3 % | 12.9 | 0.11 |
| tumor, Utrecht | 41 | 19,024 | 826,300 | 5.7 | 39.9 | 19.2 % | 12.1 | 0.38 |
| test (both) | 129 | 12,958 | 1,922,456 | 4.8 | 111.4 | 15.1 % | 45.6 | 0.17 |
| **all** | **399** | **13,224** | **5,694,812** | **30.2** | **52.4** | **14.2 %** | **101.2** | **0.15** |

`uv run python docs/notes/full_run_numbers.py` reproduces this table from the feature files.

- **Training slides run at about 41 tiles/s** because each tile is encoded 5 times (the original and 4 HED views). Test slides run at about 111 tiles/s, with no views.
- **Test slides carry their JPEG tiles,** for the demo and the heatmaps, so they take 45.6 of the 101 GB.
- **The extremes:** test_069 has the most tiles (61,695) and normal_042 the fewest (332).
- **tumor_108 counts as fetched whole.** It was downloaded whole earlier, for its MD5 check.

**Lesson for later pilots:** sample across hospitals, not the first N slides of a sorted list.

### QC on all 399 slides

**`cm qc-tumour`: 111 slides, 2,171 annotated lesions, 0 missed.** On 95 slides, 100.0 % of the tumour area lies in kept tiles. The lowest is 99.3 % (tumor_057, then tumor_049 at 99.3 % and tumor_054 at 99.4 %). What is missing lies at the edge of the tissue. It falls either outside the mask (`pct_in_mask`) or in tiles below the 25 % tissue threshold (`pct_in_tiles`); the CSV has both columns.

**3 lesions lie wholly inside exclusions.** Each is a small tumour annotation drawn inside a larger exclusion (tumor_088: 1; tumor_110: 2). The challenge's reference masks disagree on them. tumor_088's mask erases its one: all of it carries the label that mask gives exclusions. tumor_110's mask keeps both as tumour (92.8 % and 84.6 % of their pixels, read at 16× downsampling). So `cm qc-tumour` counts such lesions apart, as excluded, and treats them conservatively, as tumour: one that no kept tile touches fails the criterion. All 3 lie entirely in kept tiles, with the exclusions ignored (420, 8,277 and 1,713 µm², 100 % of each).

**The criterion is met.** The excluded count, and the unmeasured count (lesions with no pixel in the mask's raster), were added after the run. Both were computed offline from the run's files, through `cm qc-tumour`'s own code with its downloader disabled: 111 slides, 2,171 lesions, 0 missed, 0 unmeasured, 3 wholly inside exclusions, all 3 touched by kept tiles. Every other column matches the CSV. The verdict line reads: criterion met.

**`cm qc-tissue`:**

| Group | Slides | Dice, median | Precision, median | Recall, median |
|---|---|---|---|---|
| normal, Radboud | 99 | 0.761 | 0.973 | 0.619 |
| normal, Utrecht | 60 | 0.957 | 0.946 | 0.980 |
| tumor, Radboud | 70 | 0.822 | 0.974 | 0.718 |
| tumor, Utrecht | 41 | 0.942 | 0.948 | 0.963 |
| test | 129 | 0.880 | 0.950 | 0.822 |
| **all** | **399** | **0.866** (min 0.254, normal_045) | **0.961** (min 0.367, test_116) | **0.797** (min 0.146, normal_045) |

- **Low recall is perinodal fat, as in the pilot.** The official masks include large fat lobules around the node, almost colourless at mask resolution. Our mask keeps the node, the stroma strands and the vessel walls, and drops the fat between them (normal_045 is the extreme case). This is mostly a Radboud pattern; on Utrecht's slides recall is about 0.97. The coverage check above is the criterion that matters here, and it found no lesion missed.
- **normal_042's low precision (0.72) is a size effect.** Its tissue is a single small node (332 tiles), so a few specks along the scan-region edge weigh heavily.

**The `mask_fraction` warning (mask over 60 % of the image) fired on 15 slides.** Each was checked against the official mask:

| Slide | Mask fraction | Dice | Precision | Recall | Reading |
|---|---|---|---|---|---|
| normal_123 | 0.74 | 0.969 | 0.946 | 0.994 | large tissue filling the scan region; filled gaps |
| normal_125 | 0.62 | 0.967 | 0.942 | 0.994 | large tissue filling the scan region; filled gaps |
| test_001 | 0.61 | 0.931 | 0.871 | 0.999 | glass between pieces (pilot) |
| test_012 | 0.60 | 0.942 | 0.899 | 0.989 | two sections; filled gaps in fibrofatty tissue |
| test_014 | 0.63 | 0.946 | 0.900 | 0.996 | large tissue; filled gaps |
| test_016 | 0.62 | 0.974 | 0.949 | 1.000 | large tissue; filled gaps |
| test_033 | 0.65 | 0.877 | 0.783 | 0.997 | glass between pieces, coverslip edge |
| test_037 | 0.74 | 0.936 | 0.881 | 0.998 | large tissue; filled gaps, scan-region edge |
| test_042 | 0.66 | 0.945 | 0.900 | 0.994 | glass between pieces, scan-region edge |
| test_048 | 0.75 | 0.911 | 0.838 | 0.999 | glass between pieces |
| test_055 | 0.63 | 0.943 | 0.894 | 0.999 | large tissue; filled gaps |
| test_069 | 0.67 | 0.868 | 0.769 | 0.996 | glass between pieces, coverslip edge |
| test_099 | 0.60 | 0.936 | 0.881 | 0.999 | glass between pieces |
| test_105 | 0.68 | 0.968 | 0.944 | 0.994 | one large node; a rim along its capsule |
| **test_116** | **1.00** | **0.537** | **0.367** | **1.000** | **tinted glass: the whole slide is "tissue"** |

- **14 of the 15 are benign, read on the overlays.** Recall is 0.989 or more on all of them. Most are simply large: the tissue fills much of the scan region. The extra area outside the official mask is of two kinds:
  - gaps between fat lobules and strands that hole filling closes;
  - on the multi-piece slides (test_001, test_033, test_042, test_048, test_069, test_099), glass enclosed between pieces, plus strips along the scan-region or coverslip edge.

  That costs some glass tiles, not tissue.
- **test_116 is the one failure of the threshold.** Its glass has a beige tint with a saturation of about 34/255, above the 8/255 threshold, so the mask covers the whole image. All of its tissue is kept, but about 63 % of its 25,488 tiles are glass.
- **What a fix would cost.** A threshold set relative to the slide's own glass (the glass's saturation plus a margin) brings test_116 to Dice 0.86–0.90. It does so by dropping the pale fatty rim of the nodes and most of a small pale piece: recall 0.75–0.87.
- **Owner decision, 2026-12-21: keep test_116 as extracted.** Losing tissue is worse than encoding glass, and the training bags hold glass tiles too, from the multi-piece slides. A guard against tinted glass will be decided at the CAMELYON17 go.

### Operations

- **Network:** 149 transient errors over the run:
  - 96 connection resets
  - 27 TLS handshake timeouts
  - 22 read timeouts
  - 3 remote disconnects
  - 1 HTTP 503

  Every one recovered without a failure, in 4 s at the median and 20 s at most (590 s in all).
- **Second Wi-Fi:** from 2026-12-21 11:52 UTC the laptop ran on another network, 2.4 GHz at about −73 dBm, giving about 3 MB/s on one stream and 2 MB/s on 8. The pace did not change. On the tumour slides the run needs only about 1.1 MB/s on average, and the next slide downloads during the current one.
- **Power:** under full GPU load the charger falls about 8 W short, so the battery sinks slowly even on AC (62 % to 43 % over two hours one night). A guard script, `docs/notes/power_guard.sh`, watched the run. It pauses the extraction (SIGSTOP) at 20 % battery and resumes it (SIGCONT) at 45 %, or after 40 minutes at most in this run. It never had to act. Since then its longest pause defaults to 25 minutes: the downloader's 30-minute outage budget runs on while the process is stopped. It now takes the PID from the lock that `cm extract` holds, which also stops a second run of the same set, and writes its pauses into the run's log as well.
- **Sleep and pauses:** after each of them the run resumed by itself without an error. The per-slide `seconds` come from a monotonic clock, which stops during sleep but not while a process is stopped.

**CAMELYON17** (500 labelled slides): at the C16 test pace, scaled by slide size, it projects to about 32 h, fetching about 208 GB of 1,461 GB (at the full run's 14.2 %, up from the pilot's 10.7 %). It needs its own go, and a 5-slide smoke run first, one slide per hospital, because its scanners are untested. The open question on tinted glass goes with that go.

## Other observations

- **HED views.** The augmentation gallery for tumor_108 shows view 0 tinting the glass background cyan. The owner judged it plausible and kept σ = 0.05 (`docs/notes/hed-augmentation.md`).
- **Philips padding.** CAMELYON16 TIFFs from the ASAP writer report vendor "philips" and store levels 2–8 padded to whole tiles. Range reads map levels to pages with this in mind.
- **Partial tiles.** A partly fetched JPEG tile decodes without an error but gives wrong pixels. Range reads therefore complete every partly fetched tile, so each tile is either complete or entirely absent. Reading an absent tile raises an error.
- **Network.** 5 GHz at −63 to −72 dBm through the neighbour's router. Resets are frequent (10–11 per hour of fetching) but brief.
- **Power.** A long run needs the charger connected. On battery, the M5 Max under this load lasts about 70 minutes, then sleeps. Even on AC the charger falls about 8 W short, so a run longer than a day needs the power guard (see *Operations* above).
