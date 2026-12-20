# Pilot report: extraction on 20 CAMELYON16 slides (Plan 1, Task 14)

The pilot ran on 2026-12-19/20 on the M5 Max (MPS, 4 reader workers).
- **Slides:** the first 8 `normal_`, the first 8 `tumor_` (all training slides) and the first 4 `test_` slides of CAMELYON16.
- **Mask runs:** the Otsu mask run was at code commit `c4b609c`, the CLAM mask run at `3058967`.
- **Labels:** no test label was read. The tumour-coverage check uses the **training** annotations, which are public and not sealed.

## Verdict

**The pipeline works:** 20 of 20 slides were done and 0 failed, and every network error recovered on its own.

**The first tissue mask failed its QC.** It missed pale, infiltrating tumour, so it was replaced by CLAM's saturation threshold (owner decision, 2026-12-20; `docs/notes/tissue-mask.md`). The pilot was then re-extracted with the new mask, and passed:
- `cm qc-tumour`: all **47 annotated lesions on the 8 tumour slides are touched by kept tiles**, with 100 % of the tumour area in tiles.

The full CAMELYON16 run started on 2026-12-20 at 13:38 UTC with the new mask.

## Three attempts

1. **2026-12-19 22:45: 0 of 20 slides.** About 8 minutes in, the Wi-Fi dropped: a read timeout, then about 5 minutes of DNS failures. The runner marked every slide as failed within those minutes. Two things came out of this:
   - **The fix wave of the final review.** An outage now pauses the run. It retries for up to 30 minutes with backoff and resumes at the first byte not yet written. A longer outage stops the run cleanly, and the same command resumes it.
   - **Task 15, range reads.** The router is in a neighbour's flat, which gives 2–6 MB/s with drops, so whole-file downloads of CAMELYON16 (753 GB) would take 1.5–3 days. Now only the bytes extraction reads are fetched, into a sparse local copy that OpenSlide reads unchanged (`docs/notes/range-reads.md`).
2. **2026-12-20 01:30–02:14, Otsu mask: 20 of 20 slides, 0 failed.** There were 10 transient network errors: 8 connection resets and 2 TLS handshake timeouts. Each recovered in 3–9 s.
3. **2026-12-20 11:00–13:36, CLAM mask: 20 of 20 slides, 0 failed, about 66 minutes of work.**
   - **Old files:** the runner moved the 20 Otsu files to `features/c16/superseded/`.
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
- The other 7 slides were 98–100 % covered.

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

The pilot pace, scaled by slide size, gives these projections:

| Item | Projection |
|---|---|
| Time | about 21 h for 399 slides |
| Fetched | about 81 GB |
| HDF5 | about 67 GB; test slides carry their JPEG tiles. Free disk: 959 GB |

Started 2026-12-20 13:38 UTC: 379 slides to do, the 20 pilot slides already complete.

**CAMELYON17** (500 labelled slides) projects to about 32 h, fetching about 157 GB. It needs its own go, and a 5-slide smoke run first, one slide per hospital, because its scanners are untested.

## Other observations

- **HED views.** The augmentation gallery for tumor_108 shows view 0 tinting the glass background cyan. The owner judged it plausible and kept σ = 0.05 (`docs/notes/hed-augmentation.md`).
- **Philips padding.** CAMELYON16 TIFFs from the ASAP writer report vendor "philips" and store levels 2–8 padded to whole tiles. Range reads map levels to pages with this in mind.
- **Partial tiles.** A partly fetched JPEG tile decodes without an error but gives wrong pixels. Range reads therefore complete every partly fetched tile, so each tile is either complete or entirely absent. Reading an absent tile raises an error.
- **Network.** 5 GHz at −63 to −72 dBm through the neighbour's router. Resets are frequent (10–11 per hour of fetching) but brief.
- **Power.** A long run needs the charger connected. On battery, the M5 Max under this load lasts about 70 minutes, then sleeps.
