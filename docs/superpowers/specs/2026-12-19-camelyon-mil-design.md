# Design: slide-level metastasis detection on CAMELYON16, adapted and validated on CAMELYON17

- **Date:** 2026-12-19
- **Status:** design agreed in conversation; this document awaits review
- **Owner:** Stefan Kolling. Every design choice below was his decision; the reasons are recorded so he can defend them.

## 1. Purpose

This is a public portfolio project for an application as *Translational Scientist* (computational pathology). It has to show two skills:

1. Building a whole-slide-image (WSI) pipeline in PyTorch.
2. Validating it the way a translational scientist would: a statistical analysis plan (SAP) written and time-stamped before training, confidence intervals, calibration, external validation across hospitals, and an explanation of the model that is itself validated.

It is not a clinical tool, and the model card says so.

## 2. Data

All data come from the AWS open-data bucket `s3://camelyon-dataset` (public, CC0, no account needed). Facts checked on 2026-12-19:

| Set | Slides | Labels | Size |
|---|---|---|---|
| CAMELYON16 training | 270 (159 normal, 111 tumour: 53 micro, 58 macro) | `evaluation/reference.csv` | 753 GB, together with the test set |
| CAMELYON16 test | 129 (80 negative, 27 micro, 22 macro) | `evaluation/reference.csv` (public) | (included above) |
| CAMELYON17, patients 000–099 | 500 (100 patients × 5 nodes, 20 patients per hospital) | `stages.csv`: 318 negative, 36 ITC, 59 micro, 87 macro | 1,461 GB |

- CAMELYON16 came from Radboud UMC and UMC Utrecht. Its README lists known issues: `test_049` was removed as a duplicate, `normal_86` was renamed to `tumor_111`, and 20 tumour slides are not exhaustively annotated.
- CAMELYON16 includes official tissue masks for all 399 slides in `background_tissue/` (Bándi et al., PeerJ 2019, at 2 µm/px).
- CAMELYON17's README lists the five hospitals in this order: Radboud UMC, CWZ Nijmegen, UMC Utrecht, Rijnstate Arnhem, LPON Hengelo. It does **not** say which `center` index (0–4) belongs to which hospital, so that mapping has to be verified (§4.5).
- Per-hospital volume in CAMELYON17 ranges from 98 to 472 GB for the same 100 slides, because the scanners compress differently.
- To plan the precision estimates, only the *class counts* of the test set were inspected. No slide-level test label has been used.

## 3. Decisions and their reasons

| # | Decision | Reason |
|---|---|---|
| 1 | Frozen tile encoder **Phikon-v2** (ViT-L/16, Owkin) | No account or token needed. Its pretraining data are published and contain no CAMELYON, so test-set contamination is ruled out. Measured ~204 tiles/s end to end on the M5 Max, against ~46 for H-optimus-0, which is gated and trained on undisclosed data. Licence: Owkin non-commercial, fine for a showcase. |
| 2 | Baselines: **mean-pooling** (same layers), and **ImageNet ResNet-50** features under the same attention model | Each comparison changes one thing only: the aggregation, or the encoder. |
| 3 | Primary endpoint: **CAMELYON16 test slide-level AUC**. Key secondary, in fixed sequence: **AUC in the 3 CAMELYON17 hospitals not used for CAMELYON16**, unadapted | Comparable with the literature (JAMA 2017). The external hospitals answer whether the model transfers. |
| 4 | **ITC = negative** in the main analysis; ITC = positive as a sensitivity analysis | TNM stages ITC-only as pN0(i+), i.e. node-negative. CAMELYON16 has no ITC class. Excluding ITC slides would cause spectrum bias. |
| 5 | Intended use: **triage at 95% sensitivity**, threshold from out-of-fold predictions; flagging at 95% specificity as secondary | A missed metastasis is the costly error. The 49 test positives cannot support a rule-out claim: even 47/49 detected gives a 95% CI of 86–99%. |
| 6 | CAMELYON17 adaptation **stepwise**: unadapted → recalibrated → fine-tuned + recalibrated | Separates calibration drift (fixable by recalibration, which cannot change the AUC) from loss of discrimination (needs fine-tuning). |
| 7 | Time stamps by **OpenTimestamps** | Only the SHA-256 fingerprint leaves the machine. The proof is Bitcoin-anchored and anyone can verify it. No account needed. |
| 8 | Streaming: **whole-file parallel download + OpenSlide, then delete** | Simple, standard and proven. A range-request reader (fetching only the 13% of bytes holding 20× tissue) stays a fallback in case the network becomes the bottleneck. → adopted 2026-12-19 after the pilot (owner decision; `docs/notes/range-reads.md`) |
| 9 | Tiles are **112 × 112 µm** (0.5 µm/px, 224 px) on every scanner | Taking 224 px as stored would cover different tissue areas per hospital (0.453 vs 0.486 µm/px in CAMELYON16 alone): a hidden bias exactly where hospitals are compared. |
| 10 | **Colour augmentation = main model** (and the release model); raw and per-slide **Macenko** normalisation are comparison arms | Augmentation is standard practice and makes the released model more robust. The three arms answer whether normalisation or augmentation handles stain shift better (cf. Tellez et al., MedIA 2019, to be verified), now with a foundation model. Macenko qualifies as deployable: it needs only the slide itself, no labels and no data from the target site. |
| 11 | **No hyperparameter search**: CLAM/ABMIL default values, fixed in the SAP | Every tuned value is a researcher degree of freedom. Fixed defaults are easier to defend. |
| 12 | Success criteria from **clinical anchors**: H1 lower 95% bound > **0.884**; H2 lower 95% bound > **0.810** | 0.884 is the best of 11 pathologists reading under routine time pressure; 0.810 is the panel's mean (Ehteshami Bejnordi et al., JAMA 2017; verified). Caveat: both anchors were measured on the CAMELYON16 test set. |
| 13 | Explainability: signed **contribution maps**, a pre-specified **localisation and deletion test**, **galleries + error review**, **morphology clusters** | An explanation is a claim and gets validated like one (cf. Ghassemi et al., Lancet Digit Health 2021). |
| 14 | **Web demo** (free CPU Hugging Face Space: slide browser + live region scoring) and a **Hugging Face model release** | Portfolio visibility. The released model is pre-specified (decision 10), so the release does not involve picking the best arm afterwards. |

## 4. Pipeline

### 4.1 Repository and environment

- `~/Coding/camelyon-mil`: local git only. Nothing is pushed or published without an explicit go-ahead.
- `uv` with Python 3.12 and a lock file pinning every package version. Phikon-v2 is pinned to an exact Hugging Face revision.
- `data/` (slides in transit, features, masks), `runs/` (models, predictions) and `release/` are git-ignored.
- One command per step, for example `uv run cm extract --set c16`.

### 4.2 Units

| Unit | Job | In → out |
|---|---|---|
| `manifest` | One table of all slides: ID, dataset, hospital, patient, label, size, MD5 | bucket listing, `reference.csv`, `stages.csv`, `checksums.md5` → `manifest.csv`. Test labels go into a sealed file that only `evaluate` opens. |
| `split` | CAMELYON17 split by patient: per hospital 5 adaptation / 15 held-out, stratified by node status (pN ≥ pN1mi), fixed seed | manifest → `c17_split.csv` (stamped with the SAP) |
| `fetch` | Parallel ranged download (8 streams), MD5 check, prefetch the next 2 slides, delete after use. *2026-12-19: by default only the bytes extraction reads are fetched (range reads, decision 8), and their MD5 cannot be checked; whole downloads (kept slides, fallbacks, `--fetch whole`) are still MD5-checked. Each feature file records `fetch` and `md5_verified`; see `docs/notes/range-reads.md`* | slide ID → local file |
| `tissue` | Tissue mask: saturation, Otsu with a floor, holes filled, at ~16 µm/px. A tile is kept if ≥ 25% of it is tissue. *2026-12-20: Otsu replaced by CLAM's saturation threshold (median 7 px, > 8/255) after the pilot; see `docs/notes/tissue-mask.md`* | slide → mask, tile grid in µm |
| `extract` | Read large regions, cut 112 µm tiles, resize to 224 px, encode in fixed fp16 batches of 64. Variants: raw (Phikon-v2 + ResNet-50), Macenko (Phikon-v2), 4 HED-augmented views (Phikon-v2, CAMELYON16 training slides only). Keeps the C16 test tiles as JPEG | slide → one HDF5 file per slide |
| `mil` | Gated ABMIL and the mean-pool model; outer 5-fold CV with an inner early-stopping split; 5-fold ensemble | features, labels → models, out-of-fold predictions |
| `adapt` | Pooled logistic recalibration; fine-tuning for a fixed 10 epochs at half the learning rate | model + adaptation features → adapted models |
| `evaluate` | All SAP analyses. Refuses to open sealed labels unless the model stamp matches | predictions + sealed labels → result tables |
| `explain` | Contribution maps, localisation, deletion test, galleries, error-review sheet, clusters | models, features, annotations → figures, tables |
| `report` | ROC, calibration and forest plots, built only from result files | results → `README.md` figures |
| `package` | Hugging Face release: safetensors per fold, config (preprocessing, Phikon-v2 revision, threshold, calibration), model card | frozen main model → `release/` |
| `demo` | Gradio app. Space mode: slide browser + live region scoring. Local mode: adds whole-slide inference | release + precomputed results → app |

### 4.3 Feature extraction

- **Encoders:**
  - Phikon-v2 summary (CLS) token: 1,024 numbers.
  - ResNet-50 (ImageNet), cut after block 3 and average-pooled: 1,024 numbers, as in CLAM.
- **Precision:** fp16, with a test that fp16 and fp32 vectors agree (cosine > 0.999).
- **Macenko:** stain matrix estimated once per slide from a sample of its tissue tiles, then applied to every tile. The reference target is the pinned implementation's default.
- **HED augmentation:** 4 views per CAMELYON16 training slide. Each view draws **one** HED perturbation for the whole slide (Tellez "HED-light" strength, exact values to be taken from the paper), because stain varies between slides, not between tiles.
- **HDF5 per slide:** tile coordinates (level-0 px and µm), feature sets, thumbnail, tissue mask, metadata (µm/px, scanner, MD5, Phikon-v2 revision).
- **Resumable:** a per-slide done marker; an interrupted slide is redone from scratch. Runs under `caffeinate`, and the log shows progress and remaining time.
- **Expected cost** (benchmark on one slide, `tumor_108`; tile counts estimated from file sizes, ±50%):

| Workload | Tiles | GPU time |
|---|---|---|
| CAMELYON16: raw + Macenko + 4 augmented views + ResNet-50 | ~21 M Phikon-v2 passes | ~29 h |
| CAMELYON17: raw + Macenko + ResNet-50 | ~18 M Phikon-v2 passes | ~24 h |

- **Total:** ~2.3 days. The download (~25 MB/s on the router's Wi-Fi) overlaps with the GPU work. Storage is ~130 GB.
- **Constraints:** the laptop stays plugged in, lid open, and connected directly to the router; via the repeater the line gives only ~1 MB/s.

### 4.4 Models and training

- **ABMIL (gated attention, Ilse et al. 2018):**
  - Linear 1024→512 + ReLU + dropout 0.25.
  - Gated attention: tanh and sigmoid branches of 256, multiplied, → 1 weight per tile, softmax over the slide's tiles.
  - Attention-weighted sum → linear → slide logit.
  - ~0.8 M parameters. The output layer is linear, so the slide logit splits exactly into per-tile contributions.
- **Mean-pool model:** identical except the average replaces the attention weights.
- **Training:** one slide per step, binary cross-entropy.
  - Optimiser: Adam, learning rate 2e-4, weight decay 1e-5, at most 200 epochs, early stopping with patience 20 after epoch 50. These are CLAM's defaults, to be confirmed against the CLAM repository when the SAP is written.
  - Augmented arms: each epoch draws one of the 5 versions (raw + 4 views) per slide.
  - Inference always uses raw features, or Macenko features for A-mac. Augmentation is used only in training.
- **Cross-validation:**
  - Outer 5 folds, stratified by label and hospital, give the out-of-fold predictions that set the thresholds.
  - Inside each training fold, 15% of the slides are held out for early stopping on validation loss.
- **Final model:** the 5 fold models, averaging logits. Because the threshold comes from single models but is applied to the ensemble, the threshold's effect on each fold model is also reported.
- **Arms:**

| Arm | Encoder | Aggregation | Stain handling | Compared with |
|---|---|---|---|---|
| **M (main, release)** | Phikon-v2 | ABMIL | HED augmentation | — |
| A-raw | Phikon-v2 | ABMIL | none | M (effect of augmentation) |
| A-mac | Phikon-v2 | ABMIL | Macenko | A-raw, M (normalisation vs augmentation) |
| B-mean | Phikon-v2 | mean-pool | HED augmentation | M (effect of attention) |
| B-r50 | ResNet-50 | ABMIL | none | A-raw (effect of the encoder) |

- **Adaptation (every arm, same recipe):**
  - Recalibration: intercept and slope on the 125 adaptation slides, pooled across hospitals. Per-hospital recalibration is a sensitivity analysis. The 95%-sensitivity threshold is re-derived on the same set.
  - Fine-tuning: 10 epochs at half the learning rate, raw adaptation features, no early stopping, then recalibration.

### 4.5 Data checks before any model sees a label

1. The MD5 of every slide matches `checksums.md5`. *2026-12-19: this holds for whole downloads only (`fetch = "whole"`, `md5_verified = true`). For range-fetched slides (`fetch = "range"`, `md5_verified = false`) the integrity checks of `docs/notes/range-reads.md` replace it; their `md5` attr names the published file and is not a checksum of what was read, so the check reads `md5_verified`, never `md5`. The report counts both kinds (CAMELYON16: 1 whole and verified, 398 range-fetched; `docs/notes/fetch_provenance.py`).*
2. The manifest reproduces the documented counts (§2).
3. **Hospital mapping:** scanner and µm/px from each slide's metadata settle which `center` index is which hospital, in both datasets.
4. **CAMELYON16/17 overlap:** perceptual hashes of thumbnails. CAMELYON17 patients with a near-duplicate CAMELYON16 slide move from held-out to excluded, and this is reported. The rule is fixed in the SAP. *2026-12-22: the perceptual hash scored different slides alike on the real data and was replaced by a two-stage registration score; no candidate was found, so no patient is excluded (`docs/SAP.md` §5.5, `docs/data-validation.md` §4).*
5. **Tissue detection:** Dice against the official masks on all 399 CAMELYON16 slides, plus a contact sheet of all ~900 thumbnails with their masks, skimmed once. *2026-12-20: the gate is now tumour coverage (every annotated lesion of the CAMELYON16 train tumour slides touched by a kept tile, `cm qc-tumour`); Dice, precision and recall are reported descriptively. See `docs/notes/tissue-mask.md`.*
6. **Exclusions:** only for technical failure (unreadable file, no tissue found), never because of appearance after predictions have been seen.

All of these go into a generated data-validation report: `docs/data-validation.md` (`cm data-report`).

**Reading the features.** Every consumer of the feature files (the data-validation report, `mil`, `adapt`, `explain`) reads `data/features/<set>/*.h5`, not recursively, and requires `mask_method == config.MASK_METHOD` of every file. Files made with an earlier tissue mask lie in `data/features/superseded/<set>/` and are never features (`docs/notes/tissue-mask.md`, *No mixing of masks*).

## 5. Analysis plan (content fixed here; the SAP document itself is written in step 2)

*2026-12-22: the SAP is `docs/SAP.md` (version 1.0). It fixes this section and §6 in detail and holds where the two differ.*

Structure: the JAMA SAP guideline (Gamble et al. 2017), plus the TRIPOD+AI reporting items.

- **Analysis sets:**
  - CAMELYON16 test: 129 slides.
  - CAMELYON17 held-out: 75 patients / 375 slides, of which the 3 new hospitals contribute 45 patients / 225 slides.
  - Adaptation set (25 patients): used only for adapting.
- **Primary (H1):** slide-level AUC of model M on the CAMELYON16 test set. 95% CI by stratified bootstrap (10,000 resamples). Met if the lower bound > 0.884.
- **Key secondary (H2, assessed only if H1 is met):** slide-level AUC of the unadapted model M in the 3 new hospitals, with a patient-cluster bootstrap. Met if the lower bound > 0.810.
- **Descriptive secondary endpoints (95% CIs, no multiplicity adjustment, labelled exploratory):**
  - sensitivity and specificity at both operating points
  - calibration intercept, slope, Brier score and smoothed calibration plot
  - patient-level AUC, sensitivity and specificity for pN ≥ pN1mi (patient score = maximum of the 5 node scores)
  - results per hospital
  - the adaptation steps as paired differences
  - the arm comparisons as paired AUC differences
  - sensitivity for micro- vs macrometastases
  - the explainability metrics (§6)
- **Sensitivity analyses:**
  - ITC = positive
  - per-hospital recalibration
  - DeLong CIs
  - worst case: technically failed slides count as misclassified
- **Precision statement** (Hanley–McNeil at AUC ≈ 0.95):
  - ±0.045 on CAMELYON16 test
  - ±0.04–0.05 for the 3 new hospitals pooled
  - ±0.07 per hospital
- **Protocol:**
  - Stamp 1 covers the SAP, the CAMELYON17 split and this design, before any training.
  - Stamp 2 covers all frozen models and the evaluation code, before sealed labels are opened.
  - Every deviation goes into a dated deviations table with its reason.
  - Software versions and seeds are recorded.

## 6. Explainability

1. **Signed contribution maps:** the contribution of tile *i* is its attention weight × (output weights · the tile's hidden vector). The contributions sum exactly to the slide logit, and stay exact for the logit-averaged ensemble. Maps show red for tumour, blue against.
2. **Localisation (pre-specified):** for each CAMELYON16 test slide with a metastasis, a tile-level AUC of the contributions against the annotation, where a tile counts as tumour if ≥ 50% of it lies inside a tumour polygon. Reported as median and IQR.
3. **Deletion test (pre-specified):** on true-positive test slides, remove the top 1, 5 and 20 tiles and the top 1% and 5% of tiles, and record the drop in the score. Compare with removing the same number of random tiles (mean of 100 draws).
4. **Galleries and error review:**
   - The 8 highest-contributing tiles at full resolution for each test slide.
   - Every false negative and false positive at the triage threshold, sorted into failure categories defined a priori (e.g. germinal centre, sinus histiocytes, capsule or fat, artefact, very small deposit) or "other".
   - Category frequencies are reported. The reviewer is a physician, not a pathologist, and the report says so.
5. **Morphology clusters (descriptive):** k-means (k = 8) on Phikon-v2 vectors of the top 1% contributing tiles of the CAMELYON16 test slides, with 6 example tiles per cluster.

## 7. Outputs

- `docs/SAP.md` and its OpenTimestamps proof.
- `README.md` as the report:
  - intended use and data
  - methods and results with CIs
  - figures: ROC curves, calibration plots, forest plots for adaptation and arms, explainability
  - limitations and the deviations table
  - a short model card
- `docs/tripod-ai-checklist.md`: each item with where the report addresses it.
- `release/`: the Hugging Face model package for model M. Uploaded only on explicit go-ahead with the owner's token.
- `demo/`: the Gradio app. Deployed only on explicit go-ahead, to a new Space; the owner's existing Space is not touched.

## 8. Testing

Development is test-first.

- **Facts:**
  - manifest counts
  - split invariants: no patient in two sets, stratification holds, same seed → same split
  - every tile is 112 µm on every scanner
  - known-issue slides are handled
- **Properties:**
  - contributions sum exactly to the logit
  - the mean-pool model equals ABMIL with uniform attention
  - AUC and calibration values match scikit-learn
  - the cluster bootstrap resamples patients
  - threshold selection on synthetic scores
- **The lock:** `evaluate` refuses sealed labels without a matching stamp-2 manifest.
- **End to end on `tumor_108`** (already downloaded, MD5 verified):
  - tile count and shapes
  - fp16 vs fp32 agreement
  - Phikon-v2 output against the reference `transformers` implementation
  - real Phikon-v2 throughput (the benchmark used random-weight timm models)
- **Lint:** `ruff`.

## 9. Timeline (evenings, extraction running in the background)

1. Repo, environment, `manifest` / `fetch` / `tissue` / `extract` with tests, and the smoke test on `tumor_108`. **CAMELYON16 extraction starts** (~29 h).
2. The owner writes the SAP. Then `split`, the data checks and **stamp 1**.
3. `mil` with CV on CAMELYON16. **CAMELYON17 extraction** (~24 h).
4. `adapt`, freezing all arms, **stamp 2**, `evaluate`.
5. `explain`, including the error review.
6. `report`, `package` and `demo`; review; release only on go-ahead.

## 10. Out of scope

- Lesion-level FROC (CAMELYON16 task 2): our model decides per slide.
- CAMELYON17's official measure, the quadratic weighted κ on five-level pN staging: it needs ITC/micro/macro per node, and our model is binary. Named as a limitation.
- H-optimus-0 and other encoders.
- A tile-level CNN trained end to end.
- Hyperparameter search, multiple seeds, and live whole-slide inference online.

## 11. Risks and open items

| Item | Handling |
|---|---|
| Tile counts ±50%, so the run time scales with them | The smoke test plus the first 20 slides give real numbers. The plan is re-estimated then. |
| Real Phikon-v2 speed may differ from the random-weight timm benchmark | Measured in the smoke test. If it is much slower, raise it with the owner before the long run. |
| Macenko cost on the CPU was not measured | Measured in the smoke test. Per-slide matrix estimation keeps the per-tile cost to a matrix product. |
| CAMELYON16 has no patient IDs | Slides are treated as independent patients, and this is named as a limitation. |
| Hospital-index mapping not documented | Check 3 in §4.5. Analyses that need it are not run until it is settled. |
| Tellez HED-light parameters and citation | Verified against the paper before the SAP is stamped. |
| Release licence for our weights | The owner decides before release. The Phikon-v2 non-commercial licence applies to users regardless. |
| Hugging Face token and coordination with the session that manages the owner's existing Space | Settled with the owner at release time. |
| Shared CI machine | Extraction is resumable and can be stopped at any moment; ~4 CPU reader processes. |
