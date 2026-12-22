# Statistical analysis plan: slide-level detection of lymph-node metastases, developed on CAMELYON16 and validated on CAMELYON17

## 1. Administrative information

| | |
|---|---|
| Title | Slide-level detection of breast-cancer metastases in sentinel lymph-node sections: a weakly supervised model developed on CAMELYON16, adapted and validated in the CAMELYON17 hospitals |
| SAP version | 1.0, 2026-12-22; approved by the author on 2026-12-22, before stamp 1 |
| Design | `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md` (the spec). This SAP fixes its §5 and §6 in detail. Where the two differ, this SAP holds. |
| Registration | Not registered in a trial registry. The SAP is time-stamped instead (*Stamps*, below). |
| Author | Stefan Kolling, who wrote the plan, decided every choice in it and is responsible for its content. |
| Statistician | No independent statistician reviewed this plan. |
| AI assistance | The plan was drafted with the help of an AI model (Claude, Anthropic). The model proposed wording and options and checked the cited facts against their sources. The author decided every choice: the decision log (Appendix A) records each one, with its reason. |

**Revision history.** Version 1.0 is the first. Any later change is a new version with its date, reason and the stamp it
follows, and it also goes into the deviations table (§4.4).

**Stamps.** Two OpenTimestamps stamps fix what was decided before what was seen:

- **Stamp 1**, before any model is trained, covers:
  - this SAP and the spec;
  - the CAMELYON17 split (`docs/data/c17_split.csv`);
  - the data-validation report (`docs/data-validation.md`);
  - the owner's data decisions (`docs/data/hospital-mapping.csv`, `docs/data/c17_duplicates.csv`, and the
    tinted-glass decision in `docs/notes/tissue-mask.md`);
  - the git commit, which fixes every line of code at that point.
- **Stamp 2**, after training and adaptation and before any sealed label is opened, covers:
  - every frozen model;
  - the evaluation code.

  The evaluation refuses to read the sealed labels unless the stamp-2 manifest matches the models.

**What the author and the AI assistant have seen at stamp 1** (the assistant ran the checks and viewed their images; the author saw those shown at each checkpoint):
- **Aggregate class counts**, and nothing finer:
  - CAMELYON16 test: 49 positive and 80 negative slides;
  - CAMELYON17: the counts per hospital and role in §3.2.
- **No slide-level label** of a CAMELYON16 test slide or a CAMELYON17 held-out slide.
- **No CAMELYON17 annotation** and no CAMELYON16 test annotation. Neither has been downloaded.
- **No trained model.**
- **Low-resolution images, without labels:** about 15 µm per pixel, for the data checks. These were:
  - the closest slide pairs of the duplicate check;
  - the CAMELYON17 contact sheets and the slides flagged by the glass check;
  - `test_116` beside the training slide of the same case, without the training slide's name (§3.2).

  At that scale a node's outline and fat are visible. A large metastasis can sometimes be seen; small ones cannot.
  No image was examined for tumour.
- **Training slide names beside test slides, before the rule against it:**
  - Early runs of the duplicate check printed six pairs of a CAMELYON16 test slide and a training slide, covering
    5 test slides.
  - The coarse stage had flagged them. The fine stage scored all six far below the threshold, so each pair is
    different tissue, and the training slide's class says nothing about the test slide.
  - None of them is `test_116`.
  - Since 2026-12-22 the check shows the training side of such a pair as `c16-train`.

The CAMELYON16 training labels and tumour annotations have been used, for the tissue-mask check (§5.3).

## 2. Introduction

### 2.1 Background and rationale

Pathologists examine sentinel lymph nodes of breast-cancer patients for metastases. It is slow work, and small deposits
are easy to miss. The CAMELYON16 challenge showed that deep-learning algorithms can match or beat pathologists on this
task. The best algorithms reached a slide-level AUC of 0.994, against 0.884 for the best of 11 pathologists reading
under routine time pressure (Ehteshami Bejnordi et al., JAMA 2017).

Two questions remain open for a model trained on one or two hospitals:
- Does it keep its accuracy in hospitals it has never seen, with other staining and other scanners?
- If not, what does it take to adapt it?

CAMELYON17 adds five Dutch hospitals, with 20 patients each and 5 lymph nodes per patient. It answers both questions on public data.

This study trains a weakly supervised attention model (gated attention-based multiple-instance learning, ABMIL; Ilse et
al. 2018). It works on frozen features from a public pathology foundation model (Phikon-v2; Filiot et al. 2024) and
needs only slide-level labels.

The model is not a clinical tool. Its intended use is the one it is tested for: **triage at 95 % sensitivity**. The
model would mark the slides a pathologist must read first, and it should miss few metastases.

### 2.2 Objectives

- **H1, primary.** Model M (§6.1) discriminates metastatic from negative slides on the CAMELYON16 test set with a
  slide-level AUC whose 95 % confidence interval lies above **0.884**, the AUC of the best pathologist under time
  pressure.
- **H2, key secondary, tested only if H1 is met.** The unadapted model M keeps its discrimination in the three
  CAMELYON17 hospitals that contributed nothing to CAMELYON16. The criterion: the slide-level AUC on their held-out
  patients has a 95 % confidence interval above **0.810**, the mean AUC of the 11 pathologists.
- **Descriptive objectives (exploratory):**
  - sensitivity and specificity at the operating points;
  - calibration;
  - patient-level performance;
  - results per hospital;
  - the effect of recalibration and fine-tuning;
  - the comparison of the five model arms;
  - performance on micro- and macrometastases;
  - whether the model's explanations point at the tumour.

Both anchors were measured on the CAMELYON16 test set, so the H2 anchor is a benchmark for the new hospitals, not a
measurement in them.

## 3. Study methods

### 3.1 Design

This is a retrospective study of diagnostic accuracy. A frozen model is tested on public, previously collected
slides. The unit of analysis is the slide, one lymph-node section. At patient level the unit is the patient, who has 5
nodes in CAMELYON17. There is no randomisation, no follow-up and no interim analysis (Gamble items 10, 13 and 15 do
not apply).

### 3.2 Data and analysis sets

All slides come from the CAMELYON open-data bucket (CC0; Litjens et al., GigaScience 2018).

| Set | Use | Patients | Slides | Class counts |
|---|---|---|---|---|
| **C16-train** | development: training, cross-validation, the thresholds | not released (see below) | 270 | 159 normal, 111 tumour |
| **C16-test** | H1, and the descriptive endpoints | not released (see below) | 129 | 80 negative, 49 positive (27 micro, 22 macro) |
| **C17-adapt** | adaptation only, never evaluated | 25 (5 per hospital) | 125 | 85 negative, 6 ITC, 17 micro, 17 macro |
| **C17-held** | the CAMELYON17 evaluation | 75 (15 per hospital) | 375 | 233 negative, 30 ITC, 42 micro, 70 macro; 49 patients node-positive |
| **C17-H2** | H2: the part of C17-held from the three new hospitals (centres 1, 3, 4) | 45 | 225 | 72 positive, 153 negative (ITC counted negative) |

- **Excluded:** no CAMELYON17 patient. The near-duplicate check found no candidate (§5.5).
- **Known issues in CAMELYON16:** `test_049` was removed as a duplicate and `normal_86` was renamed `tumor_111`, so
  there are 129 test slides. The manifest checks both.
- **Patients in CAMELYON16:** the dataset releases no patient IDs. However, the scanner metadata of 398 of 399 slides
  keeps the original file name, which begins with the pathology case number (`cm qc-cases`; no number is written
  anywhere).
  - No case occurs twice within the training slides or within the test slides. So the cross-validation folds need no
    grouping by patient.
  - One case occurs in both: test slide **test_116** shares its case with one training slide.
  - The two images are different sections, another node or block of the same patient, not a re-scan. Their fine
    registration score is 0.076, and seen side by side they show different tissue.
  - test_116 stays in the main analysis. The clinical anchors and the published benchmark use all 129 test slides,
    and a slide is excluded only for a technical failure (§5.6).
  - H1 is also recomputed without it (§7.4, 6).
  - The training slide's name is not given, because its class would hint at test_116's label.
- **Patients across CAMELYON16 and CAMELYON17:** CAMELYON17 slides carry no case number. Radboud and Utrecht
  contributed to both challenges, so a patient in both cannot be ruled out. The duplicate check (§5.5) rules out
  copies of the same section, not other sections of the same patient. This is a stated limit.
- **Hospitals (centre index → hospital), the owner's decision of 2026-12-22** (`docs/data/hospital-mapping.csv`):

| Centre | Hospital | In CAMELYON16 | Evidence |
|---|---|---|---|
| 0 | Radboud UMC | yes | the README order; RUMC's 3DHistech scanner, 0.243 µm/px |
| 1 | CWZ Nijmegen | no | the README order; scanned on RUMC's scanner |
| 2 | UMC Utrecht | yes | Hamamatsu, 0.226 µm/px, as CAMELYON16's Utrecht slides |
| 3 | Rijnstate Arnhem | no | the README order; scanned on RUMC's scanner |
| 4 | LabPON Hengelo | no | Philips, 0.25 µm/px, LabPON's scanner (Litjens 2018) |

The scanner metadata pins centres 2 and 4. Centres 0, 1 and 3 all carry RUMC's scanner, because RUMC scanned the CWZ
and Rijnstate slides too (Litjens 2018), so metadata cannot tell them apart. Their assignment follows the order in the
dataset's README, which is right at both positions that can be checked. No source states the mapping outright. It is
therefore a stated assumption, with a sensitivity analysis (§7.4).

What H2 tests follows from this. For centres 1 and 3, the hospital is new (tissue handling, staining) but the
scanner is not. For centre 4, both are new.

### 3.3 The CAMELYON17 split

CAMELYON17 is split by patient, never by slide. In each hospital, 5 patients go to adaptation and 15 are held out,
stratified by node status (positive means pN1mi or worse). Within a hospital, the adaptation places are shared between
the positive and negative patients in proportion to their numbers, with the largest-remainder rule. Patients are then
drawn at random within each stratum.

- **Seed:** 2017 (`config.SPLIT_SEED`).
- **Drawn once:** on 2026-12-22, by `cm split` at commit d53a003. The code refuses to write a different split over
  it.
- **The file:** `docs/data/c17_split.csv` holds roles only, with no label in it.
- **Who reads the labels:** before stamp 2, only `split.py` reads the CAMELYON17 labels slide by slide. The
  manifest check reads them as well, but only to compare class totals with the published counts.

### 3.4 Sample size and precision

The datasets are fixed, so there is no sample-size calculation. The expected precision is given instead: the 95 %
half-width of an AUC of 0.95 (Hanley & McNeil 1982), for planning only.

| Set | Positive / negative slides | Half-width |
|---|---|---|
| C16-test | 49 / 80 | ±0.044 |
| C17-H2, pooled | 72 / 153 | ±0.036 |
| C17-held, all hospitals | 112 / 263 | ±0.029 |
| One new hospital (centre 1, 3 or 4) | 21–27 / 48–54 | ±0.059 to ±0.067 |

Hanley–McNeil treats slides as independent. The CAMELYON17 intervals resample patients (§4.1), so they will be wider.
Under these assumptions, H1 is met if the true AUC is about 0.94 or more, and H2 if it is about 0.87 or more. The patient bootstrap raises both a little.
Generated: `docs/data-validation.md` §8.

### 3.5 Framework

Each hypothesis compares one model against a fixed benchmark, a clinical anchor: it is a superiority test against a
constant. No model is compared with another model in a hypothesis test. The arm comparisons are descriptive (§7.3).

### 3.6 Timing

- **Before stamp 1:** feature extraction, the data checks and this plan.
- **Between stamps 1 and 2:**
  - training and cross-validation on C16-train;
  - the thresholds;
  - adaptation on C17-adapt;
  - freezing all models.
- **After stamp 2:** the evaluation is a single run, at a single time.

## 4. Statistical principles

### 4.1 Confidence intervals and P values

- **Confidence level:** every interval is a two-sided 95 % interval.
- **The bootstrap:** percentile, with 10,000 resamples.
  - C16-test: slides are resampled within each class, so every resample has 49 positive and 80 negative slides.
  - CAMELYON17: whole patients are resampled, with all 5 nodes together, within each hospital. One patient's nodes
    are correlated, and this keeps each hospital's share fixed.
- **Paired comparisons:** one set of resample indices is drawn per analysis set, with seed 1. Every model compared on
  that set uses it, so differences between models are paired.
- **Undefined statistics:** a resample in which a statistic is undefined (for example a hospital resample with no
  positive slide) is left out of that statistic's interval, and the number left out is reported. If more than 1 % of
  resamples are left out, the interval is flagged.
- **P values:** none are reported. The hypotheses are decided by the confidence bounds.

### 4.2 Multiplicity

H1 and H2 form a fixed sequence:
- **H1:** met if the lower bound of its two-sided 95 % interval is above 0.884, a one-sided test at α = 0.025.
- **H2:** tested only if H1 is met, and decided the same way against 0.810.

The fixed sequence keeps the chance of a false claim at 0.025 overall, without a correction. Every other result is
descriptive: it has a 95 % interval without adjustment and is labelled exploratory.

### 4.3 Analysis sets and the order of analyses

The analysis sets are those of §3.2. The analyses below use the slides as they are, with one exception: a slide whose
processing fails for a technical reason (§7.6).

### 4.4 Protocol deviations

Every departure from this plan after stamp 1 goes into a dated deviations table in the report, with its reason and
its consequence.

The changes made before stamp 1 are part of the plan and are listed here, so they are visible. Each was decided before
any model or held-out label existed:
- range reads instead of whole downloads;
- CLAM's tissue mask instead of Otsu;
- a registration score instead of perceptual hashes for the duplicate check;
- glass measured without black padding.

## 5. Data and preprocessing

### 5.1 Tiles and encoders

- **Tiles:** each tile covers 112 × 112 µm of tissue at 0.5 µm/px (224 px) on every scanner, so every hospital's
  tiles cover the same area. A tile is kept if at least 25 % of it is tissue.
- **Phikon-v2** (ViT-L/16, Owkin; Hugging Face `owkin/phikon-v2`, revision `2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd`):
  its summary token, 1,024 numbers per tile. Its pretraining data are published and contain no CAMELYON slide.
- **ResNet-50** (ImageNet, torchvision): cut after block 3 and average-pooled, 1,024 numbers per tile, as in CLAM (Lu
  et al. 2021). It is used only in arm B-r50.
- **Precision:** features are computed in fp16 and checked against fp32 (cosine above 0.999).

### 5.2 Stain handling (three arms)

- **Raw:** the tiles as scanned.
- **Macenko:**
  - The stain matrix is estimated once per slide from 64 of its tissue tiles, then applied to every tile of the slide.
  - The method follows Macenko et al. 2009: optical-density threshold 0.15, angle percentiles 1 and 99.
  - The reference stain matrix and maximum concentrations are the common defaults, `stain.MACENKO_HE_REF` and
    `MACENKO_MAXC_REF`.
  - It needs only the slide itself, so it can be used in deployment.
- **HED augmentation, CAMELYON16 training slides only:**
  - Each slide has 4 augmented views. Each view draws one perturbation for the whole slide: in scikit-image's HED
    stain space, `s' = α·s + β`, with α ~ U(0.95, 1.05) and β ~ U(−0.05, 0.05) per channel.
  - This is Tellez et al.'s "HED-light" (MedIA 2019), checked against its authors' reference code
    (`docs/notes/hed-augmentation.md`).
  - Augmentation is used in training only. Inference uses raw features, or Macenko features for arm A-mac.

### 5.3 Tissue mask and tinted glass

- **The mask:** CLAM's saturation threshold, `MASK_METHOD = clam_sat8_med7_min64_fill_16um`. A pixel is tissue above
  8/255 saturation, after a median filter of 7 px at 16 µm/px. Holes are filled, and specks under 64 px are removed.
- **Why:** Otsu's threshold, the spec's first choice, missed pale infiltrating tumour (`docs/notes/tissue-mask.md`).
- **The check (a gate):** every annotated lesion of the 111 CAMELYON16 training tumour slides must be touched by a kept
  tile. Result: 2,171 lesions, none missed.
- **Agreement with the official tissue masks:** reported descriptively.
- **Tinted glass, the owner's decision of 2026-12-22:** no guard. CAMELYON17 uses the CAMELYON16 mask unchanged.
  - No CAMELYON17 slide is on tinted glass. The glass level of a slide is the most common saturation of its slide
    pixels, leaving out the black of absent tiles. On every CAMELYON17 slide it lies below the mask threshold of
    8/255 = 0.031.
  - The one CAMELYON16 slide on tinted glass, test_116, is kept as extracted.
  - Reasons: `docs/notes/tissue-mask.md`, *CAMELYON17: the tinted-glass decision*.
- **The contact sheets:** all 500 CAMELYON17 slides with their masks (`cm qc-contact --set c17`, 5 pages) were
  skimmed once on 2026-12-22, before stamp 1. CAMELYON16 has the same sheet.
  - On every slide the mask covers the lymph nodes and the fat around them. No node was seen outside it.
  - Some non-tissue marks are also taken as tissue and add background tiles: the star-shaped corner marks of centre
    1's slides, faint horizontal scan stripes on some centre-2 slides, and the scan or cover-glass edge on some
    slides of centres 0 and 3.
  - These are the known limits of a saturation mask (`docs/notes/tissue-mask.md`, *Known limits*). They are not
    corrected, because changing the mask now would make CAMELYON17's mask differ from CAMELYON16's.
- **One mask for all files:** every feature file records its mask method. Every analysis reads only files with
  `MASK_METHOD`, through `features.feature_files`.

### 5.4 The hospital mapping

See §3.2.

### 5.5 Near-duplicates between CAMELYON16 and CAMELYON17

- **Why:** a CAMELYON17 slide could be a re-scan of a CAMELYON16 slide. In C17-held it would test the model on a
  slide it trained on.
- **The rule, fixed before the check ran:** every pair of slides across both sets, other than two nodes of the same
  CAMELYON17 patient, is compared in two stages.
  - **Coarse score (a gate):** the maximum normalised cross-correlation, over shifts and the 8 rotations and flips, of
    a stain-density image at 256 µm/px. Pairs scoring 0.70 or more go on, and so do each CAMELYON17 slide's 3 best
    matches in each dataset.
  - **Fine score (decides):** the same score at 64 µm/px, after a band-pass that keeps tissue structure but not the
    outline of the section.
  - **Threshold:** pairs at a fine score of 0.35 or more are candidates. The owner judges each candidate by eye.
  - **Exclusion:** a held-out patient with a confirmed duplicate is excluded and reported.
- **Why the threshold is 0.35:**
  - A slide against an altered copy of itself scores 0.44–0.99, median 0.92. The copy was rotated or flipped, rescaled
    by 1 %, recoloured by 15 % and JPEG-compressed.
  - A real slide rendered from two pyramid levels and rotated scores 0.975.
- **Result:** 402,651 pairs; 4,596 re-scored at the fine stage. The highest fine score between two different slides was
  0.238. There was no candidate, so no patient is excluded (`docs/data/c17_duplicates.csv`, the owner's decision of
  2026-12-22).
- **Each CAMELYON16 test slide:** its 3 best CAMELYON16 training matches are also re-scored at the fine stage,
  because a test slide copied in training would bias H1.
- **A pair of two CAMELYON17 patients:** a confirmed duplicate excludes whichever of them is held out.
- **Scope:** the check finds copies and re-scans of the same section. It does not find other sections of the same
  patient (§3.2).
- **Blind spot:** near-empty slides, which carry too little tissue to register. This is stated as a limit.

### 5.6 Exclusions

A slide is excluded only for a technical failure: an unreadable file, or no tissue found. A slide is never excluded
for how it looks or how it scored. At stamp 1, the CAMELYON16 extraction has no failures (399 of 399), and neither has
the CAMELYON17 probe (500 of 500). The CAMELYON17 extraction follows.

## 6. Model development (fixed before training)

### 6.1 The arms

| Arm | Encoder | Aggregation | Stain handling | Role |
|---|---|---|---|---|
| **M** | Phikon-v2 | gated ABMIL | HED augmentation | main model; tested in H1 and H2; the released model |
| A-raw | Phikon-v2 | gated ABMIL | none | the effect of augmentation (against M) |
| A-mac | Phikon-v2 | gated ABMIL | Macenko | normalisation against no handling (A-raw) and against augmentation (M) |
| B-mean | Phikon-v2 | mean pooling | HED augmentation | the effect of attention (against M) |
| B-r50 | ResNet-50 | gated ABMIL | none | the effect of the encoder (against A-raw) |

M is fixed as the main and released model now, so the released model is not the best arm picked after the results.

### 6.2 The model

- **Gated ABMIL** (Ilse et al. 2018), with CLAM's "small" sizes:
  - linear 1,024 → 512, ReLU, dropout 0.25;
  - gated attention: tanh and sigmoid branches of 256 multiplied, then one weight per tile, with a softmax over the
    slide's tiles;
  - the attention-weighted sum, then a linear layer, gives the slide logit.
- **Exact explanation:** the last layer is linear, so the slide logit splits exactly into per-tile contributions
  (§7.7).
- **Mean pooling:** the same network, with the average in place of the attention weights.
- **No instance loss:** CLAM's instance-clustering loss is not used. The model stays textbook ABMIL, and its
  explanation stays exact.

### 6.3 Training: fixed values, no tuning

These are the values of CLAM's own CAMELYON16 command (its README, `mahmoodlab/CLAM`, checked 2026-12-22), the owner's
decision D1:

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate 2 × 10⁻⁴, weight decay 1 × 10⁻⁵, no learning-rate schedule |
| Loss | binary cross-entropy on the slide logit, one slide per step |
| Epochs | at most 200 |
| Early stopping | on validation loss. It stops after 20 epochs without improvement, but never before epoch 50. The weights kept are those with the lowest validation loss. |
| Dropout | 0.25 |
| Sampling | plain, with no class balancing |
| Augmented arms | in each epoch, one of the 5 versions of every slide (raw and the 4 HED views) is drawn |

Two departures from CLAM's command, decided now:
1. **No class-balanced sampling** (CLAM's `--weighted_sample`). C16-train is 41 % tumour, so the imbalance is mild.
   Balanced sampling would teach the model a 50 % prior and push its probabilities up, and calibration is one of the
   endpoints. No other class-imbalance method is used (TRIPOD+AI item 13).
2. **No instance loss** (§6.2).

### 6.4 Cross-validation and the ensemble

- **Outer folds:** 5, stratified by label and hospital, on C16-train. Each slide's out-of-fold score comes from the
  fold model that never saw it.
- **Inner split:** inside each training fold, 15 % of the slides, stratified by label, are held out for early
  stopping.
- **The final model** of each arm: the 5 fold models together, with their logits averaged. The probability is the
  sigmoid of the averaged logit.

### 6.5 Thresholds (the owner's decision D4)

Both operating points are set on the out-of-fold probabilities of C16-train. A score at or above a threshold counts
as positive.

- **Triage (the intended use):**
  - **Rule:** the highest threshold at which at least 95 % of the 111 tumour slides are positive, so at least 106 are
    detected.
- **Flagging (secondary):**
  - **Rule:** the lowest threshold at which at least 95 % of the 159 normal slides are negative.
- **Single fold models:** the thresholds come from single fold models but are applied to the ensemble. The report
  therefore also gives the sensitivity and specificity of each fold model at the triage threshold, on its own
  out-of-fold slides.

### 6.6 Adaptation to CAMELYON17 (every arm, same recipe)

1. **Unadapted:** the CAMELYON16 model and thresholds, as they are.
2. **Recalibrated:**
   - A logistic regression of the slide label on the model's logit, with an intercept and a slope, fitted on the 125
     C17-adapt slides, pooled across hospitals.
   - The triage and flagging thresholds are re-derived on the same slides. There are 34 positive adaptation slides, so
     the triage rule then allows at most 1 missed.
   - Recalibration moves probabilities and thresholds. It cannot change the AUC.
3. **Fine-tuned and recalibrated:**
   - Each fold model is trained for 10 more epochs on the C17-adapt slides, at half the learning rate (1 × 10⁻⁴),
     with no early stopping. It uses raw features, or Macenko features for A-mac.
   - Step 2 then follows on the fine-tuned ensemble.

The same 125 slides fit both the fine-tuning and the recalibration. This is a stated limit: the adaptation set is
small, and nothing of C17-held is used for it.

### 6.7 Seeds and reproducibility (D15)

- **The master seed is 1, CLAM's default.** It fixes the fold assignment, the inner split, the weight initialisation,
  the order of slides, the draw of augmented views, the bootstrap and the random baselines of §7.7.
- **Non-determinism:** Apple's GPU backend (MPS) is not bit-for-bit deterministic, so a rerun with the same seed can
  differ slightly.
- **Recorded:** the package versions (`uv.lock`), the git commit and the seeds are recorded in stamp 2.
- **One seed only:** multiple seeds are out of scope (spec §10). The intervals do not include seed-to-seed variation,
  and the report says so.

## 7. Analysis

### 7.1 Outcome definitions

| Outcome | Positive | Negative |
|---|---|---|
| Slide (main analysis) | micro- or macrometastasis | no tumour, or isolated tumour cells (ITC) only |
| Slide (sensitivity analysis, CAMELYON17 only) | ITC, micro or macro | no tumour |
| Patient (CAMELYON17) | pN1mi or worse: at least one node with micro- or macrometastasis | pN0 or pN0(i+) |

- **Why ITC counts as negative:** TNM stages a node with ITC only as pN0(i+), which is node-negative. CAMELYON16 has
  no ITC class. Leaving ITC slides out would bias the spectrum.
- **The reference standard:** the challenges' own labels, set by pathologists (Litjens 2018). The author has not seen them for the evaluated sets, and the code keeps them sealed until
  stamp 2.
- **Scores:**
  - slide: the probability of the final ensemble;
  - patient: the highest of the patient's 5 node scores (D6). A patient is flagged if any node is above the slide
    threshold, which is how the tool would be used.

### 7.2 Primary and key secondary analyses

- **H1:**
  - **Measure:** the slide-level AUC of the unadapted model M on C16-test.
  - **Interval:** stratified percentile bootstrap (§4.1).
  - **Decision:** met if the lower bound is above 0.884.
- **H2, only if H1 is met:**
  - **Measure:** the slide-level AUC of the unadapted model M on C17-H2 (centres 1, 3 and 4; 45 patients, 225 slides).
  - **Interval:** patient bootstrap within hospital.
  - **Decision:** met if the lower bound is above 0.810.

### 7.3 Descriptive endpoints (exploratory, 95 % intervals, no adjustment)

All are for model M unless stated otherwise, and on C16-test and C17-held (all hospitals, C17-H2, and each hospital).

1. **Operating points:** sensitivity and specificity at the triage and flagging thresholds.
2. **Calibration (D5):**
   - the calibration intercept with the slope fixed at 1, where 0 is ideal;
   - the calibration slope, where 1 is ideal;
   - the Brier score;
   - a loess-smoothed calibration curve with a 95 % band (Van Calster et al. 2019).

   No binned expected calibration error is reported, because its value depends on the bin choice.
3. **Patient level (CAMELYON17):** AUC, and sensitivity and specificity at the triage threshold (§7.1).
4. **Per hospital:**
   - AUC, sensitivity and specificity for each CAMELYON17 hospital (15 held-out patients each);
   - the same on C16-test for Radboud and Utrecht separately.
5. **Adaptation (D12):** the paired differences unadapted → recalibrated → fine-tuned and recalibrated, for:
   - AUC;
   - sensitivity and specificity at the triage threshold;
   - the calibration intercept and slope;
   - the Brier score.

   They are measured on C17-held (all hospitals) and C17-H2, for model M. The other arms are in an appendix table.
6. **Arms (D11):** paired AUC differences, unadapted, on C16-test and on C17-H2:
   - M − A-raw: augmentation;
   - A-mac − A-raw: normalisation;
   - A-mac − M: normalisation against augmentation;
   - M − B-mean: attention;
   - A-raw − B-r50: the encoder.

   Each arm's own AUC is reported too.
7. **Tumour size:** sensitivity at the triage threshold for micro- and for macrometastases.
   - C16-test: 27 and 22 slides.
   - C17-held: 42 and 70 slides.
8. **Explainability:** §7.7.

### 7.4 Sensitivity analyses

1. **ITC positive:** ITC counted as positive, for CAMELYON17 slides, and patients with pN0(i+) counted positive.
2. **Per-hospital recalibration:** recalibration fitted per hospital on its 25 adaptation slides, in place of the pooled
   fit. A hospital whose fit does not converge, for example because of complete separation, keeps the pooled fit, and
   this is reported. Some hospitals have only 3 positive adaptation slides, so these fits are unstable, and the report
   says so.
3. **DeLong:**
   - H1 is also given with DeLong's interval (DeLong et al. 1988).
   - DeLong assumes independent slides. For H2 a slide-level bootstrap, which ignores patients, is given beside the
     patient bootstrap instead, to show what the clustering changes.
4. **Worst case:** technically failed slides count as misclassified (§7.6).
5. **The hospital mapping:** H2 recomputed with the two other hospital assignments the scanner evidence allows. If
   Radboud is centre 1, the new hospitals are centres 0, 3 and 4. If Radboud is centre 3, they are centres 0, 1 and 4.
   The decision on H2 stays with the main analysis.
6. **test_116:** H1 recomputed without test_116. It shares a pathology case with a training slide (§3.2), and it is
   the one test slide on tinted glass, whose tissue mask covers the whole image (§5.3). The decision on H1 stays with
   the main analysis.

### 7.5 Checking assumptions

- **The bootstrap:** it needs no distributional assumption. The number of resamples left out is reported (§4.1).
- **Logistic recalibration:** it assumes a linear relation on the logit scale. The calibration curves show whether
  that holds.

### 7.6 Missing data

- **What can be missing:** labels are complete in both challenges. Data can be missing only through a technically
  failed slide (§5.6).
- **Main analysis:** failed slides are excluded and counted.
- **Worst-case analysis:** a failed positive slide counts as missed and a failed negative slide as flagged. For the
  AUC, a failed positive slide gets the lowest score and a failed negative slide the highest.
- **A failed CAMELYON17 slide:** its patient keeps their other nodes for the patient-level score. The worst case
  applies there too.

### 7.7 Explainability (spec §6; D13)

- **Contribution maps:**
  - **Definition:** the contribution of tile *i* is its attention weight × (output weights · the tile's hidden vector).
    The contributions sum to the slide logit, also for the logit-averaged ensemble.
  - **Display:** maps are drawn in red for tumour and blue against.
- **Localisation (pre-specified):** for each C16-test slide with a metastasis, the tile-level AUC of the ensemble's
  contributions against the tumour annotation.
  - **Tumour tile:** a tile counts as tumour if at least 50 % of its area lies inside tumour polygons and outside
    exclusion polygons.
  - **Excluded tiles:** a tile at least 50 % inside an exclusion polygon is left out.
  - **Reporting:** the median and interquartile range over slides.
  - **When:** the CAMELYON16 test annotations are downloaded only after stamp 2.
  - **Incomplete annotations:** a test slide that the dataset's notes list as not exhaustively annotated is reported
    separately.
- **Deletion test (pre-specified):**
  - **Slides:** the true-positive C16-test slides at the triage threshold.
  - **What is removed:** the top 1, 5 and 20 tiles, and the top 1 % and 5 % of tiles, by contribution.
  - **What is recorded:** the drop in the ensemble logit.
  - **Baseline:** the same number of random tiles, averaged over 100 draws with seed 1.
  - **Reporting:** the median drop for each, with the ratio to the random drop.
- **Galleries:** the 8 highest-contributing tiles of every C16-test slide, at full resolution.
- **Error review (D14):**
  - **Slides:** every false negative and false positive of model M at the triage threshold on C16-test.
  - **Categories, fixed now:** germinal centre; sinus histiocytes; capsule or fat; artefact (fold, blur, pen,
    bubble); very small deposit; other. Each case gets one category, judged from its thumbnail, its contribution map
    and its 8 top tiles.
  - **Reporting:** how often each category occurs.
  - **The reviewer:** the author, a physician but not a pathologist. The report says so.
- **Morphology clusters (descriptive):**
  - **Method:** k-means with k = 8 (10 starts, seed 1) on the Phikon-v2 vectors of the top 1 % contributing tiles of
    the C16-test slides.
  - **Display:** 6 example tiles per cluster.

An explanation is a claim, so the localisation and deletion tests check it like one (Ghassemi et al. 2021).

### 7.8 Software

- **Platform:** Python 3.12.16 on macOS 27.2.1 (Apple M5 Max, MPS).
- **Packages at stamp 1:**
  - PyTorch 2.16.0 and torchvision 0.29.2;
  - NumPy 2.5.5, SciPy 1.18.1 and scikit-image 0.26.0;
  - h5py 3.16.0;
  - OpenSlide 4.0.1 (openslide-python 1.4.7);
  - transformers 5.27.1;
  - opentimestamps-client 0.8.0.
- **Added for the analysis:** the packages for the analysis code (for example scikit-learn) are added before stamp 2,
  which records their versions through `uv.lock`.
- **Own code:** the bootstrap, DeLong and the thresholds are the project's own code, tested against scikit-learn and
  against synthetic data with known values (spec §8).

## 8. Reporting

**Tables and figures** (in `README.md`, built only from result files):
- the flow of slides and patients through the analysis sets, including any failures;
- the characteristics of each set: hospitals, scanners, class counts;
- the H1 and H2 results against their anchors;
- ROC curves;
- calibration curves before and after recalibration;
- forest plots of the adaptation steps, the arms and the hospitals;
- the operating-point tables;
- the explainability results;
- the deviations table;
- a model card.

**TRIPOD+AI (Collins et al. 2024).** The checklist goes in `docs/tripod-ai-checklist.md`, each item with where it is
answered. The items this plan fixes, and where they are answered:

| Item | Topic | Here |
|---|---|---|
| 5a–b, 6a–b | data, participants, centres | §3.2 |
| 7 | data preparation and quality checks | §5, `docs/data-validation.md` |
| 8a–c | outcome, its assessment, blinding | §7.1, §1 (*What the author and the AI assistant have seen*) |
| 9a–b | predictors (the tiles' features) | §5.1–5.2 |
| 10 | sample size | §3.4 |
| 11 | missing data | §7.6 |
| 12a–c | data use, model, hyperparameters, internal validation | §6 |
| 12d | heterogeneity across hospitals | §7.3 (4), §7.4 (5) |
| 12e | performance measures and plots | §7.2–7.3 |
| 12f | model updating | §6.6 |
| 13 | class imbalance | §6.3 |
| 14 | fairness | no demographic data are available, so this cannot be assessed, and the report says so; hospitals are the only groups |
| 15 | model output and thresholds | §6.5 |
| 16 | training against evaluation data | §3.2 |
| 18c–f | protocol, registration, data and code | this SAP and its stamps; the data are public; the code is released with the report |

**Gamble et al. items that do not apply:**
- 1b, registration: the plan is time-stamped instead;
- 6b, a senior statistician: there is none;
- 10, randomisation: there is none;
- 13, interim analyses: there are none;
- 19, adherence: there is no treatment;
- 21–24, screening, eligibility, recruitment and withdrawal: public datasets;
- 30, harms: there is no intervention.

## 9. References

1. Bándi P, Balkenhol M, van Ginneken B, van der Laak J, Litjens G. Resolution-agnostic tissue segmentation in
   whole-slide histopathology images with convolutional neural networks. PeerJ 2019;7:e8242.
2. Bándi P, Geessink O, Manson Q, et al. From detection of individual metastases to classification of lymph node
   status at the patient level: the CAMELYON17 challenge. IEEE Trans Med Imaging 2019;38(2):550–560.
3. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction
   models that use regression or machine learning methods. BMJ 2024;385:e078378.
4. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating
   characteristic curves: a nonparametric approach. Biometrics 1988;44(3):837–845.
5. Ehteshami Bejnordi B, Veta M, van Diest PJ, et al. Diagnostic assessment of deep learning algorithms for
   detection of lymph node metastases in women with breast cancer. JAMA 2017;318(22):2199–2210.
6. Filiot A, Jacob P, Mac Kain A, Saillard C. Phikon-v2, a large and public feature extractor for biomarker
   prediction. arXiv:2409.09173, 2024.
7. Gamble C, Krishan A, Stocken D, et al. Guidelines for the content of statistical analysis plans in clinical
   trials. JAMA 2017;318(23):2337–2343.
8. Ghassemi M, Oakden-Rayner L, Beam AL. The false hope of current approaches to explainable artificial
   intelligence in health care. Lancet Digit Health 2021;3(11):e745–e750.
9. Hanley JA, McNeil BJ. The meaning and use of the area under a receiver operating characteristic (ROC) curve.
   Radiology 1982;143(1):29–36.
10. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR 2016:770–778.
11. Ilse M, Tomczak JM, Welling M. Attention-based deep multiple instance learning. ICML 2018, PMLR 80:2127–2136.
12. Litjens G, Bándi P, Ehteshami Bejnordi B, et al. 1399 H&E-stained sentinel lymph node sections of breast cancer
    patients: the CAMELYON dataset. GigaScience 2018;7(6):giy065.
13. Lu MY, Williamson DFK, Chen TY, Chen RJ, Barbieri M, Mahmood F. Data-efficient and weakly supervised
    computational pathology on whole-slide images. Nat Biomed Eng 2021;5(6):555–570. Code: github.com/mahmoodlab/CLAM.
14. Macenko M, Niethammer M, Marron JS, et al. A method for normalizing histology slides for quantitative analysis.
    Proc IEEE ISBI 2009:1107–1110.
15. Tellez D, Litjens G, Bándi P, et al. Quantifying the effects of data augmentation and stain color normalization
    in convolutional neural networks for computational pathology. Med Image Anal 2019;58:101544.
16. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive
    analytics. BMC Med 2019;17:230.

## Appendix A. Decision log

The owner decided each choice on 2026-12-22. Choices D1 to D6 and D15 were answered one by one. For the rest,
including D17 and D18, which the final code review raised, the owner chose to take the recommendations as drafted
("keep going autonomously with your recommendations").

| # | Choice | Decision | Reason |
|---|---|---|---|
| D1 | Training values | CLAM's CAMELYON16 command: Adam, 2 × 10⁻⁴, weight decay 1 × 10⁻⁵, dropout 0.25, ≤ 200 epochs, early stopping (patience 20, not before epoch 50) | the authors' published recipe for this task; no tuning (spec decision 11) |
| D1b | Class balancing | none; plain sampling | the imbalance is mild (41 % tumour); balancing would distort the probabilities that calibration measures |
| D2 | Bootstrap | percentile, 10,000 resamples, seed 1; C16 stratified by class; C17 patients within hospital | simple and standard; respects the 5 nodes per patient |
| D3 | Decision rule | lower bound of the two-sided 95 % interval above the anchor; H1 → H2 in fixed sequence | conventional and conservative; one interval for reporting and deciding |
| D4 | Triage threshold | the highest threshold with ≥ 95 % out-of-fold sensitivity on C16-train, applied to the ensemble; flagging at 95 % specificity likewise | the pre-registered intended use (spec decision 5) |
| D5 | Calibration | intercept, slope, Brier score, loess curve; no binned ECE | Van Calster et al. 2019; ECE depends on the bin choice |
| D6 | Patient level | the maximum of 5 node scores; positive = pN1mi or worse | a patient is node-positive if any node is |
| D7 | Near-duplicates | two-stage registration score, candidates at fine score ≥ 0.35, judged by eye; none found | a perceptual hash, the spec's first choice, scored different slides alike on real data |
| D8 | H2 set | centres 1, 3, 4 (README order); a sensitivity analysis over the other two assignments | the metadata separate only centres 2 and 4 |
| D9 | Tinted glass | no guard; one mask for both datasets | no CAMELYON17 slide is tinted |
| D10 | Technical failures | excluded from the main analysis; misclassified in the worst case | the spec §5; no exclusion on appearance |
| D11 | Arm comparisons | five paired AUC differences, on C16-test and C17-H2, exploratory | each changes one thing only (spec decision 2) |
| D12 | Adaptation | unadapted → recalibrated → fine-tuned and recalibrated, paired differences | separates calibration drift from lost discrimination (spec decision 6) |
| D13 | Explainability | spec §6 with the details of §7.7 | an explanation is tested like a claim |
| D14 | Error-review categories | germinal centre, sinus histiocytes, capsule or fat, artefact, very small deposit, other | fixed before any error is seen |
| D15 | Seed | 1, CLAM's default; the split's 2017 as drawn | nothing to justify; written before training |
| D16 | AI assistance | stated in §1 | honesty |
| D17 | test_116 shares a case with a training slide | kept in the main analysis; H1 also without it (§7.4, 6) | the anchors use all 129 slides; exclusion only for technical failure; a different section, not a copy |
| D18 | CAMELYON16 test against training in the duplicate check | each test slide's 3 best training matches also re-scored at the fine stage | a copied test slide would bias H1; those pairs had only the coarse gate |

Details settled while drafting, within the decisions above:
- the bootstrap's handling of undefined resamples (§4.1);
- the per-hospital recalibration fallback (§7.4, 2);
- DeLong for H1 only, with a slide-level bootstrap beside H2 (§7.4, 3);
- the exclusion rule for localisation (§7.7);
- the deletion drop measured in logits (§7.7);
- the weights with the lowest validation loss kept (§6.3);
- no instance loss (§6.2).
