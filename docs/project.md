# The project, step by step

![Graphical abstract: data, model, the protected sequence of stamps, and the results](figures/graphical_abstract.png)

A deep-learning model that flags breast-cancer metastases in whole-slide images of sentinel lymph nodes. It was
developed on CAMELYON16 and validated in the five CAMELYON17 hospitals, three of which it had never seen. This page
walks through the project in the order it was done:
- what each step did and why it was designed that way;
- what came out of each step;
- where the evidence for each claim lives.

The short version is in the [README](../README.md); the full numbers are in [`results.md`](results.md).

- **Model:** [stefankolling/camelyon-mil](https://huggingface.co/stefankolling/camelyon-mil) (weights, model card,
  `inference.py`)
- **Demo:** [the Hugging Face Space](https://huggingface.co/spaces/stefankolling/camelyon-mil-demo) (browse the 129
  CAMELYON16 test slides, their scores, contribution maps and top tiles)
- **Plan:** [`SAP.md`](SAP.md), the statistical analysis plan, time-stamped before any training

> **Research only.** This model is not a medical device and was not built or validated for clinical use. The author is
> a physician, not a pathologist.

## Contents

1. [The question](#1-the-question)
2. [The design and its reasons](#2-the-design-and-its-reasons)
3. [Timeline](#3-timeline)
4. [The steps](#4-the-steps)
5. [Results](#5-results)
6. [What the results do not show](#6-what-the-results-do-not-show)
7. [What would come next](#7-what-would-come-next)
8. [How it was built](#8-how-it-was-built)

## 1. The question

In breast cancer, the sentinel lymph nodes decide the nodal stage, and so part of the treatment. Reading them is slow
and error-prone: a micrometastasis (0.2–2 mm) can hide in a section of several square centimetres. A model that sorts
the slides, so that a pathologist reads the likely positive ones first, is a plausible first clinical use. A model
that replaces the pathologist is not.

The project asks three questions, in this order:

1. **Discrimination.** Does a weakly supervised model, trained only on slide-level labels, rank slides at least as well
   as pathologists did on the same public test set?
2. **Transfer.** Does it keep that performance in hospitals that contributed nothing to its training, without any
   adaptation?
3. **Adaptation.** When a few local slides are available, what helps more: recalibrating the model's probabilities,
   or fine-tuning it?

The answers are judged against thresholds and analyses written down before any model was trained, and the
explanations of the model are tested like any other claim.

## 2. The design and its reasons

Every choice below was fixed in the design spec
([`2026-12-19-camelyon-mil-design.md`](superpowers/specs/2026-12-19-camelyon-mil-design.md)) or the SAP's decision log
(Appendix A of [`SAP.md`](SAP.md)) before training.

| Choice | Decision | Why | Not chosen |
|---|---|---|---|
| Tile encoder | **Phikon-v2**, frozen | Its pretraining data are published and include no CAMELYON slide, so the test sets cannot have leaked into it. About 204 tiles/s on the laptop. | H-optimus-0: undisclosed pretraining data, about 46 tiles/s. A model trained from scratch: 270 slides are too few. |
| Tiles | **112 µm** (224 px at 0.5 µm/px) on every scanner | Taking 224 px as stored would cover different tissue areas per scanner (0.226 to 0.243 µm/px in CAMELYON16 alone): a hidden bias exactly where hospitals are compared. | Native pixels. |
| Aggregation | **Gated attention MIL** (ABMIL), CLAM's settings | It needs only slide labels, and its linear head makes each tile's contribution to the slide logit exact. | Tile-level labels from the annotations: they exist only for CAMELYON16 tumour slides. |
| Tuning | **None**: CLAM's published CAMELYON16 recipe | Every tuned value is a researcher degree of freedom. Fixed defaults are easier to defend. | A hyperparameter search. |
| Colour | **HED augmentation for the main model M**; raw and Macenko-normalised features as comparison arms | Augmentation is standard and makes the released model more robust. Macenko needs only the slide itself, so it is deployable too. The arms ask which handles stain shift better. | Normalisation to a reference slide from the target site. |
| Comparisons | Two baselines: **mean pooling** of the same features, and **ImageNet ResNet-50** features under the same attention | Each comparison changes one thing only: the aggregation, or the encoder. | |
| Endpoint | **Slide-level AUC** on CAMELYON16 test (H1); then, in fixed sequence, in the **3 CAMELYON17 hospitals new to the model**, unadapted (H2) | Comparable with the literature. H2 asks the clinical question: does it work elsewhere? | Lesion-level FROC: it needs lesion annotations, which CAMELYON17 provides for only 50 slides. |
| Success | Lower 95 % bound above **0.884** (H1) and **0.810** (H2) | 0.884 is the best of 11 pathologists reading under time pressure; 0.810 is the panel's mean (Ehteshami Bejnordi et al., JAMA 2017). | A round target such as 0.9, which no study measured. |
| Intended use | **Triage at 95 % sensitivity**, the threshold set on training out-of-fold scores | A missed metastasis is the costly error. 49 test positives cannot support a rule-out claim: even 47 of 49 detected gives a 95 % interval of 86–99 %. | A threshold chosen on a test set. |
| ITC | **Isolated tumour cells count as negative** | TNM stages ITC-only nodes as pN0(i+). Excluding them would cause spectrum bias. Counting them positive is a sensitivity analysis. | |
| Adaptation | **Stepwise**: unadapted → recalibrated → fine-tuned and recalibrated, on 25 patients | Separates calibration drift (which recalibration fixes without changing the AUC) from lost discrimination (which needs fine-tuning). | Fine-tuning only. |
| Protection | **Two OpenTimestamps stamps** and labels sealed in code | Only SHA-256 fingerprints leave the machine. Anyone can verify the proofs against Bitcoin. | A trial registry: this is not a trial. |

## 3. Timeline

| Date (2026) | Step | Output |
|---|---|---|
| 19 Dec | Design; encoder benchmark | the design spec; Phikon-v2 chosen |
| 19–20 Dec | Pilot extraction on 20 slides; the first tissue mask fails QC and is replaced | [`pilot-report.md`](pilot-report.md), [`notes/tissue-mask.md`](notes/tissue-mask.md) |
| 20–21 Dec | CAMELYON16 extraction: 399 slides, 0 failed | 5.7 million tiles |
| 22 Dec | Data checks; the SAP; the CAMELYON17 patient split | [`data-validation.md`](data-validation.md), [`SAP.md`](SAP.md), [`data/c17_split.csv`](data/c17_split.csv) |
| 22 Dec, 14:33 UTC | **Stamp 1**: the plan, the split and the data checks, before any training | [`stamps/stamp1/`](../stamps/stamp1/), Bitcoin block 981189 |
| 22 Dec | Training of five arms × 5 folds on CAMELYON16 train; deviations 1–12 recorded | [`data/deviations.csv`](data/deviations.csv) |
| 22–23 Dec | CAMELYON17 extraction: 500 slides, 0 failed | 7.1 million tiles |
| 23 Dec | Adaptation on 25 CAMELYON17 patients; frozen predictions on every set | |
| 23 Dec, 11:28 UTC | **Stamp 2**: every model, threshold, recalibration and prediction, and the evaluation code | [`stamps/stamp2/`](../stamps/stamp2/), Bitcoin block 981310 |
| 23 Dec, 11:28–11:34 UTC | **The one evaluation**: the test and held-out labels are read for the first time | `runs/results/results.json` |
| 23 Dec | Explainability, error review, report, release | [`results.md`](results.md), the model, the Space |

## 4. The steps

### Step 1. Getting the slides

- **Source.** All slides come from the public AWS bucket of the CAMELYON challenges (CC0, no account needed).
  CAMELYON16: 399 slides, 753 GB. CAMELYON17: the 500 labelled slides of patients 0–99, 1,461 GB.
- **The bottleneck was the network.** It delivered 2–6 MB/s, with drops. Downloading CAMELYON16 whole would have
  taken 1.5–3 days.
- **Range reads.** Only the bytes that extraction reads were fetched (in the pilot, 4–8 % of each file), into a sparse
  local copy that OpenSlide reads unchanged ([`notes/range-reads.md`](notes/range-reads.md)). An outage pauses the run,
  which then resumes at the first byte not yet written.
- **Cost.** The two extractions together took about two days of background running on one laptop (Apple M5 Max), with
  no failed slide.

### Step 2. Tissue, tiles and features

- **Tissue mask.**
  - The first mask (Otsu's threshold) missed pale, infiltrating tumour in the pilot QC.
  - It was replaced by CLAM's saturation threshold.
  - Re-checked on all 111 CAMELYON16 training tumour slides: of 2,171 annotated lesions, kept tiles touch every one.
- **Tiles.** 112 µm squares on a grid over the tissue: 12.8 million tiles over both datasets (5.7 million in
  CAMELYON16, 7.1 million in CAMELYON17).
- **Features.** Each tile was encoded once and stored with the slide (one HDF5 file per slide, 140 GB in all):
  - Phikon-v2 on the raw tile;
  - Phikon-v2 on the Macenko-normalised tile;
  - Phikon-v2 on four HED-colour-augmented views, for training only (σ 0.05,
    [`notes/hed-augmentation.md`](notes/hed-augmentation.md));
  - ImageNet ResNet-50 on the raw tile.

  Training then never touches an image again, which is what makes five arms × five folds affordable on a laptop.

### Step 3. Checking the data before any model sees a label

The checks are in [`data-validation.md`](data-validation.md), generated by `cm data-report`:

- **Integrity.** Every slide opens, and the manifest reproduces the documented counts.
- **Hospital mapping.** The CAMELYON17 README lists the five hospitals but not which centre index is which.
  - The scanner metadata separate only two centres, so the README order is an assumption.
  - The order decides which hospitals are "new", so H2 is repeated under the other two assignments the metadata allow,
    as a sensitivity analysis.
- **Near-duplicates.**
  - The same tissue section could sit in both CAMELYON16 and CAMELYON17 (two hospitals contributed to both), or in
    both CAMELYON16 training and test.
  - A two-stage image-registration score, with candidates judged by eye, found no copies.
  - One test slide, test_116, shares a case with a training slide but shows a different section. It stays in the main
    analysis, and H1 is also reported without it.
- **Tinted glass.** One test slide (test_116) has tinted glass that defeats the tissue mask; it is kept with a mask
  covering the whole image.

### Step 4. The analysis plan, the split and stamp 1

- **The SAP** ([`SAP.md`](SAP.md), version 1.0) fixes, before training:
  - the hypotheses, the anchors and the decision rule;
  - the training recipe;
  - the threshold rule;
  - the adaptation recipe;
  - every descriptive and sensitivity analysis;
  - the explainability tests;
  - the error-review categories.

  Its decision log (Appendix A) records each of the 18 decisions with its reason.
- **The CAMELYON17 split** ([`data/c17_split.csv`](data/c17_split.csv)) is by patient, so a patient's five nodes never
  straddle adaptation and evaluation: 5 patients per hospital for adaptation (25 patients, 125 slides), 15 per
  hospital held out (75 patients, 375 slides).
- **Sealed labels.** The CAMELYON16 test labels and the CAMELYON17 held-out labels sit in a sealed folder. Only the
  evaluation code reads it, and only after stamp 2. A census test allows the folder's name in just the five modules
  that write or read it.
- **Stamp 1** (22 Dec, 14:33 UTC) time-stamps the SAP, the split, the data checks and the design spec with
  OpenTimestamps. It is anchored in Bitcoin block 981189. `uv run cm stamp-verify stamp1` checks it. It reports
  `uv.lock` as changed, as the SAP planned (§7.8): the packages for the statistics, figures, release and demo were
  added after stamp 1. Every package locked at stamp 1 keeps its version, except tomlkit, which only gradio uses.

### Step 5. Training

- **Five arms**, each a 5-fold cross-validation on the 270 CAMELYON16 training slides:
  - **M**: the main model, HED augmentation;
  - **A-raw**: raw features;
  - **A-mac**: Macenko-normalised features;
  - **B-mean**: mean pooling;
  - **B-r50**: ResNet-50 features.
- **Recipe.**
  - CLAM's CAMELYON16 command: Adam, learning rate 2 × 10⁻⁴, weight decay 1 × 10⁻⁵, dropout 0.25.
  - At most 200 epochs, with early stopping (patience 20, not before epoch 50). Model M's folds stopped after 52 to 96
    epochs.
  - No class balancing, because the imbalance is mild (41 % tumour) and balancing would distort the probabilities that
    calibration measures. Seed 1.
- **Ensemble.** The five fold models are averaged on the logit scale.
- **Thresholds**, from the out-of-fold scores of the training slides only:
  - triage: the highest threshold with at least 95 % sensitivity, 0.8545 for M;
  - flagging: the lowest threshold with at least 95 % specificity, 0.1071 for M.
- **Deviations.** Twelve clarifications and gaps in the plan came up during implementation, each decided before
  stamp 2. They are listed with their consequences in [`data/deviations.csv`](data/deviations.csv). One example: Firth's
  penalised likelihood is used when a recalibration fit is separated.

### Step 6. Adaptation to the CAMELYON17 hospitals

- **Recalibration.** Every arm is recalibrated on the 125 adaptation slides. A pooled logistic fit on the ensemble
  logit gives an intercept and a slope (for M: −1.42 and 0.75); the thresholds are then re-derived on those slides.
- **Fine-tuning.** Each fold model is also trained for 10 more epochs on the same slides, at half the learning rate,
  then recalibrated.
- **Separation.** For three arms, M among them, the fine-tuned models separated the adaptation slides perfectly. Their
  recalibration therefore used Firth's method (deviation 1).

### Step 7. Frozen predictions and stamp 2

- **Predictions.** Every arm and stage scored every set on the CPU, which is deterministic: CAMELYON16 test,
  CAMELYON17 adaptation and CAMELYON17 held-out (629 slides).
- **Stamp 2** (23 Dec, 11:28 UTC) time-stamps 85 files: every fold model, recalibration, threshold and prediction.
  It also fixes the 12 modules the evaluation runs. It is anchored in Bitcoin block 981310; `uv run cm stamp-verify
  stamp2` checks it on a machine that holds the frozen files.
- **The gate.** The evaluation refuses to start unless those modules match the stamp-2 commit byte for byte. So
  nothing that decides a result can change once the labels are open.

### Step 8. The one evaluation

`cm evaluate` ran once, from 11:28 to 11:34 UTC on 23 Dec. It read the sealed labels for the first time and ran every
analysis of the SAP:
- the hypotheses;
- operating points;
- calibration;
- patient level;
- per hospital;
- adaptation;
- arm comparisons;
- tumour size;
- sensitivity analyses.

All intervals are bootstrap percentile intervals with 10,000 resamples. CAMELYON17 resamples patients within each
hospital.

### Step 9. Explainability, checked like a claim

- **Contribution maps.** Each tile's contribution to the slide logit is its attention weight × (its hidden vector
  through the output layer + the output bias). The contributions add up to the logit exactly, so the map shows what
  the model used, not an approximation of it.
- **Localisation test.** Do the contributions rank the pathologists' annotated tumour tiles above the others? This
  uses the CAMELYON16 test annotations, downloaded only after the evaluation.
- **Deletion test.** Removing a slide's highest-contributing tiles should lower its logit far more than removing as
  many random tiles.
- **Galleries.** The 8 highest-contributing tiles of every test slide.
- **Error review.** Every missed metastasis and every false alarm, reviewed in its gallery and map. It used the six
  categories fixed in the SAP before any error was seen.
  - The author reviewed them, which is a physician's read, not a pathologist's.
  - The lesion sizes were measured afterwards from the annotations.
- **Morphology clusters.** KMeans with 8 clusters over the top 1 % of tiles (19,289 tiles), with the tiles nearest
  each centre shown. This is descriptive only.

### Step 10. Report and release

- **Report.** [`results.md`](results.md) and every figure in [`figures/`](figures/) are generated from the result
  files by `cm report`, so no number in them is typed by hand. The reporting follows TRIPOD+AI
  ([`tripod-ai-checklist.md`](tripod-ai-checklist.md)).
- **Model release.** `cm package` writes model M's five fold models as safetensors, with:
  - a `config.json` holding the thresholds, the recalibration and the stamp-2 commit;
  - a model card;
  - a standalone `inference.py`.
- **Demo.** `cm demo-assets` builds the Space:
  - a static page for the 129 test slides (free hosting);
  - the Gradio app, which also scores an uploaded H&E region on the user's own computer.

  The spec had planned live scoring in the hosted Space (decision 14). Gradio Spaces on free hardware now need a paid
  plan, so the hosted demo is static.

## 5. Results

Both pre-specified hypotheses are met.

| Hypothesis | Set | AUC (95 % CI) | Anchor | Decision |
|---|---|---|---|---|
| **H1** | CAMELYON16 test: 129 slides (49 positive) | **0.991** (0.974–1.000) | 0.884 | met |
| **H2** | 3 new CAMELYON17 hospitals, unadapted: 225 slides of 45 patients | **0.976** (0.943–0.995) | 0.810 | met |

![ROC of model M on CAMELYON16 test](figures/roc_c16_test.png)

![ROC of model M in the three new CAMELYON17 hospitals, with each hospital's curve](figures/roc_c17_h2.png)

- **All five CAMELYON17 hospitals** (375 held-out slides of 75 patients): slide AUC 0.980 (0.958–0.994); patient AUC
  0.956 (0.905–0.993); per hospital 0.962 to 0.997. The lower bound stays above 0.810 under every hospital mapping the
  scanner evidence allows.
- **Triage.**
  - On CAMELYON17 held-out, sensitivity is 0.938 at specificity 0.958.
  - On CAMELYON16 test, sensitivity is 0.898 at specificity 1.000. This is below the 95 % the threshold was set for.
  - All 5 missed slides are micrometastases, whose largest tumour regions measure 0.08–0.38 mm. Every
    macrometastasis was caught in both datasets.
- **Adaptation.**
  - **Recalibration** improved the calibration on CAMELYON17: the slope rose from 0.68 to 0.90, the intercept from
    −2.23 to −0.16, and the Brier score fell from 0.044 to 0.038. The AUC is unchanged.
  - **Fine-tuning** left the AUC unchanged but cut triage sensitivity by 0.18 (0.11–0.25). The fine-tuned models
    separate their own adaptation slides perfectly, so the threshold re-derived on them comes out too high.

  With 25 patients, recalibration is the safer adaptation.

![Paired differences between the adaptation stages](figures/forest_adaptation.png)

- **What matters in the model** (paired AUC differences; descriptive):
  - Attention over tiles matters most: mean pooling of the same features reaches 0.637 on CAMELYON16 test.
  - The foundation-model encoder beats ResNet-50 by 0.160 on CAMELYON16 test and by 0.057 in the new hospitals.
  - HED augmentation adds 0.009 (0.001–0.019) in the new hospitals.
- **Explanations.**
  - **Localisation:** the contributions rank the annotated tumour tiles above the others with a median tile-level
    AUC of 0.942 (IQR 0.855–1.000; 44 slides).
  - **Deletion:** removing a slide's top 1 % of tiles lowers its logit by a median of 8.7; as many random tiles change
    it by about 0.
  - **Clusters:** the two clusters that carry the positive evidence look like tumour cells. Glass and dark-edge tiles
    also appear among the top 1 %, but they contribute at most 0.04 to any slide's logit.

![Contribution map of test_061, a macrometastasis](figures/example_tp1_map.png)

![The 8 highest-contributing tiles of test_061](figures/example_tp1_gallery.png)

The full report, with every table, is [`results.md`](results.md).

## 6. What the results do not show

The README lists the limitations in full ([Limitations](../README.md#limitations)). The ones that matter most for a
clinical reading are:

- **The threshold.** A threshold set in one place may miss its target elsewhere. On CAMELYON16 test the triage
  threshold reached 0.898 sensitivity, not 0.95. A site would have to check it on its own slides.
- **The anchors.** Both were measured on CAMELYON16, so 0.810 is a benchmark for the new hospitals, not a pathologist
  measurement in them.
- **Scanners.** Two of the three new hospitals used Radboud's scanner, so H2 tests new tissue handling and staining
  there, but not a new scanner.
- **Variance.** Training ran with one seed, so the intervals do not include training variance.
- **No pathologist.** No pathologist reviewed the errors or the explanations.
- **Not a lesion detector.** The model works at slide level; its maps are explanations, not segmentations.

## 7. What would come next

- **A local threshold study.** A prospective set of consecutive slides at one site, to check the triage threshold
  where it would be used. This is the step between a retrospective AUC and a workflow.
- **A pathologist review** of the misses, the false alarms and a sample of maps, with the same categories, blinded to
  the model's score.
- **Lesion-level evaluation** on the 50 CAMELYON17 slides with lesion annotations, to separate "found the slide"
  from "found the lesion".
- **Training variance**: more seeds, and other encoders under the same frozen plan.
- **Molecular and outcome endpoints.** The same pipeline (frozen foundation-model features, attention MIL, exact
  contributions) carries over to slide-level prediction of biomarkers or outcome. There the pre-specified,
  time-stamped plan matters even more, because there is no pathologist ground truth to fall back on.

## 8. How it was built

- **Code.**
  - A Python package (`src/camelyon_mil/`) with a single command-line tool, `cm`.
  - Every step above is one command; [Reproduce](../README.md#reproduce) lists them in order.
  - Python 3.12, PyTorch, OpenSlide, uv.
- **Tests.** 746 tests (`uv run pytest`) cover the pipeline on synthetic data. Among them:
  - the gate;
  - the sealed-label readers;
  - the census that keeps every other module away from the sealed folder;
  - the bootstrap;
  - the report's numbers.
- **Process.** The work ran in four plans (in [`superpowers/plans/`](superpowers/plans/)):
  1. data pipeline;
  2. SAP, split and checks;
  3. models, adaptation and evaluation;
  4. explainability, report and release.

  Each task was implemented, then reviewed against the plan before the next began.
- **AI assistance.** The code, the plan and this report were written with an AI assistant (Claude, Anthropic). The
  author made every design decision; the SAP's decision log records each one, with its reason.
- **Author.** Stefan Kolling, physician. A personal research project, without funding and with no conflicts of
  interest declared.
