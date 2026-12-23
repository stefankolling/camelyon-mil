# Lymph-node metastasis detection: developed on CAMELYON16, validated in the CAMELYON17 hospitals

A weakly supervised deep-learning model that flags breast-cancer metastases in whole-slide images of sentinel lymph
nodes. It was trained on the public CAMELYON16 slides, then tested in the five CAMELYON17 hospitals, three of which it
had never seen. The analysis plan was written and time-stamped before any model was trained.

**Model:** [stefankolling/camelyon-mil](https://huggingface.co/stefankolling/camelyon-mil) · **Demo:** [Hugging Face Space](https://huggingface.co/spaces/stefankolling/camelyon-mil-demo) · **The project, step by step:** [`docs/project.md`](docs/project.md)

![Graphical abstract: data, model, the protected sequence of stamps, and the results](docs/figures/graphical_abstract.png)

> **Research only.** This model is not a medical device and was not built or validated for clinical use. The author is
> a physician, not a pathologist.

## Results

Both pre-specified hypotheses are met. The full report, generated from the result files, is
[`docs/results.md`](docs/results.md).

| Hypothesis | Set | AUC (95 % CI) | Anchor | Decision |
|---|---|---|---|---|
| **H1** (primary) | CAMELYON16 test: 129 slides (49 positive, 80 negative) | **0.991** (0.974–1.000) | 0.884 | met |
| **H2** (key secondary) | the 3 new CAMELYON17 hospitals, unadapted: 225 slides of 45 patients | **0.976** (0.943–0.995) | 0.810 | met |

- **All five CAMELYON17 hospitals** (375 held-out slides of 75 patients): slide AUC 0.980 (0.958–0.994); patient AUC
  0.956 (0.905–0.993). The per-hospital AUCs range from 0.962 to 0.997. Under both other hospital mappings the scanner
  evidence allows, the lower bound also stays above 0.810 (a sensitivity analysis).
- **Triage** (the intended use; the threshold comes from the CAMELYON16 training out-of-fold scores):
  - **CAMELYON17 held-out:** sensitivity 0.938 (0.880–0.982) at specificity 0.958 (0.931–0.981).
  - **CAMELYON16 test:** sensitivity 0.898 (0.796–0.980) at specificity 1.000, below the 95 % the threshold was set
    for. All 5 missed slides are micrometastases; in each, at most 2 tiles (112 µm) lie at least half inside the annotated
    tumour. The unadapted model caught every macrometastasis in both datasets.
  - **Error review:** the author classed all 5 misses as very small deposits, with no artefact seen. Measured post
    hoc from the annotations, their largest tumour regions are 0.08–0.38 mm across. In two of them (test_110,
    test_116) the model ranked the tumour tiles first, and the slide score stayed just under the threshold.
- **Adaptation to the new hospitals:**
  - **Recalibration** on 25 patients fixed the calibration, which is what it is for. On CAMELYON17 held-out, the
    calibration slope rose from 0.68 to 0.90 and the intercept from −2.23 to −0.16; the Brier score fell from 0.044 to
    0.038. The ranking, and so the AUC, did not change.
  - **Fine-tuning** left the AUC unchanged, but it cut the sensitivity at the triage threshold by 0.18 (0.11–0.25).
    The fine-tuned models separate their own 125 adaptation slides perfectly, so the threshold re-derived on those
    slides comes out too high. With this little adaptation data, recalibrating is the safer adaptation.
- **What matters in the model** (paired AUC differences; descriptive):
  - **Attention over tiles matters most.** Mean pooling of the same features reaches only 0.637 on CAMELYON16 test.
  - **The foundation-model encoder** beats ImageNet ResNet-50 by 0.160 (0.092–0.240) on CAMELYON16 test and by 0.057
    (0.024–0.095) on the new hospitals.
  - **HED colour augmentation** adds a little in the new hospitals: 0.009 (0.001–0.019). Macenko normalisation
    performs about the same as augmentation.
- **Explanations** (model M, CAMELYON16 test):
  - **Localisation:** the tile contributions rank the annotated tumour tiles above the other tiles, with a median tile-level AUC of
    0.942 (IQR 0.855–1.000) over 44 positive slides.
  - **Deletion:** removing a slide's top 1 % of tiles lowers its logit by a median of 8.7. The same number of random
    tiles changes it by about 0.
  - **Morphology clusters:** the two clusters that carry the positive evidence look like tumour cells. Post hoc (not
    pre-specified): glass and dark edge tiles also appear among the top 1 %, but their summed contribution is at most
    0.04 in the logit per slide, so the model does not rely on background.

![ROC of model M on CAMELYON16 test](docs/figures/roc_c16_test.png)

![ROC of model M in the three new CAMELYON17 hospitals](docs/figures/roc_c17_h2.png)

![Contribution map of a CAMELYON16 test slide](docs/figures/example_tp1_map.png)

## What was done

- **Data.** CAMELYON16 (399 slides from 2 hospitals) and CAMELYON17 (500 labelled slides from 100 patients in 5
  hospitals), from the open-data bucket (CC0; Litjens et al., GigaScience 2018).
- **Features.** Every slide was cut into 112 µm tissue tiles (224 px at 0.5 µm/px; 5.7 million tiles for CAMELYON16).
  Each tile was encoded once by a frozen pathology foundation model, Phikon-v2 (Filiot et al. 2024; Owkin's
  non-commercial licence). Its pretraining data (TCGA, CPTAC, GTEx and other public sets) include no CAMELYON slide.
- **Model.** Gated attention-based multiple-instance learning (ABMIL; Ilse et al. 2018) with CLAM's fixed settings
  (Lu et al. 2021). There was no hyperparameter search. It needs only slide-level labels. The five fold models of a
  5-fold cross-validation on CAMELYON16 train are averaged on the logit scale.
- **Colour robustness.** The main model, **M**, trained on four HED-colour-augmented feature views per slide (Tellez et
  al. 2019). It is compared with four arms: raw features, Macenko-normalised features, a mean-pooling baseline and an
  ImageNet ResNet-50 baseline.
- **Operating point.** Triage at 95 % sensitivity, the intended use: the model marks the slides a pathologist must read
  first. The threshold comes from the out-of-fold CAMELYON16 training scores, never from a test set.
- **Adaptation.** Each arm is tested three ways in CAMELYON17: unadapted; recalibrated on 25 adaptation patients (5
  per hospital); and fine-tuned for 10 epochs, then recalibrated. The recipe was fixed in advance.
- **Explainability.** Each tile's contribution to the slide logit is exact, because the head is linear. The analysis
  includes contribution maps, a localisation test against the pathologists' annotations, a deletion test, tile
  galleries, a structured review of every error, and descriptive morphology clusters.

## How the analysis was protected from what was seen

- **Pre-specified.** The statistical analysis plan ([`docs/SAP.md`](docs/SAP.md)) fixes the hypotheses, the anchors,
  the thresholds, the adaptation recipe and every analysis.
- **Two time-stamps.** OpenTimestamps proves when each was made:
  - stamp 1 (the plan, the CAMELYON17 split and the data checks) before any training, anchored in Bitcoin block
    981189;
  - stamp 2 (every frozen model and prediction, and the evaluation code) before any test label was read,
    anchored in Bitcoin block 981310.

  `uv run cm stamp-verify stamp1` reports `uv.lock` as changed since stamp 1, as SAP §7.8 planned: the packages for the
  statistics, the figures, the release and the demo (scikit-learn, statsmodels, matplotlib, safetensors, gradio) were
  added afterwards. Every package already locked at stamp 1 keeps its version, except tomlkit (a TOML parser that only
  gradio uses, 0.15.3 → 0.14.0). Stamp 2's commit fixes the lock the evaluation ran on.

  This is a time-stamp, not a registration in a trial registry.
- **Sealed labels.** The test and held-out labels stayed sealed in code until stamp 2. The evaluation refuses to run
  unless its code and the frozen files match stamp 2 byte for byte. Its single run is recorded.
- **Deviations.** Every change to the plan was decided before stamp 2 and is listed in
  [`docs/data/deviations.csv`](docs/data/deviations.csv), with its consequence. Most are clarifications.
- **Reporting.** The report follows TRIPOD+AI ([`docs/tripod-ai-checklist.md`](docs/tripod-ai-checklist.md)).

## Hypotheses

- **H1, primary.** On the CAMELYON16 test set (49 positive, 80 negative slides), model M's slide-level AUC has a 95 %
  confidence interval above **0.884**. That is the AUC of the best of 11 pathologists reading under time pressure
  (Ehteshami Bejnordi et al., JAMA 2017).
- **H2, key secondary, tested only if H1 is met.** In the three CAMELYON17 hospitals that contributed nothing to
  CAMELYON16 (45 held-out patients, 225 slides), unadapted model M's AUC has a 95 % interval above **0.810**, the
  panel mean of the same study.
  - Both anchors were measured on CAMELYON16, so 0.810 is a benchmark for the new hospitals, not a measurement in
    them.
- **Intervals.** Bootstrap percentile intervals with 10,000 resamples, stratified by class. In CAMELYON17 the bootstrap
  resamples patients within each hospital.

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Developed on an Apple M5 Max (MPS); CPU or CUDA also work.

```bash
uv sync
uv run cm metadata                      # list the bucket, download the label files, build the manifest
uv run cm extract --set c16             # range-read the slides, extract the tile features (about 30 h)
uv run cm extract --set c17
uv run cm split                         # the CAMELYON17 patient split (already in docs/data/c17_split.csv)
uv run cm train --arm all               # 5-fold CV on CAMELYON16 train, all five arms
uv run cm adapt --arm all               # recalibration and fine-tuning on CAMELYON17 adaptation
uv run cm predict --arm all             # frozen predictions on every set
uv run cm stamp stamp2 $(uv run cm frozen-files)
uv run cm evaluate                      # once: the gate, then every analysis of the SAP
uv run cm explain-maps --arm M
uv run cm explain-eval                  # downloads the CAMELYON16 test annotations
uv run cm report                        # docs/results.md and docs/figures/
uv run cm package                       # release/model-m: weights, config, model card, inference.py
uv run cm demo-assets                   # release/space: the static Space page, its assets and the local Gradio app
uv run python docs/notes/graphical_abstract.py   # docs/figures/graphical_abstract.png
```

`uv run cm --help` lists every command, including the data checks behind
[`docs/data-validation.md`](docs/data-validation.md).
`uv run pytest` runs the test suite.

## Repository

| Path | What |
|---|---|
| `docs/project.md` | the project step by step: the question, the design and its reasons, each step, the results |
| `src/camelyon_mil/` | the pipeline: data, features, MIL, adaptation, evaluation, explainability, report, release |
| `docs/SAP.md` | the statistical analysis plan (v1.0, stamp 1) |
| `docs/superpowers/specs/` | the design spec |
| `docs/results.md`, `docs/figures/` | the generated results (do not edit by hand) |
| `docs/data/` | the CAMELYON17 split, the hospital mapping, the duplicate check, the deviations |
| `docs/data-validation.md`, `docs/notes/` | data checks and notes on the tissue mask, stain augmentation and range reads |
| `stamps/` | the OpenTimestamps manifests and proofs (`uv run cm stamp-verify stamp1`) |
| `demo/` | the demo: a static page for the Hugging Face Space (browse the CAMELYON16 test slides) and a Gradio app to run locally (also scores an uploaded region) |
| `tests/` | the test suite |

## Limitations

- **One seed.** Training ran once, with seed 1, so the intervals do not include training variance.
- **ITC counted negative.** Isolated tumour cells count as negative (TNM pN0(i+)). Counting them as positive is a
  sensitivity analysis.
- **Hospital mapping.** The mapping of CAMELYON17 centre indices to hospitals follows the dataset's README order. The
  scanner metadata confirms it for two centres; for the other three it is an assumption, with a sensitivity analysis.
- **Scanners.** Two of the three new hospitals were scanned on Radboud's scanner, so H2 tests new tissue handling and
  staining there, but not a new scanner.
- **No demographics.** The public data carry no age, sex or ethnicity, so fairness cannot be assessed beyond
  hospitals.
- **Overlapping patients.** A patient in both CAMELYON16 and CAMELYON17 cannot be ruled out (Radboud and Utrecht
  contributed to both). Only copies of the same section were ruled out.
- **Tissue mask.** At some slide edges the mask lets dark scanner background through. These tiles appear among the
  top tiles of 34 test slides, but they contribute about 0 to the score.
- **Slide level only.** The model is not a lesion detector. Its maps are explanations, not segmentations.
- **Error review.** The author categorised the model's errors without a pathologist.
- **Operating point.** The triage threshold, set on CAMELYON16 training, gave less than its target sensitivity on
  CAMELYON16 test (0.898). In a new hospital, a threshold should be checked on local slides before use.

## Licences

- **Code and model weights:** CC BY-NC 4.0.
- **Phikon-v2:** Owkin's non-commercial licence.
- **CAMELYON data:** CC0.

## Author and AI assistance

- **Author:** Stefan Kolling (physician). A personal research project, without funding, and with no conflicts of
  interest declared.
- **AI assistance:** the code, the plan and this report were written with an AI assistant (Claude, Anthropic). The
  author made every design decision; the SAP's decision log (Appendix A) records each one, with its reason.
