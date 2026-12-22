---
title: Lymph-node metastasis detector (research demo)
emoji: 🔬
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
license: cc-by-nc-4.0
pinned: false
---

# Lymph-node metastasis detector (research demo)

A demo of model M, a weakly supervised multiple-instance-learning model that scores whole-slide images of sentinel
lymph-node sections for breast-cancer metastases. It was trained on CAMELYON16 and evaluated on the CAMELYON16 test
slides and the CAMELYON17 hospitals under a time-stamped analysis plan.

**Research only. This is not a medical device** and must not inform a diagnosis or treatment. The author is a
physician, not a pathologist; no pathological judgement is offered with it.

## What it does

- **Browse the test slides:** the 129 CAMELYON16 test slides with model M's score, its decision at the triage
  threshold, the contribution map (red pushes towards tumour, blue against), the highest-contributing tiles and the
  true class. These slides are from the CAMELYON16 test set (CC0). Nothing from the training set is shown.
- **Score a region:** upload an H&E image and its resolution. It is resampled to 0.5 um/px, cut into 224 px tiles
  without overlap, encoded with Phikon-v2 on CPU and scored by model M. A region is not a slide: the threshold
  applies to whole slides, so the region's probability is shown with the caveat and not as a diagnosis.

## How the threshold was set

The triage threshold is the highest threshold at which at least 95 % of the CAMELYON16 training tumour slides are
positive, on the out-of-fold scores of the single fold models (the statistical analysis plan, section 6.5). It is
fixed before any test result and is in `model-m/config.json`. Sensitivity on the test sets may be lower than 95 %.

## Licences

- The code, the released weights and this demo: CC BY-NC 4.0.
- The tile features come from **Phikon-v2** (`owkin/phikon-v2`), under Owkin's non-commercial licence. It is a gated
  model: to use the *Score a region* tab, accept its licence on Hugging Face and give this Space a read token as the
  `HF_TOKEN` secret. The *Browse* tab needs no token.
- The slides and labels: CAMELYON16 (CC0).
