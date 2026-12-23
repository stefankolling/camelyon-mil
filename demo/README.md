---
title: Lymph-node metastasis detector (research demo)
emoji: 🔬
sdk: static
app_file: index.html
license: cc-by-nc-4.0
pinned: false
---

# Lymph-node metastasis detector (research demo)

A demo of model M, a weakly supervised multiple-instance-learning model that scores whole-slide images of sentinel
lymph-node sections for breast-cancer metastases. It was trained on CAMELYON16 and evaluated on the CAMELYON16 test
slides and the CAMELYON17 hospitals under a time-stamped analysis plan.

**Research only. This is not a medical device** and must not inform a diagnosis or treatment. The author is a
physician, not a pathologist; no pathological judgement is offered with it.

- **Model:** [stefankolling/camelyon-mil](https://huggingface.co/stefankolling/camelyon-mil)
- **Code, analysis plan, time-stamps and full results:** [github.com/stefankolling/camelyon-mil](https://github.com/stefankolling/camelyon-mil)

## What it does

- **In the browser (this page, `index.html`):** the CAMELYON16 test slides with model M's score, its decision at the
  triage threshold, the contribution map (red pushes towards tumour, blue against), the highest-contributing tiles
  and the true class. All 129 are shown except any technical failure (a slide that could not be downloaded or
  extracted), which is left out and counted in `assets/summary.json` and on the page. These slides are from the
  CAMELYON16 test set (CC0). Nothing from the training set is shown. The maps and galleries are JPEG copies (quality
  90, at most 1024 px) of the study's PNG originals. The page also shows the two pre-specified hypotheses, read from
  `assets/hypotheses.json`, which copies them from the study's result file.
- **On your computer (`app.py`, Gradio):** the same browser, plus **Score a region**. Upload an H&E image and its
  resolution. It is resampled to 0.5 um/px, cut into 224 px tiles without overlap, encoded with Phikon-v2 on CPU and
  scored by model M. The limit of 400 tiles counts the whole grid of the region, glass included, not only the tissue
  tiles. The tissue tiles are chosen with a re-implementation of the study's tissue mask (saturation, median filter,
  holes filled, specks removed) that approximates it: on test images at most 2 % of the mask pixels differ, so a tile
  at the edge of the tissue may be kept or dropped differently from the study's extraction. A region is not a slide:
  the threshold applies to whole slides, so the region's probability is shown with the caveat and not as a diagnosis.

## Run the scoring locally

The Space is static, so it scores nothing itself. With Python 3.12:

```bash
pip install -U huggingface_hub
hf download stefankolling/camelyon-mil-demo --repo-type space --local-dir camelyon-mil-demo
cd camelyon-mil-demo
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## How the threshold was set

The triage threshold is the highest threshold at which at least 95 % of the CAMELYON16 training tumour slides are
positive, on the out-of-fold scores of the single fold models (the statistical analysis plan, section 6.5). It is
fixed before any test result and is in `model-m/config.json`. Sensitivity on the test sets may be lower than 95 %.

## Licences

- This Space's code (`index.html`, `app.py`, `core.py`) and the model weights: CC BY-NC 4.0.
- The tile features come from **Phikon-v2** (`owkin/phikon-v2`), under Owkin's non-commercial licence
  ([LICENSE.pdf](https://huggingface.co/owkin/phikon-v2/blob/main/LICENSE.pdf)). It is not gated. The local app
  downloads it from Hugging Face on the first *Score a region* request, which takes a while once: about 1.2 GB. The
  browser page does not need it.
- The slides and labels: CAMELYON16 (CC0).
