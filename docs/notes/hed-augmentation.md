# HED colour augmentation: what the paper says, what we implement

## Source

Tellez D, Litjens G, Bándi P, Bulten W, Bokhorst JM, Ciompi F, van der Laak J. "Quantifying the effects of
data augmentation and stain color normalization in convolutional neural networks for computational
pathology". Medical Image Analysis 2019;58:101544. arXiv:1902.06543 (v2, 15 Apr 2020), read in full text
from the arXiv PDF. DOI: 10.1016/j.media.2019.101544.

## Quotes (arXiv v2 PDF, section 3.1 "Stain color augmentation", pages 5 and 6)

Definition (section 3.1, page 5):

> "Hematoxylin-Eosin-DAB (HED). We extended the BC augmentation with a color variation routine specifically
> designed for H&E images (Tellez et al. (2018)). This method followed three steps. First, it disentangled
> the hematoxylin and eosin color channels by means of color deconvolution using a fixed matrix. Second, it
> perturbed the hematoxylin and eosin stains independently. Third, it transformed the resulting stains into
> regular RGB color space. We tested two configurations depending on the observed color variation strength,
> called HED-light and HED-strong."

Ranges (section 3.1, page 6, left column, before the heading "3.2. Stain color normalization"; the paragraph that begins "During training, we selected the value of the augmentation
hyper-parameters randomly within certain ranges"):

> "For HED-light and HED-strong, we used intensity ratios between [−0.05, 0.05] and [−0.2, 0.2],
> respectively, for all HED channels."

So HED-light is [−0.05, 0.05] and HED-strong is [−0.2, 0.2], the same range for all three channels.

## What the paper does not say

- It gives no formula. There is no `s·α + β`, and nothing says whether the perturbation is multiplicative,
  additive, or both. "Intensity ratios between [−0.05, 0.05]" is a symmetric range around zero, which reads
  as an additive offset; a ratio would be centred on 1. The reference code below settles it: the same range is used for both
  terms, as 1 + U(range) for the multiplier and U(range) for the offset.
- It does not say whether the perturbed quantity is skimage's normalised `rgb2hed` output or raw optical
  density. It says only "color deconvolution using a fixed matrix". The detailed routine is in Tellez et al.
  2018 (IEEE Trans Med Imaging, "Whole-slide mitosis detection in H&E breast histology using PHH3 as a
  reference to train distilled stain-invariant convolutional networks"), which was not read for this note.
- It cites van der Walt et al. 2014 (scikit-image) only for the HSV transform, not for HED.

## Which branch of the decision rule applied

The paper alone confirms neither branch: the rule's first branch needs the formula `s·α + β` with α in
[1−σ, 1+σ] and β in [−σ, σ], the second needs raw optical density, and the paper states neither. The
authors' group's reference code (next section) supplies the missing formula and units, and they are the
first branch: skimage `rgb2hed` stains, `s·α + β`, σ = 0.05. The paper fixes the HED-light half-width at
0.05, which equals `config.HED_SIGMA`, so `config.py` is unchanged and `HedPerturbation.apply` is unchanged
(β is not rescaled by `-_LOG_ADJUST`).

What is verified from the paper itself: σ = 0.05 is its HED-light range. What comes from the reference code
and the strength check below: the formula and the units. The Task 14 augmentation gallery remains a visual
check of the result, not the decider.

## Reference implementation and strength check (2026-12-19)

The paper gives no formula, so we checked the authors' group's own code. The Radboud DIAG group's
`digitalpathology` library has `HedColorAugmenter`
(github.com/DIAGNijmegen/pathology-tissue-background-segmentation-processor, commit eab2a95,
file `digitalpathology/augmenters/color/hedcoloraugmenter.py`). Its `transform` does:

1. `skimage.color.rgb2hed(rgb)`;
2. per channel `value *= (1 + sigma)` and `value += bias`, with `sigma` and `bias` each drawn
   from `np.random.uniform` over the configured range, for example (-0.05, 0.05);
3. `skimage.color.hed2rgb`, then clip to [0, 1].

That is our `s' = α·s + β` with α ~ U(1 − σ, 1 + σ) and β ~ U(−σ, σ), in scikit-image's stain units,
not raw optical density. So "intensity ratios between [−0.05, 0.05]" is σ = 0.05 in these units.

scikit-image changed its HED conversion in 0.18.0 (checked against the v0.17.2 and v0.18.0 sources) (old: `-log10(rgb + 2)`; new: `log(max(rgb, 1e-6)) / log(1e-6)`),
so the same σ need not mean the same strength. We measured both on 48 random tissue tiles of
tumor_108 (224 px, 0.5 µm/px), 60 random draws each, as the mean absolute change per pixel in grey levels:

| Implementation | σ | mean abs Δ | 90th percentile |
|---|---|---|---|
| scikit-image ≤ 0.17 formula (as in 2018–2019) | 0.05 | 35.9 | 58.8 |
| ours (`HedPerturbation`, current scikit-image units, no clamp) | 0.05 | 36.0 | 60.2 |
| scikit-image ≤ 0.17 formula, HED-strong | 0.20 | 92.5 | 125.6 |

Reproduce with `uv run python docs/notes/hed_strength_check.py` (needs `data/slides/tumor_108.tif`, ~15 s).

Our σ = 0.05 therefore reproduces the strength of HED-light as the authors ran it. If the paper had
meant raw optical density, β would be about 14 times smaller (scikit-image divides the natural-log optical
density by ln 10⁻⁶ ≈ −13.8), so the colour change would be far weaker; α is unaffected. Nothing in the paper or its
group's code supports that reading.

## Deliberate deviation

We perturb the stain values before skimage's clamp at zero (`rgb_to_hed(..., clamp=False)`). skimage's
`rgb2hed` clamps negative stain values to 0, and that does not round-trip, so with the clamp even
α = 1, β = 0 would alter the image. Without it, the identity perturbation returns the image unchanged
(`test_identity_perturbation_keeps_the_image`).

## Citation

Tellez D, Litjens G, Bándi P, Bulten W, Bokhorst JM, Ciompi F, van der Laak J. Quantifying the effects of
data augmentation and stain color normalization in convolutional neural networks for computational
pathology. Medical Image Analysis 2019;58:101544. doi:10.1016/j.media.2019.101544. arXiv:1902.06543.
