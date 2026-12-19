# HED colour augmentation: what the paper says, what we implement

## Source

Tellez D, Litjens G, Bándi P, Bulten W, Bokhorst JM, Ciompi F, van der Laak J. "Quantifying the effects of
data augmentation and stain color normalization in convolutional neural networks for computational
pathology". Medical Image Analysis 2019;58:101544. arXiv:1902.06543 (v2, 15 Apr 2020), read in full text
from the arXiv PDF. DOI: 10.1016/j.media.2019.101544.

## Quotes (arXiv v2 PDF, section 3.1 "Stain color augmentation", page 5, and the first paragraph of
section 3.2 as laid out in the PDF, page 5)

Definition (section 3.1, page 5):

> "Hematoxylin-Eosin-DAB (HED). We extended the BC augmentation with a color variation routine specifically
> designed for H&E images (Tellez et al. (2018)). This method followed three steps. First, it disentangled
> the hematoxylin and eosin color channels by means of color deconvolution using a fixed matrix. Second, it
> perturbed the hematoxylin and eosin stains independently. Third, it transformed the resulting stains into
> regular RGB color space. We tested two configurations depending on the observed color variation strength,
> called HED-light and HED-strong."

Ranges (page 5, the paragraph that begins "During training, we selected the value of the augmentation
hyper-parameters randomly within certain ranges"):

> "For HED-light and HED-strong, we used intensity ratios between [−0.05, 0.05] and [−0.2, 0.2],
> respectively, for all HED channels."

So HED-light is [−0.05, 0.05] and HED-strong is [−0.2, 0.2], the same range for all three channels.

## What the paper does not say

- It gives no formula. There is no `s·α + β`, and nothing says whether the perturbation is multiplicative,
  additive, or both. "Intensity ratios between [−0.05, 0.05]" is a symmetric range around zero, which reads
  as an additive offset; a ratio would be centred on 1.
- It does not say whether the perturbed quantity is skimage's normalised `rgb2hed` output or raw optical
  density. It says only "color deconvolution using a fixed matrix". The detailed routine is in Tellez et al.
  2018 (IEEE Trans Med Imaging, "Whole-slide mitosis detection in H&E breast histology using PHH3 as a
  reference to train distilled stain-invariant convolutional networks"), which was not read for this note.
- It cites van der Walt et al. 2014 (scikit-image) only for the HSV transform, not for HED.

## Which branch of the decision rule applied

Neither branch is confirmed by the paper. The rule's first branch needs the formula `s·α + β` with α in
[1−σ, 1+σ] and β in [−σ, σ]; the second needs raw optical density. The paper confirms neither, so the third
branch applies for the formula and the quantity: keep skimage units and keep σ = 0.05. The one value the
paper does fix, the HED-light half-width 0.05, equals `config.HED_SIGMA`, so `config.py` is unchanged and
`HedPerturbation.apply` is unchanged (β is not rescaled by `-_LOG_ADJUST`).

Consequences to state plainly when defending this:

- σ = 0.05 is the paper's HED-light range. That is verified.
- The multiplicative α in [0.95, 1.05] together with the additive β in [−0.05, 0.05] is our reading of
  "perturbed the stains independently" with that single range. The paper's text allows other readings, for
  example additive only. The perturbation is applied in skimage's normalised stain units (a stain value of
  about 0 to 1), where ±0.05 is a mild shift; if the paper meant raw optical density the same ±0.05 would be
  about 14 times weaker than ours. The Task 14 augmentation gallery, judged by the owner, is the deciding check.

## Deliberate deviation

We perturb the stain values before skimage's clamp at zero (`rgb_to_hed(..., clamp=False)`). skimage's
`rgb2hed` clamps negative stain values to 0, and that does not round-trip, so with the clamp even
α = 1, β = 0 would alter the image. Without it, the identity perturbation returns the image unchanged
(`test_identity_perturbation_keeps_the_image`).
