"""Project-wide constants and paths. The values are fixed by the design spec (§3, §4)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BUCKET_URL = "https://camelyon-dataset.s3.amazonaws.com/"

TILE_UM = 112.0            # physical tile edge, identical on every scanner
TARGET_MPP = 0.5           # µm per pixel fed to the encoders
TILE_PX = 224              # = TILE_UM / TARGET_MPP
MIN_TISSUE_FRACTION = 0.25
MASK_UM_PER_PX = 16.0      # resolution of the tissue mask
# The tissue mask (tissue.py; docs/notes/tissue-mask.md): CLAM's threshold (Lu et al. 2021: sthresh=8, mthresh=7)
SAT_THRESHOLD = 8 / 255    # a pixel is tissue above this HSV saturation (0-1 scale), after the median filter
MEDIAN_PX = 7              # edge of the median filter, in mask pixels (~112 µm at 16 µm/px)
MIN_OBJECT_PX = 64         # specks of fewer mask pixels are removed (after the holes are filled)
# Recorded in every feature file; the runner extracts a file made with another method again. Built from every
# parameter of the mask, so changing one renames the method: "clam_sat8_med7_min64_fill_16um".
MASK_METHOD = f"clam_sat{round(SAT_THRESHOLD * 255)}_med{MEDIAN_PX}_min{MIN_OBJECT_PX}_fill_{MASK_UM_PER_PX:g}um"
BLACK_RGB_MAX = 60         # a pixel whose channels are all below this is not slide: absent tiles (CAMELYON17 centres
#                            0, 1, 3), ink, the scan's edge
MASK_FRACTION_WARN = 0.6   # the runner warns when the mask covers more of the mask-level image (glass as tissue?)
BATCH_SIZE = 64            # fixed: MPS recompiles for every new input shape
REGION_TILES = 8           # region edge in tiles, read in one go
NUM_WORKERS = 4            # benchmark 2026-12-19: more readers were slower
N_AUG_VIEWS = 4
HED_SIGMA = 0.05           # Tellez et al. 2019 "HED-light"; verified in Task 8
SPLIT_SEED = 2017          # the CAMELYON17 patient split (split.py): fixed before the split is drawn, drawn once
N_ADAPT_PER_CENTRE = 5     # adaptation patients per CAMELYON17 centre; the other 15 are held out (spec §4.2)
JPEG_QUALITY = 90

# Downloads (fetch.py): a network outage pauses the run instead of failing its slides
NET_TIMEOUT_S = 60                        # socket timeout per connect and per read
NET_MAX_OUTAGE_S = 1800                   # give up after 30 min without a single byte
NET_BACKOFF_BASE_S = 2                    # waits 2, 4, 8, ... s between attempts
NET_BACKOFF_CAP_S = 60
MAX_CONSECUTIVE_DOWNLOAD_FAILURES = 3     # other download errors in a row (disk, bucket): stop the run

TUMOR_108_MD5 = "115fc4481e0519fff513f34d975d4397"   # the benchmark slide, kept on disk for `cm smoke`

# MIL training (SAP §6.2-6.4, §6.6, §6.7); CLAM's own CAMELYON16 values (decision D1)
MASTER_SEED = 1            # §6.7: fixes folds, inner split, initialisation and epoch order
N_FOLDS = 5                # §6.4: outer folds
INNER_VAL_FRACTION = 0.15  # §6.4: share of each training fold held out for early stopping
HIDDEN_DIM = 512           # §6.2: CLAM "small"
ATTN_DIM = 256             # §6.2
DROPOUT = 0.25             # §6.2, §6.3
LR = 2e-4                  # §6.3
WEIGHT_DECAY = 1e-5        # §6.3
MAX_EPOCHS = 200           # §6.3
PATIENCE = 20              # §6.3: epochs without a better validation loss
MIN_EPOCHS = 50            # §6.3: never stop before
FT_EPOCHS = 10             # §6.6: fine-tuning epochs on the adaptation set
FT_LR = 1e-4               # §6.6

# The analysis (SAP §4, §6.5, §7)
TRIAGE_SENSITIVITY = 0.95  # §6.5: triage, the highest threshold with >= 95 % sensitivity
FLAG_SPECIFICITY = 0.95    # §6.5: flagging, the lowest threshold with >= 95 % specificity
H1_ANCHOR = 0.884          # §2.2, §7.2: the best pathologist under time pressure; H1 met if the lower bound is above
H2_ANCHOR = 0.810          # §2.2, §7.2: the mean of the 11 pathologists; H2 met if the lower bound is above
N_BOOT = 10_000            # §4.1: percentile bootstrap resamples
BOOT_SEED = 1              # §4.1: one set of resample indices per analysis set, seed 1
UNDEFINED_FLAG_FRACTION = 0.01   # §4.1: an interval is flagged if more resamples than this are left out
H2_CENTRES = (1, 3, 4)     # §3.2, §7.2: the CAMELYON17 hospitals that contributed nothing to CAMELYON16
H2_ALT_CENTRES = ((0, 3, 4), (0, 1, 4))   # §7.4 (5): the new hospitals if Radboud is centre 1, or centre 3
LOWESS_FRAC = 0.75         # §7.3 (2): locally linear lowess (statsmodels), span 0.75, no robustness iterations;
#                            R's loess, used by Van Calster et al., is locally quadratic (deviations entry 8)
TEST_116 = "test_116"      # §7.4 (6): H1 also without the test slide that shares a case with a training slide

PHIKON_REPO = "owkin/phikon-v2"
PHIKON_REVISION = "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd"


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def meta(self) -> Path:
        return self.data / "meta"

    @property
    def sealed(self) -> Path:
        return self.data / "sealed"

    @property
    def slides(self) -> Path:
        return self.data / "slides"

    @property
    def features(self) -> Path:
        return self.data / "features"

    @property
    def qc(self) -> Path:
        return self.data / "qc"

    @property
    def logs(self) -> Path:
        return self.data / "logs"

    @property
    def docs_data(self) -> Path:
        """docs/data/: the owner's decisions on the data checks (committed, and stamped with the SAP)."""
        return self.root / "docs" / "data"

    @property
    def runs(self) -> Path:
        """runs/: models, predictions and results (git-ignored)."""
        return self.root / "runs"

    @property
    def manifest(self) -> Path:
        return self.meta / "manifest.csv"


def find_root(start: Path | None = None) -> Path:
    env = os.environ.get("CM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("no pyproject.toml above the current directory; set CM_ROOT")


def project_paths(root: Path | None = None) -> Paths:
    return Paths(root or find_root())

# The explainability outputs (SAP §7.7)
GALLERY_TILES = 8          # §7.7: the highest-contributing tiles shown per slide
CLUSTER_K = 8              # §7.7: k-means clusters of the top-contributing tiles
CLUSTER_N_INIT = 10        # §7.7: k-means restarts (seed MASTER_SEED)
CLUSTER_TOP_FRACTION = 0.01   # §7.7: the top 1 % contributing tiles of each CAMELYON16 test slide
CLUSTER_EXAMPLES = 6       # §7.7: the tiles closest to each centroid shown
MAP_ALPHA = 0.55           # contribution maps: opacity of the coloured tiles over the thumbnail

# Label-based checks of the explanations (SAP §7.7)
TUMOUR_TILE_FRACTION = 0.5     # §7.7: a tile is tumour if at least this share of its area is in tumour polygons
EXCLUDED_TILE_FRACTION = 0.5   # §7.7: a tile at least this share inside exclusion polygons is left out
DELETION_TOP_K = (1, 5, 20)    # §7.7: deletion test, the top k tiles removed
DELETION_TOP_FRACTION = (0.01, 0.05)   # §7.7: deletion test, the top 1 % and 5 % (ceil) removed
DELETION_RANDOM_DRAWS = 100    # §7.7: random baseline, draws per case (rng seeded with MASTER_SEED and the slide)
DELETION_RATIO_MIN_RANDOM = 0.01   # §7.7, deviations entry 10: the ratio top / random is reported only when the
#                                    median random drop exceeds this (logit); otherwise it is not defined
NOT_EXHAUSTIVELY_ANNOTATED = ("test_114",)   # §7.7, deviations entry 12: a scored positive slide among these has its
#                                              localisation AUC reported separately, outside the median and IQR
ERROR_CATEGORIES = ("germinal centre", "sinus histiocytes", "capsule or fat", "artefact", "very small deposit",
                    "other")   # §7.7, D14: the author's categories for the false negatives and positives
