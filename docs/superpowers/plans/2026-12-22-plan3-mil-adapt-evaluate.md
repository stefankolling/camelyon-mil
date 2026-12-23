# Plan 3: the models, the adaptation, the predictions, stamp 2 and the evaluation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the five arms on CAMELYON16 with 5-fold cross-validation, adapt them to CAMELYON17, write every prediction, freeze it all under stamp 2, and run the SAP's analyses once.

**Architecture:** Five new units:
- `stats.py`: pure statistics;
- `mil.py`: the model, the bags and the training;
- `adapt.py`: recalibration and fine-tuning;
- `predict.py`: frozen scores, without labels;
- `evaluate.py`: the stamp-2 gate, the sealed labels and every SAP analysis.

Each is reached through one `cm` command. Training reads features only through `features.feature_files`. Evaluation reads predictions, never models, and opens the sealed labels only after the stamp-2 gate passes.

**Tech Stack:** Python 3.12, PyTorch (MPS), NumPy, SciPy, h5py, scikit-learn (folds and test oracle), statsmodels (lowess), pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md`. The SAP, `docs/SAP.md` v1.0 (stamped, stamp 1), fixes every value below and holds where the two differ. Section numbers below (§6.3, …) are the SAP's.

## Global Constraints

- **The SAP is binding.** Every number below is quoted from it. A departure is a deviation (SAP §4.4): stop and report it, never improvise.
- **The seal:**
  - Nothing reads `data/sealed/` except `config`, `bucket`, `manifest`, `split` and, new in this plan, `evaluate`. The census test `tests/test_manifest.py::test_only_config_bucket_manifest_and_split_mention_sealed` gains `evaluate.py` and nothing else.
  - `evaluate` opens a sealed file only after `check_stamp2` passes.
  - No agent reads, cats, greps or opens a file under `data/sealed/`, nor `data/meta/c17_adaptation_labels.csv`. Code may read them; tests use synthetic files under `tmp_path`.
- **Blinding:**
  - Never print or write a CAMELYON16 training slide id next to a CAMELYON16 test slide id.
  - Never print a slide-level label or score of a test or held-out slide before `cm evaluate`. Commands print counts and timings only.
  - Never write a pathology case number anywhere.
- **Features:** read only through `features.feature_files(paths, set, ids)`, which enforces `MASK_METHOD` and completeness. The feature names are `phikon_raw`, `phikon_macenko`, `phikon_hed` (shape `(4, n, 1024)`, CAMELYON16 train only) and `resnet50_raw`, all float16 `(n, 1024)` otherwise.
- **Outputs:**
  - Models, predictions and results go to `runs/`, which git ignores. Nothing under `runs/` is committed.
  - `docs/` gets only generated reports, and only in tasks that say so.
- **Network:** no task touches the network. `cm stamp` (stamp 2) is the controller's.
- **Tests:**
  - CPU only (`device="cpu"`), synthetic data, each test under 10 s.
  - The full suite runs with `uv run pytest -q -p no:cacheprovider`, and `uv run ruff check src tests docs/notes` stays clean.
- **Commits:** each ends with the trailers given in the dispatch.
- **Style:** short docstrings that say what and why; constants named in `config.py` (model, training and analysis values) with a comment citing the SAP section.

## The values (all from the SAP; copy verbatim into `config.py` where a task says so)

| Name | Value | SAP |
|---|---|---|
| `MASTER_SEED` | 1 | §6.7 |
| `N_FOLDS` | 5 | §6.4 |
| `INNER_VAL_FRACTION` | 0.15 | §6.4 |
| `HIDDEN_DIM` / `ATTN_DIM` / `DROPOUT` | 512 / 256 / 0.25 | §6.2 |
| `LR` / `WEIGHT_DECAY` | 2e-4 / 1e-5 | §6.3 |
| `MAX_EPOCHS` / `PATIENCE` / `MIN_EPOCHS` | 200 / 20 / 50 | §6.3 |
| `FT_EPOCHS` / `FT_LR` | 10 / 1e-4 | §6.6 |
| `TRIAGE_SENSITIVITY` / `FLAG_SPECIFICITY` | 0.95 / 0.95 | §6.5 |
| `H1_ANCHOR` / `H2_ANCHOR` | 0.884 / 0.810 | §2.2, §7.2 |
| `N_BOOT` / `BOOT_SEED` | 10_000 / 1 | §4.1 |
| `UNDEFINED_FLAG_FRACTION` | 0.01 | §4.1 |
| `H2_CENTRES` | (1, 3, 4) | §3.2 |
| `H2_ALT_CENTRES` | ((0, 3, 4), (0, 1, 4)) | §7.4 (5) |
| `LOWESS_FRAC` | 0.75 | §7.3 (2); R's loess span default, as in Van Calster's val.prob.ci.2 |
| `TEST_116` | "test_116" | §7.4 (6) |

The arms (§6.1):

| Arm | Train features (one version drawn per slide per epoch) | Inference features | Pooling |
|---|---|---|---|
| `M` | `phikon_raw` + the 4 `phikon_hed` views (5 versions) | `phikon_raw` | attention |
| `A-raw` | `phikon_raw` | `phikon_raw` | attention |
| `A-mac` | `phikon_macenko` | `phikon_macenko` | attention |
| `B-mean` | `phikon_raw` + the 4 `phikon_hed` views | `phikon_raw` | mean |
| `B-r50` | `resnet50_raw` | `resnet50_raw` | attention |

Labels:
- **CAMELYON16 train:** `manifest.csv` column `label`; `negative` → 0, `micro` / `macro` → 1.
- **CAMELYON17 slides:** stage `negative` / `itc` → 0 and `micro` / `macro` → 1 (main analysis). ITC → 1 only in the ITC sensitivity analysis.
- **CAMELYON17 patients:** `pN1mi`, `pN1`, `pN2`, `pN3` → 1; `pN0`, `pN0(i+)` → 0 (`split.patient_positive`). In the ITC sensitivity analysis, `pN0(i+)` → 1 as well.

## Order and who runs what

1. **T1** `stats.py` and **T2** `mil.py` (model and bags): disjoint files, so they may run in parallel in two worktrees.
2. **T3** training, cross-validation and `cm train`.
3. **T4** `adapt.py`, `predict.py`, `cm adapt` and `cm predict`.
4. **T5** `evaluate.py`, `cm frozen-files` and `cm evaluate`.
5. **The controller:**
   - as soon as T3 is merged: `cm train --arm all` on the real CAMELYON16 features (no labels of test slides involved);
   - after the CAMELYON17 extraction and T4: `cm adapt --arm all`, then `cm predict --arm all`;
   - after T5 and the final review: merge; `cm stamp stamp2 $(cm frozen-files)`; `cm evaluate`.

---

### Task 1: `stats.py`, the statistics

**Files:**
- Create: `src/camelyon_mil/stats.py`, `tests/test_stats.py`
- Modify: `pyproject.toml` and `uv.lock` (`uv add scikit-learn statsmodels`)

**Interfaces (produces):**

```python
def auc(y: np.ndarray, s: np.ndarray) -> float            # Mann–Whitney, ties count 1/2; nan if a class is empty
def delong(y, s, level=0.95) -> tuple[float, float, float]   # (auc, lo, hi), Sun & Xu 2014 fast DeLong, normal CI clipped to [0, 1]
def stratified_indices(y, n_boot, seed) -> np.ndarray       # (n_boot, n): resample within each class; each row keeps the class counts
def cluster_indices(groups, strata, n_boot, seed) -> list[np.ndarray]   # resample groups (patients) with replacement within each stratum (hospital); each item = the slide indices of the drawn groups, in draw order
def percentile_ci(values, level=0.95) -> tuple[float, float]
def bootstrap(stat, index_sets, *arrays) -> BootResult     # stat(*[a[idx] for a in arrays]) per index set
def triage_threshold(y, p, sensitivity=0.95) -> float
def flagging_threshold(y, p, specificity=0.95) -> float
def sens_spec(y, p, t) -> tuple[float, float]             # positive = p >= t; nan for an empty class
def fit_logistic(x, y, offset=None, slope=True) -> LogisticFit   # Newton–Raphson, no penalty
def calibration(y, p) -> dict                             # {"intercept", "slope", "brier"}; nan where undefined
def lowess_curve(y, p, grid) -> np.ndarray                # statsmodels lowess, frac=0.75, it=0, interpolated on grid
def logit(p) -> np.ndarray                                 # clip to [1e-7, 1 - 1e-7] first
```

```python
@dataclass(frozen=True)
class BootResult:
    point: float          # stat on the full data
    lo: float
    hi: float
    n_undefined: int      # resamples where stat was nan, left out
    flagged: bool         # n_undefined / len(index_sets) > 0.01

@dataclass(frozen=True)
class LogisticFit:
    intercept: float
    slope: float          # 1.0 when slope=False (offset model)
    converged: bool
    separated: bool       # complete or quasi-complete separation: no finite maximum
```

**Exact rules:**
- **`triage_threshold`:** k = ceil(sensitivity · n_pos − 1e-9). It returns the k-th largest score among the positives: the highest t at which at least k positives score ≥ t. For 111 positives, k = 106; for 34, k = 33.
- **`flagging_threshold`:**
  - k = ceil(specificity · n_neg − 1e-9) negatives must score below t. With negatives sorted ascending, it returns `np.nextafter(neg[k-1], np.inf)`: the lowest t at which at least k negatives are below it.
  - For 159 negatives, k = 152.
- **`bootstrap`:** nan statistics are dropped from the interval and counted. The percentiles are `np.percentile(values, [2.5, 97.5])` (linear interpolation).
- **`cluster_indices`:** within each stratum, draw as many groups as the stratum has, with replacement. Uses `np.random.default_rng(seed)`, strata in sorted order, groups in sorted order within a stratum.
- **`stratified_indices`:** `np.random.default_rng(seed)`; classes in sorted order; `rng.choice(idx_of_class, size=len, replace=True)` per class; the row is the concatenation.
- **`fit_logistic`:**
  - The model is logit P(y=1) = a + b·x (+ offset); with `slope=False`, b is fixed at 1 and only a is fitted, with x as the offset.
  - Before fitting, check separation. With a slope: complete or quasi-complete separation if max(x | y=0) ≤ min(x | y=1), or min(x | y=0) ≥ max(x | y=1). If separated, return nan fields, `converged=False`, `separated=True`. The offset model always has a finite maximum when both classes are present.
  - Newton–Raphson from 0: at most 100 iterations, stop when the step's max-abs < 1e-10. Not converged → nan.
- **`calibration`:**
  - intercept = `fit_logistic(logit(p), y, slope=False).intercept` (the calibration-in-the-large, slope fixed at 1);
  - slope = `fit_logistic(logit(p), y).slope`;
  - brier = mean((p − y)²).
- **`lowess_curve`:** `statsmodels.nonparametric.smoothers_lowess.lowess(y, p, frac=0.75, it=0, return_sorted=True)`, then `np.interp(grid, x_sorted, y_sorted)`; grid points outside [min p, max p] give nan.

**Tests (`tests/test_stats.py`), each against an oracle:**
1. `auc` equals `sklearn.metrics.roc_auc_score` on 50 random draws with ties (scores rounded to 1 decimal); nan with one class.
2. `delong`:
   - its AUC equals `auc`;
   - its variance equals an O(m·n) reference written in the test from DeLong's structural components (V10, V01), within 1e-12;
   - on a known case, y = [0,0,0,1,1,1], s = [.1,.4,.35,.8,.7,.9], AUC = 1.0 and the CI is (1.0, 1.0) since the variance is 0.
3. `stratified_indices`: every row has the original class counts; same seed gives the same array; different seeds differ.
4. `cluster_indices`:
   - each item holds whole groups (all slides of a drawn patient, 5 per patient in the fixture);
   - each stratum contributes as many groups as it has;
   - deterministic per seed.
5. `bootstrap`:
   - on a statistic returning nan for 2 % of index sets, `n_undefined` is counted and `flagged` is True;
   - at 0.5 %, `flagged` is False;
   - `lo`/`hi` equal `np.percentile` of the defined values.
6. `triage_threshold`:
   - with 111 positives with distinct scores, exactly 106 positives score ≥ t, and at the next higher positive score only 105 do;
   - with ties at the k-th score, all tied positives count;
   - 34 positives → at most 1 below t.
7. `flagging_threshold`: with 159 negatives, exactly ≥ 152 negatives score < t, and t is the smallest float with that property (`np.nextafter(t, -inf)` leaves only 151 below, when scores are distinct).
8. `fit_logistic`:
   - on 2,000 draws from a known logistic model (a = −0.5, b = 1.7), the estimates are within 0.15 of the truth;
   - they match `sklearn.linear_model.LogisticRegression(penalty=None)` to 1e-5;
   - the offset model matches a direct 1-D maximisation (`scipy.optimize.minimize_scalar` of the log-likelihood) to 1e-6;
   - separated data give `separated=True`.
9. `calibration`: perfectly calibrated draws (y ~ Bernoulli(p), n = 20,000) give an intercept within 0.05 of 0, a slope within 0.05 of 1, and brier = mean(p(1−p)) within 0.005.
10. `lowess_curve`: on calibrated draws, the curve on grid [0.1 … 0.9] lies within 0.06 of the diagonal; grid points outside the range of p are nan.

- [ ] Step 1: `uv add scikit-learn statsmodels`; commit `pyproject.toml` and `uv.lock` with the module.
- [ ] Step 2: Write the tests above; run them and see them fail.
- [ ] Step 3: Implement `stats.py` with module docstring "The SAP's statistics (§4.1, §6.5, §7.3): own code, tested against scikit-learn and against synthetic data with known values (spec §8)".
- [ ] Step 4: Run `uv run pytest tests/test_stats.py -q -p no:cacheprovider` and ruff; then the full suite.
- [ ] Step 5: Commit `feat(stats): AUC, DeLong, the stratified and patient bootstraps, the SAP's thresholds, calibration and lowess`.

---

### Task 2: `mil.py`, the model and the bags

**Files:**
- Create: `src/camelyon_mil/mil.py`, `tests/test_mil.py`
- Modify: `src/camelyon_mil/config.py`. Add the model and training constants of the table: `MASTER_SEED`, `N_FOLDS`, `INNER_VAL_FRACTION`, `HIDDEN_DIM`, `ATTN_DIM`, `DROPOUT`, `LR`, `WEIGHT_DECAY`, `MAX_EPOCHS`, `PATIENCE`, `MIN_EPOCHS`, `FT_EPOCHS` and `FT_LR`. Also add `Paths.runs` (= root / "runs").

**Interfaces (produces):**

```python
@dataclass(frozen=True)
class Arm:
    name: str                 # "M", "A-raw", "A-mac", "B-mean", "B-r50"
    train_features: tuple[str, ...]   # ("phikon_raw", "phikon_hed") etc.: the versions are raw first, then each hed view
    infer_feature: str
    pooling: str              # "attention" | "mean"
    in_dim: int = 1024

ARMS: dict[str, Arm]          # the five arms of the table, in the order M, A-raw, A-mac, B-mean, B-r50

class ABMIL(nn.Module):
    def __init__(self, in_dim=1024, pooling="attention", hidden=HIDDEN_DIM, attn=ATTN_DIM, dropout=DROPOUT): ...
    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]        # h (n, in_dim) → (logit (), weights (n,))
    def contributions(self, h: Tensor) -> Tensor                 # (n,), sums to the logit (eval mode)

def ensemble_logit(models: list[ABMIL], h: Tensor) -> Tensor    # mean of the models' logits (eval mode, no grad)
def ensemble_contributions(models, h) -> Tensor                 # mean of the models' contributions; sums to ensemble_logit

class Bags:
    """Feature bags in memory as float16 CPU tensors: slide_id → tensor, per feature name."""
    @classmethod
    def load(cls, paths, dataset: str, ids: list[str], features: Iterable[str]) -> "Bags"
    def get(self, feature: str, slide_id: str) -> Tensor        # (n, d); phikon_hed → (4, n, d)
    def versions(self, arm: Arm, slide_id: str) -> int          # number of training versions: 5 for M/B-mean, else 1
    def train_version(self, arm: Arm, slide_id: str, v: int) -> Tensor   # v = 0 raw, 1..4 the hed views
    def infer(self, arm: Arm, slide_id: str) -> Tensor
    def drop(self, feature: str) -> None

def c16_train_labels(paths) -> dict[str, int]       # manifest rows c16/train: negative → 0, micro/macro → 1
def c16_train_centres(paths) -> dict[str, int]
```

**The architecture** (CLAM's `CLAM_SB` "small" without instance loss, §6.2; layer for layer):

```python
self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
self.attention_a = nn.Sequential(nn.Linear(hidden, attn), nn.Tanh(), nn.Dropout(dropout))
self.attention_b = nn.Sequential(nn.Linear(hidden, attn), nn.Sigmoid(), nn.Dropout(dropout))
self.attention_c = nn.Linear(attn, 1)
self.classifier = nn.Linear(hidden, 1)
# init as CLAM's initialize_weights: xavier_normal_ on every Linear weight, bias 0
```

The forward pass:
- `x = fc(h)`;
- attention pooling: `w = softmax(attention_c(attention_a(x) * attention_b(x)).squeeze(-1), dim=0)`;
- mean pooling: `w = full(n, 1/n)`; the attention layers exist but are unused;
- `logit = classifier.weight @ (w @ x) + classifier.bias`.

`contributions` returns `w * (x @ classifier.weight.T).squeeze(-1) + w * classifier.bias`. Each tile carries its attention share of the bias, so the sum is the logit exactly: Σw = 1 (SAP §7.7).

**Tests (`tests/test_mil.py`):**
1. Shapes: n = 7 tiles → a scalar logit and weights (7,) that sum to 1.
2. Contributions:
   - in eval mode, `contributions(h).sum()` equals the logit within 1e-5, for both poolings;
   - `ensemble_contributions(...).sum()` equals `ensemble_logit` for 3 models.
3. Mean pooling's weights are all 1/n. Permuting the tiles leaves the logit unchanged, for both poolings.
4. Parameter count for in_dim 1024: equal to the sum of the layer sizes (assert the exact number computed in the test from the layer shapes).
5. `Bags.load`:
   - with synthetic files written by `store.write_slide` under `tmp_path/data/features/c16/`, each with `attrs` holding `mask_method = config.MASK_METHOD`;
   - `get` returns float16 tensors with the file's values;
   - `train_version(arm M, v)` returns raw for v = 0 and hed view v−1 for v ≥ 1;
   - `versions` is 5 for M and 1 for A-raw;
   - loading a file with another mask method raises `features.FeatureSetError`.
6. `c16_train_labels` and `c16_train_centres` read a synthetic manifest, written with `manifest.write_records`.
7. `ARMS` matches the table above exactly.

- [ ] Step 1: Write the tests; see them fail.
- [ ] Step 2: Implement `config.py` additions and `mil.py` (model, ensemble, Bags, labels). Docstring cites SAP §6.1–6.2, §7.7.
- [ ] Step 3: Run the module's tests, ruff, and the full suite.
- [ ] Step 4: Commit `feat(mil): gated ABMIL and mean pooling with exact contributions, the five arms, feature bags`.

---

### Task 3: training, cross-validation, the ensemble, the thresholds, `cm train`

**Files:**
- Modify: `src/camelyon_mil/mil.py`, `src/camelyon_mil/cli.py`, `tests/test_mil.py` (or a new `tests/test_train.py`), `tests/test_cli.py`

**Interfaces (consumes):** Task 1's `triage_threshold`, `flagging_threshold`, `sens_spec`; Task 2's `ABMIL`, `Arm`, `ARMS`, `Bags`, labels.

**Interfaces (produces):**

```python
def make_folds(ids: list[str], labels: dict[str, int], centres: dict[str, int], k=N_FOLDS, seed=MASTER_SEED) -> list[list[str]]
    # StratifiedKFold(n_splits=k, shuffle=True, random_state=seed) on the key f"{label}-{centre}" over ids sorted; returns the outer-test ids of each fold, each sorted
def inner_split(train_ids, labels, fold: int, seed=MASTER_SEED) -> tuple[list[str], list[str]]
    # sklearn train_test_split(sorted ids, test_size=INNER_VAL_FRACTION, stratify=labels, random_state=seed * 100 + fold); returns (fit_ids, val_ids), each sorted

class EarlyStopping:   # CLAM's utils.EarlyStopping, exactly
    def __init__(self, patience=PATIENCE, stop_epoch=MIN_EPOCHS): ...
    def step(self, epoch: int, val_loss: float) -> bool   # True if this epoch's weights are the new best
    stop: bool
    # first call: best. Later: val_loss > best_loss (strictly worse) → counter += 1, and stop when counter >= patience and epoch > stop_epoch; otherwise (val_loss <= best_loss, an equal loss included) best, counter = 0

def train_fold(arm, bags, labels, fit_ids, val_ids, fold, device, max_epochs=MAX_EPOCHS, log=print) -> tuple[dict, list[dict]]
    # → (best state_dict, history rows {epoch, train_loss, val_loss, best})
def train_arm(paths, arm, bags, labels, centres, device, max_epochs=MAX_EPOCHS, log=print) -> dict
    # writes runs/<arm>/fold{k}.pt, history_fold{k}.csv, oof.csv, thresholds.json, folds.csv; returns the thresholds dict
def load_fold_models(paths, arm, prefix="fold") -> list[ABMIL]   # eval mode, CPU
```

**Exact rules:**
- **Epochs:** 0-indexed, as in CLAM.
  - Each epoch draws a permutation of `fit_ids` from `np.random.default_rng([MASTER_SEED, fold, epoch])`.
  - For an arm with 5 versions, the same generator draws each slide's version uniformly from 0–4, after the permutation, in permutation order.
- **Initialisation:** `torch.manual_seed(MASTER_SEED * 1000 + fold)` immediately before the model is built.
- **The step:** one slide per step. Loss = `F.binary_cross_entropy_with_logits(logit, label)`; Adam (lr `LR`, weight decay `WEIGHT_DECAY`); `model.train()` during the epoch.
- **Validation:** after each epoch, in `model.eval()` with no grad: the mean BCE over `val_ids`, on the arm's inference features.
- **EarlyStopping:**
  - CLAM compares `score < best_score` with score = −val_loss: a loss is worse only if it is strictly higher than the best. An equal loss counts as a new best and resets the counter. Implement exactly that;
  - stop when `counter >= PATIENCE and epoch > MIN_EPOCHS`;
  - the weights kept are those of the best epoch (a deep copy of the state dict).
- **Out-of-fold:**
  - each fold's best model scores its outer-test slides on inference features, giving `oof.csv`: `slide_id,fold,logit,prob`, prob = sigmoid(logit), sorted by slide_id;
  - these are training slides only, so this file contains no test id.
- **thresholds.json:**
  - `{"arm", "triage", "flagging", "n_pos", "n_neg", "per_fold": [{"fold", "sensitivity", "specificity"} at the triage threshold on the fold's own OOF slides], "code_commit", "seed"}`;
  - triage and flagging are computed on the pooled OOF probabilities (§6.5).
- **fold{k}.pt:** `{"state_dict", "arm", "fold", "best_epoch", "epochs_run", "code_commit", "torch", "seed"}`. `code_commit` is `gitinfo.git_head(paths.root)`.
- **`cm train --arm {M,A-raw,A-mac,B-mean,B-r50,all} [--max-epochs N] [--device auto|cpu|mps]`:**
  - `auto` uses MPS if available;
  - loads the CAMELYON16 training bags once per feature set and trains the arms in the order M, B-mean, A-raw, A-mac, B-r50;
  - drops `phikon_hed` after B-mean and each other set after its last arm;
  - refuses to overwrite an existing `runs/<arm>/` unless `--force`;
  - logs per fold: epochs run, best epoch, best validation loss, seconds;
  - prints no score of any slide.

**Tests:**
1. `make_folds`:
   - every id lands in exactly one fold;
   - each fold's label × centre counts differ from the others by at most 1;
   - deterministic.
2. `inner_split`:
   - 15 % of a fold's training ids go to validation, stratified (sizes within 1);
   - deterministic per fold;
   - disjoint from fit ids.
3. `EarlyStopping`, on a scripted loss sequence:
   - decreasing to epoch 10, then flat-worse: no stop before epoch 51, and stop at the first epoch with counter ≥ 20 and epoch > 50;
   - an equal loss resets the counter;
   - best is reported on the right epochs.
4. `train_fold` on synthetic separable bags, 24 slides: in the positives, 3 tiles carry +2 on dimension 0; 20 tiles each, d = 16, `in_dim=16`, CPU, `max_epochs=30`:
   - the validation loss falls;
   - the returned state dict is the best epoch's;
   - the history has one row per epoch run;
   - two runs with the same inputs give identical histories on CPU.
5. `train_arm` end to end on a synthetic root with 30 training slides and `max_epochs=5`:
   - writes 5 fold files, `oof.csv` covering every training slide once, and `thresholds.json` whose triage threshold satisfies the rule on the OOF probabilities;
   - `load_fold_models` returns 5 models in eval mode.
6. `cm train` refuses an existing `runs/<arm>/` without `--force` (one line, exit 1).

- [ ] Step 1: Tests; see them fail.
- [ ] Step 2: Implement; docstrings cite SAP §6.3–6.5 and CLAM's `utils/core_utils.py` EarlyStopping.
- [ ] Step 3: Run the tests, ruff and the full suite.
- [ ] Step 4: Commit `feat(mil): training with CLAM's early stopping, stratified 5-fold CV, out-of-fold thresholds, cm train`.

---

### Task 4: adaptation and the frozen predictions (`adapt.py`, `predict.py`, `cm adapt`, `cm predict`)

**Files:**
- Create: `src/camelyon_mil/adapt.py`, `src/camelyon_mil/predict.py`, `tests/test_adapt.py`, `tests/test_predict.py`
- Modify: `src/camelyon_mil/cli.py`, `tests/test_cli.py`

**Interfaces (consumes):** T1 `fit_logistic`, `triage_threshold`, `flagging_threshold`; T2/T3 `ABMIL`, `ARMS`, `Bags`, `load_fold_models`, `ensemble_logit`; `split.SPLIT_CSV`, `split.ADAPT_LABELS`.

**Interfaces (produces):**

```python
def read_split(paths) -> dict[str, tuple[int, str]]        # patient_id → (centre, role), from docs/data/c17_split.csv
def read_adaptation_labels(paths) -> list[dict]           # data/meta/c17_adaptation_labels.csv; checks every row's patient has role "adaptation" in the split, and that every adaptation patient has 5 slides; returns rows {slide_id, patient_id, center, y} with y = stage in {micro, macro}
def recalibrate(logits, y) -> dict                        # {"a", "b", "triage", "flagging", "n_pos", "n_neg"}: pooled logistic fit, thresholds re-derived on sigmoid(a + b·logit)
def recalibrate_per_hospital(logits, y, centres, pooled: dict) -> dict[int, dict]   # per centre {"a", "b", "fallback": bool}; fallback to the pooled a, b when separated or not converged
def fine_tune(models, arm, bags, ids, labels, device, epochs=FT_EPOCHS, lr=FT_LR) -> list[ABMIL]   # each fold model separately, copies
def adapt_arm(paths, arm, bags, device) -> dict           # writes runs/<arm>/recal.json, ft_fold{k}.pt, ft_recal.json, recal_per_hospital.json
def predict_arm(paths, arm, device) -> Path               # writes runs/predictions/<arm>.csv
```

**Exact rules:**
- **The adaptation slides** are the 125 slides of the 25 adaptation patients. Their features come through `feature_files(paths, "c17", ids)`, with the arm's inference feature (raw; Macenko for A-mac; ResNet-50 for B-r50).
- **Recalibration (§6.6, step 2):**
  - fit_logistic(x = the unadapted ensemble logit, y) on the 125 slides, with an intercept and a slope;
  - the recalibrated probability is sigmoid(a + b·logit);
  - the thresholds are `triage_threshold` and `flagging_threshold` on the recalibrated probabilities of the 125 slides;
  - if the pooled fit is separated or does not converge, stop with an error. It is not expected with 34 positives; a fallback would be a deviation.
- **Fine-tuning (§6.6, step 3):**
  - each fold model is copied and trained for exactly `FT_EPOCHS` epochs on the 125 slides;
  - Adam at `FT_LR` with `WEIGHT_DECAY`, one slide per step, `model.train()`;
  - order from `np.random.default_rng([MASTER_SEED, 100 + fold, epoch])`, `torch.manual_seed(MASTER_SEED * 1000 + 100 + fold)` before the copy;
  - inference features only, with no augmentation and no early stopping;
  - then recalibrate the fine-tuned ensemble on the same 125 slides, giving `ft_recal.json`.
- **Per-hospital recalibration** (§7.4, 2):
  - for each centre, fit on its 25 adaptation slides, for both stages (`recal_per_hospital.json`: `{"recalibrated": {centre: …}, "fine_tuned": {centre: …}}`);
  - pooled thresholds are kept: the per-hospital fit changes the probabilities only;
  - `fallback: true` where the fit was separated or did not converge.
- **`predict_arm`** writes `runs/predictions/<arm>.csv` with columns `slide_id,set,stage,logit,prob,fold_logits`. `fold_logits` holds the 5 values separated by `;`. One row per slide and stage:
  - `set=c16-test`, `stage=unadapted`: the 129 test slides, ensemble of `fold*.pt`, prob = sigmoid(logit);
  - `set=c17-held`, `stage=unadapted`: the held-out slides;
  - `set=c17-held`, `stage=recalibrated`: logit as unadapted, prob = sigmoid(a + b·logit) with `recal.json`;
  - `set=c17-held`, `stage=fine-tuned`: the logit of the `ft_fold*.pt` ensemble, prob with `ft_recal.json`;
  - `set=c17-adapt`, the same three stages, for the record.
- **Failures:** a slide whose feature file is missing gets no row, and `predict_arm` logs the count (a technical failure, §5.6). An excluded patient's slides get no row. Rows are sorted by set, stage, slide_id.
- **Labels:** the predictions file holds no label, and the commands print counts only.
- **`cm adapt --arm …|all [--device …] [--force]`** and **`cm predict --arm …|all [--device …] [--force]`** refuse to overwrite their outputs without `--force`.

**Tests:**
1. `read_adaptation_labels`:
   - on synthetic `c17_split.csv` and labels files under `tmp_path`, maps the stages to y;
   - raises if a label row's patient is not an adaptation patient, or if an adaptation patient lacks a slide.
2. `recalibrate`:
   - on synthetic logits from a miscalibrated model (true a = 0.8, b = 0.6, n = 4,000), recovers them within 0.1;
   - the thresholds obey the rules on the recalibrated probabilities;
   - a separated input raises.
3. `recalibrate_per_hospital`: a separated hospital gets `fallback: true` with the pooled values; the others are fitted.
4. `fine_tune`:
   - returns new models; the originals' weights are unchanged;
   - exactly `epochs × len(ids)` optimiser steps (count via a hook or a wrapped optimiser);
   - deterministic on CPU.
5. `predict_arm`, end to end on a synthetic root (tiny trained fold files written by the test, synthetic c16 test and c17 feature files, a split file and recal JSONs):
   - every expected (set, stage, slide) row is present exactly once;
   - recalibrated prob = sigmoid(a + b·logit);
   - a missing c17 feature file gives a missing row and a logged count;
   - the file contains no label column.

- [ ] Step 1: Tests; see them fail.
- [ ] Step 2: Implement; docstrings cite SAP §6.6, §7.4 (2), §5.6.
- [ ] Step 3: Run the tests, ruff and the full suite.
- [ ] Step 4: Commit `feat(adapt): pooled and per-hospital recalibration, fine-tuning, frozen predictions (cm adapt, cm predict)`.

---

### Task 5: `evaluate.py`, the stamp-2 gate and every SAP analysis (`cm frozen-files`, `cm evaluate`)

**Files:**
- Create: `src/camelyon_mil/evaluate.py`, `tests/test_evaluate.py`
- Modify:
  - `src/camelyon_mil/config.py`: the analysis constants, `TRIAGE_SENSITIVITY`, `FLAG_SPECIFICITY`, `H1_ANCHOR`, `H2_ANCHOR`, `N_BOOT`, `BOOT_SEED`, `UNDEFINED_FLAG_FRACTION`, `H2_CENTRES`, `H2_ALT_CENTRES`, `LOWESS_FRAC` and `TEST_116`. Wire T1/T3/T4's literals to them if they used defaults.
  - `src/camelyon_mil/cli.py`, `tests/test_cli.py`.
  - `tests/test_manifest.py`: the census set gains `"evaluate.py"`.

**Interfaces (produces):**

```python
STAMP2 = "stamp2"
EVAL_CODE = ("src/camelyon_mil/evaluate.py", "src/camelyon_mil/stats.py")
def frozen_files(paths) -> list[str]     # repo-relative, sorted: runs/<arm>/{fold*.pt, ft_fold*.pt, thresholds.json, recal.json, ft_recal.json, recal_per_hospital.json, oof.csv} for every arm, runs/predictions/*.csv, uv.lock
def check_stamp2(paths, allow_code_change: str | None = None) -> dict
    # raises EvaluationError unless: stamps/stamp2/MANIFEST.txt and .ots exist; stamp.verify is clean; the manifest lists exactly frozen_files(paths) (no frozen file unstamped, none missing); every arm of ARMS has its files; EVAL_CODE is unchanged between the manifest's git commit and the working tree (git diff --quiet <commit> -- EVAL_CODE). With allow_code_change="<reason>", a changed EVAL_CODE is allowed and recorded: returns {"stamp_commit", "code_changed": bool, "reason", "diffstat"}
def read_c16_test_labels(paths) -> dict[str, tuple[int, str, int]]   # slide_id → (y, class, centre); class in negative/micro/macro
def read_c17_labels(paths) -> tuple[dict[str, str], dict[str, str]]  # (slide stage by slide_id, patient stage by patient_id)
def run(paths, allow_code_change=None, n_boot=N_BOOT) -> dict         # check_stamp2 first, then everything below; writes runs/results/results.json and runs/results/tables/*.csv; returns the dict
```

**The analyses** (all from the predictions files plus the sealed labels):

1. **Analysis sets.** C16-test: 129 slides. C17-held: held-out patients' slides. C17-H2: C17-held in `H2_CENTRES`. Missing predictions are technical failures: they are counted per set, and the worst case of item 9 applies.
2. **Resample indices, one set per analysis set, reused by every model and statistic:**
   - C16-test: `stratified_indices(y, n_boot, BOOT_SEED)`.
   - C17-held: `cluster_indices(patient, centre, n_boot, BOOT_SEED)` over the slides with predictions.
   - Statistics on a subset (C17-H2, one hospital, C16-test one centre, micro only) are computed on each resample restricted to that subset's slides. This keeps them paired.
   - Patient-level statistics resample patients with the same draw: the C17-held patient draw, mapped to patients.
3. **H1** (§7.2): `auc` of M unadapted on C16-test with its bootstrap CI.
   - `met = lo > H1_ANCHOR`.
   - DeLong's CI alongside (§7.4, 3).
4. **H2:** only if H1 is met. AUC of M unadapted on C17-H2, with the patient-bootstrap CI.
   - `met = lo > H2_ANCHOR`.
   - If H1 is not met, H2 is reported as `"not tested"` with its estimate labelled descriptive.
   - Alongside: a slide-level bootstrap CI that ignores patients (`stratified_indices` on C17-H2, §7.4, 3).
5. **Descriptive (§7.3)**, for every arm and stage where it applies:
   - (1) sensitivity and specificity at triage and flagging. Thresholds: unadapted from `thresholds.json`; recalibrated from `recal.json`; fine-tuned from `ft_recal.json`.
   - (2) calibration (intercept, slope, Brier), with CIs; the lowess curve on a grid of 101 points from 0 to 1, with a pointwise 95 % band from the same resamples (`tables/calibration_curves.csv`).
   - (3) patient level on C17-held: AUC, and sensitivity and specificity at triage.
     - The patient score is the max of the 5 node probabilities. A patient is flagged if any node is ≥ the threshold, which equals max ≥ t.
     - A patient with a failed node uses their remaining nodes.
   - (4) per hospital: each C17 centre, and C16-test centre 0 and centre 1. AUC, sensitivity and specificity.
   - (5) adaptation: paired differences, recalibrated − unadapted and fine-tuned − unadapted (and fine-tuned − recalibrated), on C17-held and C17-H2. Covers AUC, sensitivity and specificity at triage, intercept, slope and Brier. Model M is in the main table; the other arms go to an appendix table.
   - (6) arms: the paired AUC differences M − A-raw, A-mac − A-raw, A-mac − M, M − B-mean and A-raw − B-r50, unadapted, on C16-test and C17-H2, with each arm's own AUC.
   - (7) tumour size: sensitivity at triage among micro and among macro (C16-test: class; C17-held: slide stage).
6. **ITC positive** (§7.4, 1): for C17 slides, positive includes `itc`; for patients, positive includes `pN0(i+)`. M at every stage: AUC, sensitivity and specificity at triage, at slide and at patient level.
7. **Per-hospital recalibration** (§7.4, 2): M's recalibrated and fine-tuned stages, with each centre's probabilities from `recal_per_hospital.json`. Calibration, sensitivity and specificity at the pooled thresholds, per hospital and pooled; fallback centres listed.
8. **Hospital mapping** (§7.4, 5): M unadapted, AUC on C17-held restricted to each of `H2_ALT_CENTRES`, with the patient bootstrap.
9. **Worst case** (§7.4, 4; §7.6): when any analysis set has failures, recompute H1 and H2 with failed positives scored −inf (logit) / 0 (prob) and failed negatives +inf / 1. Otherwise record `"no technical failures"`.
10. **test_116** (§7.4, 6): H1 without `TEST_116`, with its own `stratified_indices(..., BOOT_SEED)`.
11. **Output:**
    - `results.json` holds every number with its CI, n_undefined, flagged, the counts per set and class, the stamp info from `check_stamp2`, the code commit, `n_boot` and the date;
    - `tables/*.csv` hold the same numbers flat: one row per (analysis, arm, stage, set, statistic);
    - `cm evaluate` prints the H1 and H2 decisions and the paths. Before this command nothing shows a result.

**`cm frozen-files`** prints `frozen_files(paths)` one per line. The controller runs `cm stamp stamp2 $(uv run cm frozen-files)`.

**`cm evaluate [--allow-code-change REASON] [--n-boot N]`**:
- refuses (`EvaluationError`, one line, exit 1) before the gate passes;
- `--n-boot` exists for tests and dry runs only, and records itself in `results.json`;
- refuses to overwrite `runs/results/results.json` (the evaluation is one run, §3.6) unless `--force`, which records `"rerun": true` and the reason in `results.json`.

**Tests (all synthetic, under `tmp_path`, with a real `git init` repo for the gate):**
1. `frozen_files` lists exactly the expected paths for a synthetic `runs/`.
2. `check_stamp2`:
   - passes on a stamp made with `stamp.create(..., run_ots=False)` plus a dummy `.ots` file;
   - fails with a missing `.ots`;
   - fails with a changed model file (hash), an unstamped extra `runs/M/fold5.pt`, and a missing arm;
   - fails with `evaluate.py` changed after the stamp commit, which passes with `allow_code_change` and records it.
3. `read_c16_test_labels` and `read_c17_labels` are never called before the gate: `run` on a failing gate raises without opening the sealed files. Test by putting no sealed files at all and checking the gate's error comes first.
4. An end-to-end `run` with `n_boot=200` on synthetic predictions and labels for all 5 arms:
   - H1 point estimate = `auc` on C16-test;
   - H2 is "not tested" when H1 fails (scores made random), and decided when H1 passes;
   - the patient-level AUC uses the max node score;
   - C17-H2 statistics use only centres 1, 3, 4;
   - the test_116 analysis has 128 slides;
   - every arm-difference is computed on the same resamples (re-compute one difference by hand from the index sets);
   - the worst case is recorded as "no technical failures" when none, and changes H1 when a positive C16-test slide's prediction is removed.
5. The census test passes with `evaluate.py` added.
6. `cm evaluate` refuses a second run without `--force`.

- [ ] Step 1: Tests; see them fail.
- [ ] Step 2: Implement; the module docstring states the rule "the one reader of the sealed test labels; it opens them only after check_stamp2 passes (SAP §1, Stamps)".
- [ ] Step 3: Run the tests, ruff and the full suite.
- [ ] Step 4: Commit `feat(evaluate): the stamp-2 gate, the sealed labels and the SAP's analyses (cm frozen-files, cm evaluate)`.

---

### Controller steps (after the tasks)

1. **Train:** `uv run cm train --arm all` (MPS), logging to `data/logs/train.out`. Afterwards check:
   - every arm has 5 folds;
   - the OOF AUC on the training slides is sane (training labels only; printed as one number per arm: allowed, it is development data);
   - the thresholds file.
2. **When the CAMELYON17 extraction is complete (500/500 or failures recorded):**
   - `uv run cm adapt --arm all`;
   - `uv run cm predict --arm all`.
3. **Final review, then merge.** Run the final whole-branch review, then merge into local `main`.
4. **Stamp 2:** `uv run cm stamp stamp2 $(uv run cm frozen-files)`, then commit `stamps/stamp2/`.
5. **Evaluate:** `uv run cm evaluate`, logging to `data/logs/evaluate.out`. Ledger the H1 and H2 decisions.
6. **Upgrade the proof:** `uv run cm stamp-upgrade stamp2` after ≥ 3 h, then commit.
7. **Memory:** update `project-stratifai-showcase.md`.
