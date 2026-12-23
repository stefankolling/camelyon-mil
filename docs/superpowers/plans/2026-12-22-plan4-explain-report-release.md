# Plan 4: explainability, the report, the release and the demo

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The SAP's pre-specified explainability analyses (§7.7), the generated report (§8), the Hugging Face release of model M, and a Gradio demo. All the code is committed before stamp 2, so the stamp's git commit fixes the explainability analyses too.

**Architecture:**
- **`explain.py`:**
  - computes per-tile contributions of the frozen ensemble;
  - draws maps and galleries;
  - runs the label-dependent tests (localisation, deletion, error-review sheets) only behind `evaluate.check_stamp2`.
- **`report.py`:** builds figures and `docs/results.md` from result files only.
- **`package.py`:** writes `release/`.
- **`demo/app.py`:** a Gradio app with a Space mode (browse the CAMELYON16 test slides and score an uploaded region) and a local mode (adds whole-slide scoring).

**Tech Stack:** as Plan 3, plus matplotlib (figures), safetensors (release), and gradio in a `demo` dependency group.

**Spec:** `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md` §6 and §7. `docs/SAP.md` §7.7 and §8 hold where the two differ.

## Global Constraints

Plan 3's Global Constraints hold unchanged: the seal, blinding, the feature reader, outputs under `runs/` and no network in tests. In addition:
- **Annotations:** `CAMELYON16/annotations/test_*.xml` are downloaded, read or stored only after `evaluate.check_stamp2(paths)` passes.
  - The download is a network action, so the controller runs it (`cm explain-eval` does it, and is run by the controller).
  - `qc.read_annotation` keeps refusing test slides. `explain` reads test annotations through its own gated reader, which calls `check_stamp2` first.
- **Label-free work:** contribution maps, galleries and clusters use no label. They are generated after stamp 2 anyway, so no test score is seen before the evaluation.
- **Frozen code:** `stats.py` and `evaluate.py` are frozen by stamp 2. This plan does not modify them.
- **Map colours (SAP §7.7):** red means towards tumour, blue against; matplotlib `RdBu_r`, symmetric around 0.
- **The release and the demo** are built locally only. Uploading to Hugging Face needs the owner's explicit go, as a new Space. Never touch `stefankolling/flowfcg`.
- **Licence:**
  - Phikon-v2 is under Owkin's non-commercial licence. The released weights and the demo are licensed CC BY-NC 4.0, and the card says the features come from Phikon-v2 under its own licence.
  - CAMELYON data are CC0.

## The values

| Name | Value | SAP |
|---|---|---|
| `TUMOUR_TILE_FRACTION` | 0.5 (a tile is tumour if ≥ 50 % of its area is in tumour polygons outside exclusions) | §7.7 |
| `EXCLUDED_TILE_FRACTION` | 0.5 (a tile ≥ 50 % inside exclusion polygons is left out) | §7.7 |
| `DELETION_TOP_K` | (1, 5, 20) | §7.7 |
| `DELETION_TOP_FRACTION` | (0.01, 0.05) | §7.7 |
| `DELETION_RANDOM_DRAWS` | 100, seed `MASTER_SEED` | §7.7 |
| `GALLERY_TILES` | 8 | §7.7 |
| `CLUSTER_K` / `CLUSTER_N_INIT` | 8 / 10, seed `MASTER_SEED` | §7.7 |
| `CLUSTER_TOP_FRACTION` | 0.01 (the top 1 % contributing tiles of each C16-test slide) | §7.7 |
| `CLUSTER_EXAMPLES` | 6 (the tiles closest to each centroid) | §7.7 |
| `ERROR_CATEGORIES` | ("germinal centre", "sinus histiocytes", "capsule or fat", "artefact", "very small deposit", "other") | §7.7, D14 |
| `MAP_ALPHA` | 0.55 | — |

## Tasks

### Task 1: contributions, maps, galleries and clusters (`explain.py` part 1, `cm explain-maps`)

**Files:**
- Create: `src/camelyon_mil/explain.py`, `tests/test_explain.py`
- Modify: `config.py` (the constants above), `cli.py`, `tests/test_cli.py`, `pyproject.toml` / `uv.lock` (`uv add matplotlib`)

**Interfaces (produces):**

```python
def slide_contributions(models: list[ABMIL], h: Tensor) -> dict   # {"contrib" (n,), "attn" (n,) mean of the fold models' weights, "logit" float}; contrib = ensemble_contributions
def write_contributions(paths, arm="M", set_name="c16-test") -> list[Path]   # runs/explain/contrib/<slide_id>.npz with coords0, tile_size0, mpp0, mask_mpp, contrib, attn, logit
def read_contributions(paths, slide_id) -> dict
def contribution_map(h5_path, contrib_npz, out_png) -> Path      # thumbnail + each tile as a filled square at thumbnail scale, RdBu_r, symmetric limit max|contrib|, alpha MAP_ALPHA, a colourbar labelled "contribution to the slide logit (red: towards tumour)"
def gallery(h5_path, contrib_npz, out_png, n=GALLERY_TILES) -> Path   # the n highest-contributing tiles at full resolution (224 px, from tiles_jpeg), 4 × 2 grid, each captioned with its rank and contribution
def clusters(paths, out_png, out_csv) -> dict                     # k-means (sklearn KMeans(n_clusters=8, n_init=10, random_state=MASTER_SEED)) on the phikon_raw vectors of the top 1 % (ceil) contributing tiles of every C16-test slide; out_csv: cluster, slide_id, tile index, distance; out_png: CLUSTER_EXAMPLES tiles per cluster (closest to the centroid), one row per cluster
```

**Scale:** a level-0 pixel maps to `mpp0 / mask_mpp` thumbnail pixels. The thumbnail is stored at the tissue-mask level, whose µm per pixel is the attr `mask_mpp`.

**`cm explain-maps [--arm M]`:**
- refuses unless `check_stamp2` passes;
- writes the contributions, then `runs/explain/maps/<slide>.png`, `runs/explain/galleries/<slide>.png` and the clusters (`runs/explain/clusters.png`, `.csv`);
- prints counts only.

**Tests:**
1. The contributions of `slide_contributions` sum to its logit within 1e-5. Its logit equals `ensemble_logit`.
2. `write_contributions` on a synthetic root writes one file per test slide with matching coords.
3. `contribution_map`: on a synthetic slide whose contributions are positive on the left half and negative on the right, the PNG's left-half tile pixels are redder than blue (R > B) and the right half bluer.
4. `gallery`: the tiles chosen are the top-n by contribution, in order (check via the captions' order or a returned list).
5. `clusters`: on synthetic vectors in 8 well-separated blobs, it recovers 8 clusters with each blob in one cluster, and it is deterministic.
6. `cm explain-maps` refuses before the gate.

### Task 2: localisation, deletion test and error-review sheets (`explain.py` part 2, `cm explain-eval`)

**Interfaces (produces):**

```python
def test_annotation_key(slide_id) -> str                 # "CAMELYON16/annotations/<test_NNN>.xml"; only test_NNN ids
def read_test_annotation(paths, xml_path) -> qc.Annotation   # check_stamp2(paths) first, then parses the ASAP XML with qc's groups (Tumor/_0/_1 tumour, Exclusion/_2 exclusion)
def tile_tumour_fractions(ann, coords0, tile_size0, raster_um=8.0, mpp0) -> tuple[np.ndarray, np.ndarray]   # (tumour fraction, exclusion fraction) per tile, by rasterising the polygons at raster_um µm/px over each tile's box
def localisation(paths, out_csv) -> dict      # per C16-test positive slide (class micro or macro): tile-level AUC (stats.auc) of contrib against tumour tile (fraction ≥ 0.5), tiles ≥ 0.5 in exclusions left out; slides with no tumour tile reported as "no tumour tile"; median and IQR over slides
def deletion_test(paths, out_csv) -> dict     # the true-positive C16-test slides at M's triage threshold: ensemble logit drop when removing the top 1, 5, 20 tiles and the top 1 %, 5 % (ceil) by contribution; random baseline = mean drop over 100 draws (rng default_rng([MASTER_SEED, slide index])) of the same number of tiles; reports per k the median top drop, the median random drop and their ratio
def error_review_sheets(paths, out_dir) -> Path   # one PNG per false negative and false positive of M at triage on C16-test: thumbnail, map, 8 top tiles; plus out_dir/error_review.csv with columns slide_id, error (FN/FP), category (empty), note (empty), for the author to fill with one of ERROR_CATEGORIES
```

Labels come from `evaluate.read_c16_test_labels` and probabilities from `runs/predictions/M.csv` (`c16-test`, `unadapted`); the threshold comes from `runs/M/thresholds.json`.

**`cm explain-eval`:**
- runs `check_stamp2`;
- downloads the C16-test annotations of the positive slides to `data/qc/annotations_test/` with `bucket.download_small`. This is the controller's network command; a 404 is recorded and the slide skipped;
- then runs localisation, the deletion test and the sheets, writing `runs/explain/localisation.csv`, `deletion.csv`, `error_review/` and `runs/explain/explain.json` (the summary numbers).

**Tests:**
1. `test_annotation_key` refuses `tumor_001` and `normal_001`.
2. `read_test_annotation` raises `EvaluationError` before the gate, without opening the file. Test with a nonexistent path: the gate error comes first.
3. `tile_tumour_fractions`:
   - a square polygon covering exactly tiles 0 and 1 gives fractions ≈ 1 for them and 0 elsewhere;
   - an exclusion square inside tile 1 lowers its tumour fraction by its area share.
4. `localisation` on a synthetic slide where contributions equal the tumour fraction gives AUC 1.
5. `deletion_test`:
   - removing the top tiles of a synthetic model whose logit is driven by 3 tiles drops the logit more than random removal;
   - the random baseline is deterministic.
6. `error_review_sheets` writes exactly one sheet per FN and FP, and a CSV with empty categories.

### Task 3: the report (`report.py`, `cm report`)

**Files:** create `src/camelyon_mil/report.py`, `tests/test_report.py`; modify `cli.py`.

**Inputs:** only `runs/results/results.json`, `runs/results/tables/*.csv` (ROC and calibration curves included), `runs/explain/*.json|csv`, the data-validation counts in `docs/data-validation.md`, and `docs/data/c17_split.csv`.

**Outputs:**

1. **Figures in `docs/figures/`**, PNG, 150 dpi:
   - `roc_c16_test.png`: the ROC of M on C16-test with its AUC and 95 % CI in the legend, and the 11 pathologists' anchors. The best pathologist (0.884) and the panel mean (0.810) are drawn as horizontal reference text, not as points;
   - `roc_c17_h2.png`: the same for C17-H2, with each hospital's curve in a lighter line;
   - `calibration_c17.png`: M's lowess calibration curves on C17-held, unadapted, recalibrated and fine-tuned, with their bands and the diagonal;
   - `forest_adaptation.png`: the paired differences of §7.3 (5) for M;
   - `forest_arms.png`: the five arm differences on C16-test and C17-H2;
   - `forest_hospitals.png`: AUC per hospital (C17 centres, C16 centres);
   - `deletion.png`: median logit drop, top against random, per k;
   - copies of 4 example maps and galleries: the 2 highest-scoring true positives and the highest-scoring false positive and false negative, if they exist.
2. **`docs/results.md`**, generated with a "Do not edit" header naming `results.json`'s stamp commit. Its sections:
   - flow of slides and patients;
   - set characteristics;
   - H1 and H2 with decisions;
   - operating points;
   - calibration;
   - patient level;
   - per hospital;
   - adaptation;
   - arms;
   - tumour size;
   - sensitivity analyses;
   - explainability;
   - deviations (from `results.json`'s `deviations` list plus any `allow_code_change` record);
   - software.

   Every number comes from the result files, each with its 95 % CI and the `flagged` mark where set.

**Tests:** on a synthetic `results.json` and tables (written by the test in the documented shape), `cm report`:
- writes every figure (non-empty PNG);
- writes `docs/results.md` with the H1 decision line and the deviations section;
- leaves a section out with a stated reason ("not run") when its input file is missing.

### Task 4: the release (`package.py`, `cm package`)

**Output `release/model-m/`:**
- `fold{k}.safetensors`: model M's 5 unadapted fold models, from `runs/M/fold{k}.pt`;
- `config.json`:
  - the arm and the architecture (in_dim 1024, hidden 512, attention 256, dropout 0.25, gated attention);
  - the encoder (`owkin/phikon-v2` at revision `PHIKON_REVISION`, its CLS token);
  - the tiles (112 µm at 0.5 µm/px, 224 px, min tissue 0.25, `MASK_METHOD` with its parameters);
  - the ensemble rule (mean of fold logits, sigmoid);
  - the triage and flagging thresholds from `thresholds.json`;
  - the pooled CAMELYON17 recalibration (a, b) from `recal.json`, marked optional;
  - the stamp-2 commit;
- `README.md`, the Hugging Face model card:
  - YAML front matter: `license: cc-by-nc-4.0`, `library_name: pytorch`, `tags: [pathology, histology, multiple-instance-learning, camelyon]`;
  - intended use: research triage at 95 % sensitivity, not a medical device;
  - training data;
  - the evaluation numbers, read from `results.json`;
  - limitations: one seed, ITC counted negative, the hospital-mapping assumption, no demographics;
  - licences;
  - citation;
- `inference.py`: a self-contained loader (`load_model_m(dir) -> list[nn.Module]`, `score(features (n,1024)) -> (prob, contributions)`) with no import of `camelyon_mil`.

**Tests:**
1. A round trip: for a synthetic fold set, the safetensors loaded by `inference.py`'s loader give the same logits as the original models, within 1e-6.
2. `config.json` holds the thresholds.
3. The model card renders the numbers from a synthetic `results.json`.

### Task 5: the demo (`demo/app.py`, `cm demo-assets`)

**Files:**
- `demo/app.py`, `demo/requirements.txt` (gradio, torch, transformers, safetensors, pillow, numpy);
- `demo/README.md`, the Space card: `sdk: gradio`, `license: cc-by-nc-4.0`;
- `src/camelyon_mil/demo_assets.py` and `cm demo-assets`.

**`cm demo-assets`:**
- writes `release/space/`: `app.py`, the requirements, the README, `model-m/` (copied from the release) and `assets/`;
- `assets/index.csv` holds `slide_id`, centre, class (public after evaluation; CAMELYON16 is CC0), M's probability, triage decision and the paths;
- per slide it copies three PNGs from `runs/explain/`: the thumbnail (≤ 1024 px), the map and the gallery.

**`app.py`:**
- **Space mode** (default), two tabs:
  1. *Browse*: a table of the 129 slides, sortable by score. Selecting one shows its thumbnail, map, gallery, score, threshold decision and true class.
  2. *Score a region*:
     - the input is an uploaded RGB image of an H&E region and its µm per pixel (default 0.25);
     - it is resampled to 0.5 µm/px and cut into 224 px tiles without overlap;
     - the tiles are encoded with Phikon-v2 on CPU, loaded with `transformers` at `PHIKON_REVISION`, and scored with `inference.py`;
     - it shows the probability, the per-tile contribution overlay and the note "a region, not a slide: the threshold applies to whole slides".
     - Over 400 tiles it refuses, with a message.
- **Local mode** (`--local`): adds a third tab that scores a whole `.tif` on disk with the project's own extraction code (`camelyon_mil.extract` on the raw variant only) and `inference.py`.

**Tests (`tests/test_demo.py`):**
1. The region tiler gives the expected tile count for a 1,000 × 1,000 px image at 0.25 µm/px: it becomes 500 px, which gives 2 × 2 tiles.
2. `score` on stub features matches `inference.py`.
3. `cm demo-assets` on a synthetic release and explain folder writes an `index.csv` with one row per slide.

The app module imports without gradio installed only for its pure functions (the tiler, scoring): gradio is imported inside `main()`.

### Controller steps

1. **Before stamp 2:** finish T1–T5, run the final review, and merge.
2. **After stamp 2 and `cm evaluate`:** run `cm explain-maps`, then `cm explain-eval` (network: the test annotations of positive slides), then `cm report`, `cm package` and `cm demo-assets`.
3. **Error review:** the owner fills `runs/explain/error_review/error_review.csv` (SAP D14: the author is the reviewer). `cm report` shows the category counts once it is filled, and "pending" until then.
4. **The README:** the controller writes `README.md`, a summary with the figures, then commits `docs/figures/`, `docs/results.md`, the README and `docs/tripod-ai-checklist.md`.
5. **Ask the owner** before any upload to Hugging Face, and before any push.
