# Plan 2: the analysis plan, the CAMELYON17 split, the data checks and stamp 1

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Settle everything the statistical analysis plan (SAP) depends on before any model is trained, and time-stamp it:
- seal the CAMELYON17 labels;
- probe the CAMELYON17 slides: their metadata and tissue-mask level, about 1–3 GB;
- decide which hospital each `center` index is;
- find near-duplicate slides;
- measure the tinted glass;
- draw the patient split;
- generate the data-validation report;
- write the SAP with the owner;
- stamp it with OpenTimestamps.

**Architecture:**
- **New modules, each with one job:** one per data check (`probe`, `hospitals`, `overlap`, `glass`), plus `split`, `validation` (the report) and `stamp`. Each is reached through one `cm` subcommand.
- **Evidence from checks:** the checks write CSVs into `data/qc/`. The owner's decisions are written as small, committed CSVs in `docs/data/`, which the split and the report read.
- **Sealing:** the held-out labels never leave `data/sealed/`. `split.py` is their only reader before stamp 2.
- **Owner checkpoints:** the SAP and the three decisions (hospital mapping, duplicates, tinted glass) are not dispatched to subagents. They are controller checkpoints, worked out with the owner.

**Tech Stack:**
- Python 3.12 with `uv`.
- numpy, scipy, scikit-image, Pillow, tifffile and OpenSlide (all already locked).
- `opentimestamps-client` is new (Task 9).
- pytest and ruff.

**Spec:** `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md`. The parts that bind this plan are:
- §4.2: the `split` and `manifest` units;
- §4.5: the data checks, and *Reading the features*;
- §5: the analysis plan;
- §9: step 2;
- §11: risks.

The plan argues from the spec. Where they conflict, the spec wins.

## Global Constraints

### Repository
- **Location:** `~/Coding/camelyon-mil`. Local git only: **never push**.
- **Branch:** `feat/plan2-sap-split-checks`, off local `main`.
- **Commit trailers:** every commit ends with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_016xQksCxmJ9Yr44RHqwHYgi
  ```
  In the commit commands below, `-m "<trailers>"` stands for these two lines.
- **Tests and lint:**
  - Fast tests: `uv run pytest -q -m "not model and not network"`.
  - Lint: `uv run ruff check src tests docs/notes`. Line length 120, rules E F I B UP. Tests are named plain `test_...`.

### Sealed data
- **No agent ever reads, cats, greps or opens a file under `data/sealed/`.** Code may: `manifest.py` and `bucket.py` write there, and `split.py` reads `data/sealed/c17_labels.csv`. No other module may contain the word "sealed", not even in a docstring: the census test `tests/test_manifest.py::test_only_config_bucket_and_manifest_mention_sealed` enforces this.
- **Annotations:**
  - Never request or read a CAMELYON17 annotation (`CAMELYON17/annotations/…`); any one could belong to a held-out patient.
  - Never request or read a CAMELYON16 test annotation or test mask (`CAMELYON16/annotations/test_*`, `CAMELYON16/masks/test_*`).
- **Labels:** no slide-level label of a CAMELYON16 test slide or a CAMELYON17 held-out slide is read before stamp 2. Aggregate counts (numbers of patients or slides per class) are not labels; the SAP's precision statement needs them. A count over one or a few patients would be their label: the excluded patients' class counts stay blank.

### Feature files
- **Reader rule (spec §4.5):** every consumer of feature files reads them through `features.feature_files` (Task 1). That means `data/features/<set>/*.h5`, never recursively, and every file has `mask_method == config.MASK_METHOD`.

### Network, decisions and outputs
- **Network:** only the controller runs a command that talks to the bucket (`cm metadata`, `cm probe`) or to the OpenTimestamps calendars (`cm stamp`, `cm stamp-upgrade`). Tests never use the network: they use the local server in `tests/helpers.py`.
- **Owner decisions:** the owner decides the hospital mapping, the duplicates, the tinted-glass question and every SAP choice. A controller checkpoint presents the evidence and the options, with a recommendation, and records the answer. A subagent never decides them.
- **Images for the owner:** shown with `open` (Preview).
- **Scratch files:** go in the session scratchpad, never `/tmp`.

### While a probe runs
- `cm probe` is running from a module set it imported at start. Until it ends, do not edit `probe.py`, `sparse.py`, `fetch.py`, `slide.py`, `tissue.py`, `tifflayout.py`, `store.py` or `config.py`.
- New modules and `cli.py` may be edited: `cli.py` is already loaded.

### Shared machine
This MacBook is also the CI runner:
- never start, stop or resize Colima;
- never stop Gradle daemons;
- toggle Wi-Fi only when no `Runner.Worker` process runs.

---

## File map

| File | New/changed | Job |
|---|---|---|
| `src/camelyon_mil/features.py` | new (T1) | the reader rule: `feature_files(paths, set, ids)` |
| `src/camelyon_mil/config.py` | changed (T1, T7) | `Paths.docs_data`; `SPLIT_SEED`, `N_ADAPT_PER_CENTRE` |
| `src/camelyon_mil/bucket.py`, `manifest.py` | changed (T2) | CAMELYON17's `stages.csv` and labels go to `data/sealed/` |
| `src/camelyon_mil/sparse.py` | changed (T3) | `fetch_coarse`: the TIFF metadata, plus the pages from the mask level down |
| `src/camelyon_mil/probe.py` | new (T3) | per slide: `data/qc/probe/<set>/<id>.json`, and for c17 `<id>.npz` (mask-level image and mask) |
| `src/camelyon_mil/hospitals.py` | new (T4) | scanner signatures per centre; CAMELYON17 centres matched against CAMELYON16 centres |
| `src/camelyon_mil/overlap.py` | new (T5) | perceptual hashes; near-duplicate candidates |
| `src/camelyon_mil/glass.py` | new (T6) | glass level and mask fraction; a candidate guard, evaluated only |
| `src/camelyon_mil/split.py` | new (T7) | the patient split; the only reader of the CAMELYON17 labels |
| `src/camelyon_mil/gitinfo.py` | new (T8) | `git_head`, `tracked_changes`, `is_tracked` |
| `src/camelyon_mil/validation.py` | new (T8) | `docs/data-validation.md` |
| `src/camelyon_mil/stamp.py` | new (T9) | `stamps/<name>/MANIFEST.txt` and its OpenTimestamps proof |
| `src/camelyon_mil/cli.py` | changed (T3–T9) | `probe`, `qc-hospitals`, `qc-overlap`, `qc-glass`, `split`, `data-report`, `stamp`, `stamp-verify`, `stamp-upgrade` |
| `docs/data/hospital-mapping.csv` | new (checkpoint C) | the owner's mapping of centre index to hospital, and the H2 set |
| `docs/data/c17_duplicates.csv` | new (checkpoint D) | the owner's verdict on each duplicate candidate |
| `docs/data/c17_split.csv` | new (checkpoint F) | patient_id, center, role, note. No label |
| `docs/SAP.md` | new (T10) | the statistical analysis plan |
| `stamps/stamp1/` | new (T11) | `MANIFEST.txt` and `MANIFEST.txt.ots` |

Execution order:
- T1 → T2 → checkpoint A → T3 → checkpoint B (the probes run; T4–T6 are written meanwhile) → T4 → T5 → T6;
- then checkpoints C, D and E (owner) → T7 → checkpoint F → T8 → T9;
- then the final whole-branch review (SDD) → T10 (SAP, with the owner) → T11 (stamp 1) → merge into local `main` with the owner's go.

---

### Task 1: The feature reader rule

**Files:**
- Create: `src/camelyon_mil/features.py`
- Modify: `src/camelyon_mil/config.py` (the `Paths` class)
- Test: `tests/test_features.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `store.is_complete(path) -> bool` and `store.read_attr(path, key, default=None)` (decoded from JSON). `config.MASK_METHOD`, `config.Paths`.
- Produces:
  - `features.FeatureSetError(RuntimeError)`.
  - `features.feature_files(paths: Paths, dataset: str, ids: Iterable[str] | None = None) -> dict[str, Path]`, keyed by slide_id and sorted.
  - `Paths.docs_data -> Path`, which is `<root>/docs/data`.

- [ ] **Step 1: Write the failing tests**

`tests/test_features.py`:

```python
import json

import h5py
import pytest

from camelyon_mil import config, features


def _h5(path, mask_method=config.MASK_METHOD, complete=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = complete
        if mask_method is not None:
            f.attrs["mask_method"] = json.dumps(mask_method)     # store.write_slide stores attrs as JSON
    return path


@pytest.fixture
def paths(tmp_path):
    return config.project_paths(tmp_path)


def test_returns_the_files_of_the_set_by_slide_id_never_superseded_or_nested_ones(paths):
    c16 = paths.features / "c16"
    b, a = _h5(c16 / "tumor_002.h5"), _h5(c16 / "normal_001.h5")
    _h5(paths.features / "superseded" / "c16" / "tumor_003.h5", mask_method="otsu_16um")
    _h5(c16 / "smoke" / "tumor_108.h5", mask_method="otsu_16um")
    (c16 / "failures.csv").write_text("slide_id\n")
    got = features.feature_files(paths, "c16")
    assert got == {"normal_001": a, "tumor_002": b}
    assert list(got) == ["normal_001", "tumor_002"]


def test_a_file_made_with_another_tissue_mask_is_an_error_naming_it(paths):
    _h5(paths.features / "c16" / "normal_001.h5")
    _h5(paths.features / "c16" / "normal_002.h5", mask_method="otsu_16um")
    _h5(paths.features / "c16" / "normal_003.h5", mask_method=None)
    with pytest.raises(features.FeatureSetError) as e:
        features.feature_files(paths, "c16")
    msg = str(e.value)
    assert "normal_002.h5" in msg and "otsu_16um" in msg
    assert "normal_003.h5" in msg and "not recorded" in msg
    assert "normal_001" not in msg


def test_an_incomplete_file_is_an_error(paths):
    _h5(paths.features / "c17" / "patient_000_node_0.h5", complete=False)
    with pytest.raises(features.FeatureSetError, match="patient_000_node_0.h5: incomplete"):
        features.feature_files(paths, "c17")


def test_ids_pick_exactly_those_slides_and_a_missing_one_is_an_error(paths):
    c16 = paths.features / "c16"
    a = _h5(c16 / "normal_001.h5")
    _h5(c16 / "normal_002.h5")
    assert features.feature_files(paths, "c16", ids=["normal_001"]) == {"normal_001": a}
    with pytest.raises(features.FeatureSetError, match="normal_009.h5: missing"):
        features.feature_files(paths, "c16", ids=["normal_001", "normal_009"])


def test_a_bad_file_outside_ids_is_still_an_error(paths):
    _h5(paths.features / "c16" / "normal_001.h5")
    _h5(paths.features / "c16" / "normal_002.h5", mask_method="otsu_16um")
    with pytest.raises(features.FeatureSetError, match="normal_002.h5"):
        features.feature_files(paths, "c16", ids=["normal_001"])


def test_an_absent_folder_gives_no_files(paths):
    assert features.feature_files(paths, "c17") == {}
```

Append to `tests/test_config.py`:

```python
def test_docs_data_is_under_docs(tmp_path):
    assert config.project_paths(tmp_path).docs_data == tmp_path / "docs" / "data"
```

(If `tests/test_config.py` does not import `config` under that name, add `from camelyon_mil import config`.)

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_features.py tests/test_config.py`
Expected: FAIL. `features` cannot be imported, and `Paths` has no `docs_data`.

- [ ] **Step 3: Implement**

`src/camelyon_mil/features.py`:

```python
"""The feature files a consumer reads (spec §4.5, *Reading the features*).

Every consumer of the feature files (the data checks, mil, adapt, explain) reads them through feature_files: the
files directly in data/features/<set>/, each complete and made with config.MASK_METHOD. data/features/superseded/
holds the files of earlier tissue masks and is never read. A file that breaks the rule is an error, not skipped: a
run that mixed two masks, or read a half-written file, would be wrong without a sign."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .config import MASK_METHOD, Paths
from .store import is_complete, read_attr


class FeatureSetError(RuntimeError):
    """data/features/<set>/ is not a set a consumer may read; the message names every offending file."""


def feature_files(paths: Paths, dataset: str, ids: Iterable[str] | None = None) -> dict[str, Path]:
    """slide_id → data/features/<dataset>/<slide_id>.h5, sorted by slide_id.

    Raises FeatureSetError if any file there is incomplete or was made with a tissue mask other than
    config.MASK_METHOD (every file is checked, also with ids), or, with ids, if one of those slides has no file. With
    ids the result holds exactly those slides."""
    folder = paths.features / dataset
    files = {p.stem: p for p in sorted(folder.glob("*.h5"))}     # not recursive: superseded/ and smoke/ stay out
    problems = []
    for p in files.values():
        if not is_complete(p):
            problems.append(f"{p.name}: incomplete")
        elif (method := read_attr(p, "mask_method")) != MASK_METHOD:
            problems.append(f"{p.name}: tissue mask {method or 'not recorded'}, not {MASK_METHOD}")
    if ids is not None:
        want = sorted(set(ids))
        problems += [f"{sid}.h5: missing" for sid in want if sid not in files]
        files = {sid: files[sid] for sid in want if sid in files}
    if problems:
        raise FeatureSetError(f"{folder}: " + "; ".join(problems))
    return files
```

In `src/camelyon_mil/config.py`, add this to `Paths`, after `logs`:

```python
    @property
    def docs_data(self) -> Path:
        """docs/data/: the owner's decisions on the data checks (committed, and stamped with the SAP)."""
        return self.root / "docs" / "data"
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_features.py tests/test_config.py && uv run ruff check src tests`
Expected: all pass; ruff clean.

- [ ] **Step 5: Check it on the real feature files**

Run: `uv run python -c "from camelyon_mil import config, features; print(len(features.feature_files(config.project_paths(), 'c16')))"`
Expected: `399`.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/features.py src/camelyon_mil/config.py tests/test_features.py tests/test_config.py
git commit -m "feat(features): the reader rule, feature_files: features/<set>/*.h5 of the current tissue mask only" -m "<trailers>"
```

---

### Task 2: Seal the CAMELYON17 labels

**Context:** today, `cm metadata` puts CAMELYON17's `stages.csv` into `data/meta/raw/`, and the manifest puts every CAMELYON17 label into `data/meta/c17_labels.csv`. Both are open. From now on:
- both go to `data/sealed/`, as CAMELYON16's `reference.csv` already does;
- any stale open copy is deleted without being read;
- `split.py` (Task 7) passes on only the adaptation patients' labels.

**Files:**
- Modify: `src/camelyon_mil/bucket.py` (docstring, `SEALED_KEYS`)
- Modify: `src/camelyon_mil/manifest.py` (docstring, `build_and_write`, new `check_written`)
- Test: `tests/test_manifest.py`, `tests/test_bucket.py`

**Interfaces:**
- Produces:
  - `manifest.STAGES = "CAMELYON17_stages.csv"` and `manifest.C17_LABELS = "c17_labels.csv"`.
  - `manifest.check_written(paths: Paths) -> list[str]`: `check_counts` run on the files `build_and_write` wrote.
  - The labels file becomes `data/sealed/c17_labels.csv`, with columns `slide_id,level,stage,center`. Patient rows have `level == "patient"` and a pN stage; slide rows have `level == "slide"`.

- [ ] **Step 1: Change the tests first**

In `tests/test_manifest.py`, `test_build_and_write_creates_the_three_files`, replace the stages and labels lines:

```python
    (paths.sealed / "raw" / "CAMELYON17_stages.csv").write_text(stages.read_text())
```

in place of `(raw / "CAMELYON17_stages.csv").write_text(stages.read_text())`, and

```python
    assert (paths.sealed / "c17_labels.csv").exists()
    assert not (paths.meta / "c17_labels.csv").exists()
```

in place of `assert (paths.meta / "c17_labels.csv").exists()`.

In `test_no_test_label_reaches_meta`, make three changes:
- Before `bucket.fetch_metadata(...)`, add stale open copies of the CAMELYON17 labels. They must be deleted unread:
  ```python
  stale_stages = paths.meta / "raw" / "CAMELYON17_stages.csv"
  stale_labels = paths.meta / "c17_labels.csv"
  for f in (stale_stages, stale_labels):
      f.write_text("patient_000.zip,pN1mi,3\n")
      os.chmod(f, 0)
  ```
- Replace the final set assertion with:
  ```python
  assert not stale_stages.exists() and not stale_labels.exists()
  assert {f.name for f in files} >= {"bucket.csv", "manifest.csv", "CAMELYON16_checksums.md5"}
  assert "c17_labels.csv" not in {f.name for f in files}
  for f in files:                                       # no CAMELYON17 label is left open
      assert "pN1mi" not in f.read_text(errors="replace"), f
  ```
- Move `files = [...]` so that it is computed after `build_and_write`. It is already there in the current test; keep it there.

Add a test:

```python
def test_check_written_checks_the_files_build_and_write_wrote(tmp_path):
    paths = project_paths(tmp_path)
    listing, reference, stages, c16, c17 = _fixture_files(tmp_path / "src")
    (paths.meta / "raw").mkdir(parents=True)
    (paths.sealed / "raw").mkdir(parents=True)
    (paths.meta / "bucket.csv").write_text(listing.read_text())
    (paths.sealed / "raw" / "CAMELYON16_evaluation_reference.csv").write_text(reference.read_text())
    (paths.sealed / "raw" / "CAMELYON17_stages.csv").write_text(stages.read_text())
    (paths.meta / "raw" / "CAMELYON16_checksums.md5").write_text(c16.read_text())
    (paths.meta / "raw" / "CAMELYON17_checksums.md5").write_text(c17.read_text())
    written = manifest.build_and_write(paths)
    assert written and manifest.check_written(paths) == written   # the tiny fixture has count problems
```

`tests/test_bucket.py` needs no edit: its loop over `bucket.SEALED_KEYS` covers the new key. Run it anyway in Step 2.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_manifest.py tests/test_bucket.py`
Expected:
- `test_no_test_label_reaches_meta` fails: `c17_labels.csv` is still written to meta, and the stale copies survive.
- `test_build_and_write_creates_the_three_files` and `test_check_written…` fail.

- [ ] **Step 3: Implement**

In `src/camelyon_mil/bucket.py`:

```python
SEALED_KEYS = frozenset({"CAMELYON16/evaluation/reference.csv",   # the CAMELYON16 test labels
                         "CAMELYON17/stages.csv"})                 # every CAMELYON17 label (split.py passes on some)
```

Replace the module docstring's second and third sentences with this:

> The labels are sealed on disk. data/meta/ holds only what the pipeline may see before the evaluation: the `*/images/*` part of the listing, the checksums of the images and the READMEs. The full listing (whose annotation keys show which test slides and which CAMELYON17 slides hold tumour), the full checksum files, CAMELYON16's evaluation/reference.csv and CAMELYON17's stages.csv go to data/sealed/ only. CAMELYON17's labels are sealed since Plan 2: the patient split (split.py) reads them and passes on only the adaptation patients' labels.

In `src/camelyon_mil/manifest.py`:

1. Change the docstring's last line to:

   > CAMELYON17 labels go to data/sealed/c17_labels.csv, read only by the patient split (split.py), which passes on the adaptation patients' labels.

2. Replace everything from `STALE_REFERENCE = …` to the end of the file with:

```python
STALE_REFERENCE = "CAMELYON16_evaluation_reference.csv"   # lived in meta/raw/ before the seal
STAGES = "CAMELYON17_stages.csv"                           # lived in meta/raw/ before Plan 2 sealed it
C17_LABELS = "c17_labels.csv"                              # lived in meta/ before Plan 2 sealed it


def build_and_write(paths: Paths) -> list[str]:
    raw = paths.meta / "raw"
    for stale in (raw / STALE_REFERENCE, raw / STAGES, paths.meta / C17_LABELS):
        stale.unlink(missing_ok=True)                     # stale open copies of labels: deleted, never read
    records, sealed, c17 = build(paths.meta / "bucket.csv", paths.sealed / "raw" / STALE_REFERENCE,
                                 paths.sealed / "raw" / STAGES, raw / "CAMELYON16_checksums.md5",
                                 raw / "CAMELYON17_checksums.md5")
    write_records(paths.manifest, records)
    write_dicts(paths.sealed / "c16_test_labels.csv", sealed)
    write_dicts(paths.sealed / C17_LABELS, c17)
    return check_counts(records, c17)


def check_written(paths: Paths) -> list[str]:
    """check_counts on the manifest and CAMELYON17 labels that build_and_write wrote (for the data-validation
    report, which must not open the labels itself)."""
    return check_counts(read_records(paths.manifest), _read_csv(paths.sealed / C17_LABELS))
```

- [ ] **Step 4: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_manifest.py tests/test_bucket.py && uv run ruff check src tests`
Expected: all pass, including `test_only_config_bucket_and_manifest_mention_sealed` (it is unchanged here).

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/bucket.py src/camelyon_mil/manifest.py tests/test_manifest.py
git commit -m "feat(manifest): seal CAMELYON17's stages.csv and labels; stale open copies are deleted unread" -m "<trailers>"
```

### Checkpoint A (controller): move the existing labels behind the seal

This is network work (S3 listing and six small files), so the controller runs it.

1. **Record the old manifest's hash:** `shasum -a 256 data/meta/manifest.csv`.
2. **Rebuild:** run `uv run cm metadata`. Expect `counts OK`.
3. **Check the manifest is unchanged:** `shasum -a 256 data/meta/manifest.csv` must give the same hash.
4. **Check the open copies are gone:**
   ```bash
   test ! -e data/meta/c17_labels.csv && test ! -e data/meta/raw/CAMELYON17_stages.csv && echo gone
   ```
5. **Check the sealed copies exist:**
   ```bash
   test -f data/sealed/c17_labels.csv && test -f data/sealed/raw/CAMELYON17_stages.csv && echo sealed
   ```
   `test -f` reads nothing from the files.
6. **Ledger it:** write one line in the ledger.

---

### Task 3: The probe

**Context:** checks 3 to 5 need, for every CAMELYON17 slide, its scanner metadata and its tissue-mask-level image. Both come from a range fetch of:
- the TIFF metadata;
- every page from the mask level down, whole.

That is about 1 % of the file. The CAMELYON16 slides need only the metadata, for check 3, because their feature files already hold the images.

The sparse copy exists only while one slide is probed. It lives in `data/qc/probe/<set>/.parts/` and is deleted at once, so extraction can never mistake it for a slide: extraction uses `data/slides/`.

**Files:**
- Modify: `src/camelyon_mil/sparse.py` (new public `fetch_coarse`, after `fetch_sparse`)
- Create: `src/camelyon_mil/probe.py`
- Modify: `src/camelyon_mil/cli.py` (the `probe` subcommand)
- Test: `tests/test_probe.py`

**Interfaces:**
- Consumes:
  - From `sparse`: `RemoteFile`, `remote_layout`, `coalesce`, `_open`, `_SIMPLE_GRID_VENDORS`.
  - From `fetch`: `_head(url, policy, stops) -> (size, etag)`, `_local(part, what)`, `NetPolicy`, `NetworkUnavailable`, `DownloadCancelled`.
  - From `tifflayout`: `map_levels(level_dims, layout, vendor)`, `page_ranges(page)`, `SparseLayoutError`.
  - From `tissue`: `mask_level`, `mask_level_image`, `tissue_mask`, `MaskLevelError`, `MAX_MASK_LEVEL_PX`.
  - `slide.open_slide(path)`. It gives `.metadata()`, `.mpp0`, `.mpp0_y`, `.level_dimensions`, `.level_downsamples` and `.close()`, and raises `ValueError` when there is no µm/px.
  - `bucket.object_url(key)` and `manifest.SlideRecord`.
- Produces:
  - `sparse.fetch_coarse(url, part, *, expected_size=None, coarse=True, cancel=None, policy=None, n_streams=4, max_gap=64*KIB) -> tuple[RemoteFile, TiffLayout, str | None]`.
  - The probe API:
    - `probe.PROBE_VERSION = 1`;
    - `probe.probe_dir(paths, dataset) -> Path`, which is `data/qc/probe/<dataset>`;
    - `probe.is_probed(out_dir, slide_id, coarse) -> bool`;
    - `probe.probe_slide(rec, out_dir, *, coarse, url=None, policy=None, cancel=None, n_streams=4) -> dict`;
    - `probe.load_image(out_dir, slide_id) -> tuple[np.ndarray, np.ndarray]`, giving `(thumb, mask)`;
    - `probe.ProbeSummary(done, skipped, failed, stopped)`;
    - `probe.run_probe(records, out_dir, *, coarse, jobs=4, url_for=None, policy=None, log=print) -> ProbeSummary`.
  - **JSON keys**, written last so that the JSON's presence means the slide is done:
    - always: `slide_id, dataset, center, probe_version, coarse, size, etag, bytes_fetched, n_requests, bigtiff, pages, coarse_reason, thumb`;
    - when OpenSlide opens the slide: `metadata, mpp0, mpp0_y, level_dimensions, level_downsamples`;
    - when OpenSlide cannot open it: `open_error`;
    - when the npz was written: `mask_level, mask_mpp, mask_method, mask_fraction`.
  - **`pages`** is a list with one dict per TIFF page: `width, height, tiled, tile ([w, h] or null), compression (int), photometric (int), jpegtables` (the first 12 hex digits of the tables' SHA-1, or null).

- [ ] **Step 1: Write the failing tests**

`tests/test_probe.py`:

```python
import contextlib
import csv
import json

import numpy as np
import pytest
from helpers import serve, serve_file, synthetic_he, write_pyramid_tiff

from camelyon_mil import config, fetch, probe, slide, sparse, tissue
from camelyon_mil.manifest import SlideRecord


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(sparse, "_BLOCK", 16 * 1024)    # as in tests/test_sparse.py: a synthetic slide is small


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return write_pyramid_tiff(tmp_path_factory.mktemp("src") / "s.tif", synthetic_he(3072, 4096, seed=3), 0.25)


def _rec(sid, size, dataset="c17", center=2):
    return SlideRecord(sid, dataset, "labelled", center, "patient_000", f"CAMELYON17/images/{sid}.tif", size, "", "")


def test_a_coarse_probe_keeps_the_mask_level_image_and_mask_of_the_whole_file(src, tmp_path):
    out = tmp_path / "probe"
    with serve_file(src) as (url, _):
        info = probe.probe_slide(_rec("patient_000_node_0", src.stat().st_size), out, coarse=True, url=url)
    with contextlib.closing(slide.open_slide(src)) as r:
        want_thumb, want_mpp = tissue.mask_level_image(r)
    thumb, mask = probe.load_image(out, "patient_000_node_0")
    assert np.array_equal(thumb, want_thumb)                      # the same pixels as from the whole file
    assert np.array_equal(mask, tissue.tissue_mask(want_thumb))
    j = json.loads((out / "patient_000_node_0.json").read_text())
    assert j == info and j["probe_version"] == probe.PROBE_VERSION and j["thumb"] is True
    assert j["coarse_reason"] is None and j["mask_method"] == config.MASK_METHOD
    assert j["mask_mpp"] == pytest.approx(want_mpp) and j["mask_fraction"] == pytest.approx(float(mask.mean()))
    assert j["metadata"]["vendor"] == "generic-tiff" and j["mpp0"] == pytest.approx(0.25)
    assert len(j["pages"]) == 4 and all(p["compression"] == 7 and "jpegtables" in p for p in j["pages"])
    assert j["pages"][0]["tile"] == [256, 256] and j["size"] == src.stat().st_size
    assert 0 < j["bytes_fetched"] < j["size"] / 2
    assert not list((out / ".parts").glob("*"))                   # the sparse copy is gone


def test_a_metadata_probe_writes_no_image(src, tmp_path):
    with serve_file(src) as (url, _):
        coarse = probe.probe_slide(_rec("a", src.stat().st_size), tmp_path / "c", coarse=True, url=url)
        meta = probe.probe_slide(_rec("a", src.stat().st_size, "c16", 0), tmp_path / "m", coarse=False, url=url)
    assert meta["thumb"] is False and meta["coarse_reason"] is None and "mask_fraction" not in meta
    assert not (tmp_path / "m" / "a.npz").exists()
    assert meta["bytes_fetched"] <= coarse["bytes_fetched"]
    assert meta["metadata"]["vendor"] == "generic-tiff" and meta["pages"] == coarse["pages"]


def test_a_level_not_in_jpeg_is_recorded_and_gets_no_image(tmp_path):
    src = write_pyramid_tiff(tmp_path / "z.tif", synthetic_he(1536, 2048, seed=2), 0.25, compression="zlib")
    with serve_file(src) as (url, _):
        info = probe.probe_slide(_rec("z", src.stat().st_size), tmp_path / "p", coarse=True, url=url)
    assert "compression" in info["coarse_reason"] and info["thumb"] is False
    assert not (tmp_path / "p" / "z.npz").exists()


def test_run_probe_resumes_and_rewrites_failures_csv(src, tmp_path):
    out = tmp_path / "p"
    good, bad = _rec("good", src.stat().st_size), _rec("bad", 64)
    with serve_file(src) as (url, st), serve(b"not a tiff" * 6 + b"xxxx", name="bad.tif") as (bad_url, _):
        urls = {"good": url, "bad": bad_url}
        s1 = probe.run_probe([good, bad], out, coarse=True, jobs=2, url_for=lambda r: urls[r.slide_id],
                             log=lambda m: None)
        gets = st.gets
        s2 = probe.run_probe([good], out, coarse=True, jobs=2, url_for=lambda r: urls[r.slide_id],
                             log=lambda m: None)
        assert st.gets == gets                                    # the done slide is not fetched again
    assert (s1.done, s1.skipped, s1.failed, s1.stopped) == (1, 0, 1, False)
    assert (s2.done, s2.skipped, s2.failed) == (0, 1, 0)
    with open(out / "failures.csv") as f:
        assert list(csv.DictReader(f)) == []                      # rewritten by the second run, which had none
    assert probe.is_probed(out, "good", coarse=True) and not probe.is_probed(out, "bad", coarse=True)


def test_a_failure_is_listed_in_failures_csv(tmp_path):
    out = tmp_path / "p"
    with serve(b"not a tiff" * 7, name="bad.tif") as (bad_url, _):
        s = probe.run_probe([_rec("bad", 70)], out, coarse=True, url_for=lambda r: bad_url, log=lambda m: None)
    with open(out / "failures.csv") as f:
        rows = list(csv.DictReader(f))
    assert s.failed == 1 and [r["slide_id"] for r in rows] == ["bad"] and rows[0]["error"]
    assert not (out / "bad.json").exists()


def test_a_network_outage_stops_the_run(src, tmp_path):
    policy = fetch.NetPolicy(max_outage_s=0.0)                    # the first failed HEAD is over budget
    with serve_file(src, fail_heads=10**6) as (url, _):
        s = probe.run_probe([_rec("a", src.stat().st_size), _rec("b", src.stat().st_size)], tmp_path / "p",
                            coarse=True, url_for=lambda r: url, policy=policy, log=lambda m: None)
    assert s.stopped and s.done == 0


def test_an_old_probe_version_or_a_lost_image_is_not_done(src, tmp_path):
    out = tmp_path / "p"
    with serve_file(src) as (url, _):
        probe.probe_slide(_rec("a", src.stat().st_size), out, coarse=True, url=url)
    j = json.loads((out / "a.json").read_text())
    (out / "a.json").write_text(json.dumps({**j, "probe_version": 0}))
    assert not probe.is_probed(out, "a", coarse=True)
    (out / "a.json").write_text(json.dumps(j))
    (out / "a.npz").unlink()
    assert not probe.is_probed(out, "a", coarse=True)             # a coarse probe needs its image
    assert probe.is_probed(out, "a", coarse=False)
```

The bad objects serve exactly the bytes their records name (64 and 70), so the HEAD's size matches the manifest's and the failure is the parse, as intended. Two servers at once are fine: each binds a free port.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_probe.py`
Expected: FAIL. `probe` cannot be imported.

- [ ] **Step 3: Implement `fetch_coarse`**

Append to `src/camelyon_mil/sparse.py`. The module already imports `contextlib`, `threading`, `Path`, `fetch`, `NetPolicy`, `map_levels`, `page_ranges`, `SparseLayoutError`, `TiffLayout` and `MAX_MASK_LEVEL_PX`. Add `mask_level` to the `.tissue` import if it is not there; it already is.

```python
def fetch_coarse(url: str, part: Path, *, expected_size: int | None = None, coarse: bool = True,
                 cancel: threading.Event | None = None, policy: NetPolicy | None = None, n_streams: int = 4,
                 max_gap: int = 64 * KIB) -> tuple[RemoteFile, TiffLayout, str | None]:
    """Fetch into `part` (created here, of the object's size; a file there is replaced) the slide's TIFF metadata
    and, with coarse, every page from the tissue-mask level down, whole: what probe.py reads. Returns the RemoteFile
    (bytes fetched, requests, ETag), the layout, and why the coarse pages were not fetched (None if they were, or
    were not asked for).

    Unlike fetch_sparse it completes no partial tile and writes no sidecar: tiles of the finer pages are cut by the
    1 MiB metadata blocks, so the copy may be read only at the mask level and coarser, and the caller deletes it. It
    is never handed to extraction. Raises SparseLayoutError if the object is not a TIFF tifffile parses, or OpenSlide
    cannot open it; fetch errors come out as from fetch_sparse."""
    part = Path(part)
    policy = policy or NetPolicy()
    size, etag = fetch._head(url, policy, () if cancel is None else (cancel,))
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{part.name}: the server has {size} bytes, the manifest {expected_size}")
    part.parent.mkdir(parents=True, exist_ok=True)
    with fetch._local(part, "create"), open(part, "wb") as f:
        f.truncate(size)
    remote = RemoteFile(url, part, size, etag=etag, policy=policy, cancel=cancel)
    layout = remote_layout(remote)
    remote.ensure(coalesce(layout.meta_ranges, max_gap), n_streams)
    if not coarse:
        return remote, layout, None
    if (reader := _open(part)) is None:
        return remote, layout, "no µm/px in the slide metadata"
    with contextlib.closing(reader):
        vendor = reader.metadata().get("vendor", "")
        if vendor not in _SIMPLE_GRID_VENDORS:
            return remote, layout, f"OpenSlide reads the slide as {vendor!r}, not one of {sorted(_SIMPLE_GRID_VENDORS)}"
        try:
            pages = map_levels(reader.level_dimensions, layout, vendor)
        except SparseLayoutError as e:
            return remote, layout, str(e)
        ml = mask_level(reader)
        w, h = reader.level_dimensions[ml]
        if w * h > MAX_MASK_LEVEL_PX:
            return remote, layout, f"the tissue-mask level {ml} is {w} × {h} px: no coarse enough level"
        remote.ensure(coalesce([r for p in pages[ml:] for r in page_ranges(p)], max_gap), n_streams)
    return remote, layout, None
```

- [ ] **Step 4: Implement `probe.py`**

`src/camelyon_mil/probe.py`:

```python
"""A first look at the slides before extraction (spec §4.5, checks 3–5).

`cm probe --set <set>` fetches, per slide, its TIFF metadata; for CAMELYON17 also every page from the tissue-mask
level down (sparse.fetch_coarse: about 1 % of the file, into a sparse copy deleted at once). It keeps:
- data/qc/probe/<set>/<id>.json: the scanner metadata (as SlideReader.metadata gives it), the levels, the TIFF pages
  (size, tiling, compression, a hash of the JPEG tables), the bytes fetched, and for CAMELYON17 the tissue mask's
  level, µm/px and mask_fraction. Written last: a JSON of the current PROBE_VERSION means the slide is done;
- data/qc/probe/c17/<id>.npz: `thumb` (the mask-level image, RGB) and `mask` (config.MASK_METHOD's tissue mask),
  the same arrays a feature file holds.
CAMELYON16's feature files already hold the images, so its probe reads the metadata only: check 3 compares the
scanners of the two datasets."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import fetch, slide
from .bucket import object_url
from .config import MASK_METHOD, Paths
from .manifest import SlideRecord
from .sparse import fetch_coarse
from .tissue import MaskLevelError, mask_level, mask_level_image, tissue_mask

PROBE_VERSION = 1


def probe_dir(paths: Paths, dataset: str) -> Path:
    return paths.qc / "probe" / dataset


def is_probed(out_dir: Path, slide_id: str, coarse: bool) -> bool:
    """The slide's JSON is of the current PROBE_VERSION and, for a coarse probe whose pages were fetched, its image
    is there."""
    try:
        info = json.loads((out_dir / f"{slide_id}.json").read_text())
    except (OSError, ValueError):
        return False
    if info.get("probe_version") != PROBE_VERSION:
        return False
    return not (coarse and info.get("thumb")) or (out_dir / f"{slide_id}.npz").exists()


def load_image(out_dir: Path, slide_id: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(out_dir / f"{slide_id}.npz") as z:
        return z["thumb"], z["mask"]


def _atomic(path: Path, write: Callable[[object], None], mode: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, mode) as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _pages(part: Path) -> list[dict]:
    import tifffile

    out = []
    with tifffile.TiffFile(part) as tf:
        for p in tf.pages:
            jt = p.jpegtables
            out.append({"width": int(p.imagewidth), "height": int(p.imagelength), "tiled": bool(p.is_tiled),
                        "tile": [int(p.tilewidth), int(p.tilelength)] if p.is_tiled else None,
                        "compression": int(p.compression), "photometric": int(p.photometric),
                        "jpegtables": hashlib.sha1(bytes(jt)).hexdigest()[:12] if jt else None})
    return out


def probe_slide(rec: SlideRecord, out_dir: Path, *, coarse: bool, url: str | None = None,
                policy: fetch.NetPolicy | None = None, cancel: threading.Event | None = None,
                n_streams: int = 4) -> dict:
    """Probe one slide (the module docstring) and return what its JSON holds. Fetch and parse errors propagate; the
    sparse copy is deleted whatever happens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / ".parts" / f"{rec.slide_id}.tif.part"
    npz = out_dir / f"{rec.slide_id}.npz"
    npz.unlink(missing_ok=True)                   # never left over from an earlier attempt
    info: dict = {"slide_id": rec.slide_id, "dataset": rec.dataset, "center": rec.center,
                  "probe_version": PROBE_VERSION, "coarse": coarse}
    try:
        remote, layout, reason = fetch_coarse(url or object_url(rec.key), part, expected_size=rec.size,
                                              coarse=coarse, cancel=cancel, policy=policy, n_streams=n_streams)
        info.update(size=remote.size, etag=remote.etag, bytes_fetched=remote.bytes_fetched,
                    n_requests=remote.n_requests, bigtiff=layout.bigtiff, pages=_pages(part))
        try:
            reader = slide.open_slide(part)
        except ValueError as e:                   # no µm/px: the metadata the TIFF has is still in `pages`
            info["open_error"] = str(e)
            reader = None
        if reader is not None:
            with contextlib.closing(reader):
                info.update(metadata=reader.metadata(), mpp0=reader.mpp0, mpp0_y=reader.mpp0_y,
                            level_dimensions=[list(d) for d in reader.level_dimensions],
                            level_downsamples=list(reader.level_downsamples))
                if coarse and reason is None:
                    try:
                        thumb, mask_mpp = mask_level_image(reader)
                    except MaskLevelError as e:
                        reason = str(e)
                    else:
                        mask = tissue_mask(thumb)
                        _atomic(npz, lambda f: np.savez_compressed(f, thumb=thumb, mask=mask), "wb")
                        info.update(mask_level=mask_level(reader), mask_mpp=mask_mpp, mask_method=MASK_METHOD,
                                    mask_fraction=float(mask.mean()))
        info["coarse_reason"] = reason
        info["thumb"] = npz.exists()
    finally:
        part.unlink(missing_ok=True)
    _atomic(out_dir / f"{rec.slide_id}.json", lambda f: f.write(json.dumps(info, indent=1)), "w")
    return info


@dataclass(frozen=True)
class ProbeSummary:
    done: int
    skipped: int
    failed: int
    stopped: bool          # the network was gone for longer than the outage budget: the same command resumes


def run_probe(records: list[SlideRecord], out_dir: Path, *, coarse: bool, jobs: int = 4,
              url_for: Callable[[SlideRecord], str] | None = None, policy: fetch.NetPolicy | None = None,
              log: Callable[[str], None] = print) -> ProbeSummary:
    """Probe every record not probed yet, `jobs` slides at a time. A slide that fails is listed in
    out_dir/failures.csv (rewritten by each run: the slides that failed in it) and the run goes on; a network
    outage over budget stops the run. Slides done are skipped, so the same command resumes."""
    todo = [r for r in records if not is_probed(out_dir, r.slide_id, coarse)]
    cancel = threading.Event()
    done, failures, stopped = 0, [], False
    url_for = url_for or (lambda r: object_url(r.key))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(probe_slide, r, out_dir, coarse=coarse, url=url_for(r), policy=policy, cancel=cancel): r
                for r in todo}
        try:
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    info = fut.result()
                except fetch.NetworkUnavailable as e:
                    if not stopped:
                        log(f"stopping: {e}. The same command resumes; done slides are skipped.")
                    stopped = True
                    cancel.set()
                except fetch.DownloadCancelled:
                    pass                          # stopped by the outage above
                except Exception as e:            # one slide's problem: listed, and the run goes on
                    failures.append({"slide_id": r.slide_id, "error": repr(e)})
                    log(f"{r.slide_id}: failed: {e!r}")
                else:
                    done += 1
                    log(f"{r.slide_id}: {info['bytes_fetched'] / 1e6:.1f} MB of {info['size'] / 1e9:.2f} GB"
                        + (f", mask fraction {info['mask_fraction']:.2f}" if "mask_fraction" in info else "")
                        + (f", no image: {info['coarse_reason']}" if info.get("coarse_reason") else "")
                        + f"  [{done + len(failures)}/{len(todo)}]")
        except BaseException:
            cancel.set()                          # e.g. Ctrl-C: the threads stop at their next block
            raise
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic(out_dir / "failures.csv", lambda f: _write_failures(f, failures), "w")
    return ProbeSummary(done, len(records) - len(todo), len(failures), stopped)


def _write_failures(f, rows: list[dict]) -> None:
    w = csv.DictWriter(f, fieldnames=["slide_id", "error"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["slide_id"]))
```

- [ ] **Step 5: Add `cm probe`**

In `src/camelyon_mil/cli.py`, inside `build_parser`, before `return ap`:

```python
    pr = sub.add_parser("probe", help="before extraction: each slide's metadata, and for c17 its tissue-mask level "
                                      "(about 1 %% of the file; data/qc/probe/<set>/)")
    pr.add_argument("--set", choices=["c16", "c17"], required=True)
    pr.add_argument("--only", nargs="+", default=None)
    pr.add_argument("--jobs", type=int, default=4, help="slides probed at a time")
```

In `main`, before the final `return 2`:

```python
    if args.cmd == "probe":
        try:
            with _single_instance(paths.logs / f"probe-{args.set}.lock", f"cm probe --set {args.set}"):
                return _probe(args, parser, paths)
        except AlreadyRunning as e:
            print(f"cm probe: {e}", file=sys.stderr)
            return 2
```

Add this function next to `_extract`:

```python
def _probe(args, parser, paths) -> int:
    """`cm probe`, run under the set's lock: 0 if every slide is probed, 1 if some failed (failures.csv), 3 if the
    network went away (the same command resumes)."""
    from .manifest import read_records
    from .probe import probe_dir, run_probe
    records = [r for r in read_records(paths.manifest) if r.dataset == args.set]
    if args.only:
        if unknown := sorted(set(args.only) - {r.slide_id for r in records}):
            parser.error(f"not {args.set} slides: {', '.join(unknown)}")
        records = [r for r in records if r.slide_id in set(args.only)]
    log = _logger(paths.logs / f"probe-{args.set}.log")
    with _forward_package_logs(log):
        s = run_probe(records, probe_dir(paths, args.set), coarse=args.set == "c17", jobs=args.jobs, log=log)
    log(f"probe {args.set}: done {s.done}, skipped {s.skipped}, failed {s.failed}"
        + (", stopped: no network" if s.stopped else ""))
    return 3 if s.stopped else (1 if s.failed else 0)
```

- [ ] **Step 6: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_probe.py tests/test_sparse.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass; ruff clean.

- [ ] **Step 7: Commit**

```bash
git add src/camelyon_mil/sparse.py src/camelyon_mil/probe.py src/camelyon_mil/cli.py tests/test_probe.py
git commit -m "feat(probe): cm probe, each slide's metadata and for c17 its tissue-mask level, from a deleted sparse copy" -m "<trailers>"
```

### Checkpoint B (controller): run the probes

1. **Pre-flight:**
   - no `cm extract` is running (`pgrep -fl "cm extract"`);
   - the network is up;
   - the disk has more than 20 GB free.
2. **Start the CAMELYON17 probe in the background:**
   ```bash
   caffeinate -i uv run cm probe --set c17 > data/logs/probe-c17.out 2>&1
   ```
   Then wait for it to finish.
3. **Then start the CAMELYON16 probe the same way**, with `--set c16` and its own `.out` file.
4. **Expected:**
   - c17: `done 500` (or failures listed), about 1–3 GB fetched;
   - c16: `done 399`, about 0.5–1.5 GB.

   Sum the fetched bytes from the JSONs and report them to the owner.
5. **Rule while it runs:** see Global Constraints. T4–T6 may be written and reviewed meanwhile, because they touch no module the probe imports.
6. **If slides failed:** rerun the same command once. If they still fail, ledger them. Check 6 treats them as technical failures.

---

### Task 4: Hospital signatures (check 3)

**Files:**
- Create: `src/camelyon_mil/hospitals.py`
- Modify: `src/camelyon_mil/cli.py` (`qc-hospitals`)
- Test: `tests/test_hospitals.py`

**Interfaces:**
- Consumes: the probe JSON keys of Task 3, and `probe.probe_dir`.
- Produces:
  - `hospitals.FIELDS` (tuple of str) and `hospitals.MPP_REL_TOL = 0.01`.
  - `signature(info: dict) -> dict[str, str]`.
  - `slide_rows(paths) -> list[dict]`: keys `dataset, center, slide_id` plus every field in `FIELDS`.
  - `centre_table(rows) -> list[dict]`: keys `dataset, center, slides`, plus each field and `<field>_share`.
  - `match_centres(centres) -> list[dict]`: keys `c17_center, c16_center, fields_equal, differ`.
  - `run(paths) -> tuple[list, list, list]`, which writes `data/qc/hospital_slides.csv`, `hospital_centres.csv` and `hospital_matches.csv`.

- [ ] **Step 1: Write the failing tests**

`tests/test_hospitals.py`:

```python
import json

import pytest

from camelyon_mil import config, hospitals


def _info(sid, dataset, center, manufacturer, mpp, tables, software="4.0.3"):
    return {"slide_id": sid, "dataset": dataset, "center": center, "mpp0": mpp,
            "metadata": {"vendor": "philips", "manufacturer": manufacturer,
                         "philips.DICOM_SOFTWARE_VERSIONS": software, "tiff.Software": "Philips DP v1.0",
                         "philips.DICOM_DERIVATION_DESCRIPTION": "tiff-useBigTIFF=1",
                         "philips.DICOM_LOSSY_IMAGE_COMPRESSION_RATIO": '"3"'},
            "level_dimensions": [[1, 1]] * 9,
            "pages": [{"tile": [512, 512], "compression": 7, "jpegtables": tables}]}


@pytest.fixture
def paths(tmp_path):
    p = config.project_paths(tmp_path)
    slides = ([_info(f"normal_00{i}", "c16", 0, "3D Histech", 0.243094, "aaa") for i in range(3)]
              + [_info(f"normal_10{i}", "c16", 1, "Hamamatsu", 0.226321, "bbb") for i in range(3)]
              + [_info(f"patient_00{i}_node_0", "c17", 0, "3D Histech", 0.2431, "aaa") for i in range(2)]
              + [_info("patient_020_node_0", "c17", 1, "3D Histech", 0.2431, "ccc"),
                 _info("patient_021_node_0", "c17", 1, "3D Histech", 0.2431, "ccc"),
                 _info("patient_022_node_0", "c17", 1, "Hamamatsu", 0.2263, "bbb")]
              + [_info(f"patient_08{i}_node_0", "c17", 4, "Philips", 0.25, "ddd", software="1.8") for i in range(2)])
    for s in slides:
        d = p.qc / "probe" / s["dataset"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{s['slide_id']}.json").write_text(json.dumps(s))
    return p


def test_signature_reads_the_fields_and_tolerates_a_slide_openslide_could_not_open():
    s = hospitals.signature(_info("a", "c16", 0, "3D Histech", 0.243094, "aaa"))
    assert s["manufacturer"] == "3D Histech" and s["mpp"] == "0.2431" and s["jpegtables"] == "aaa"
    assert s["tile"] == "512x512" and s["compression"] == "7" and s["levels"] == "9"
    assert set(s) == set(hospitals.FIELDS)
    bare = hospitals.signature({"slide_id": "b", "pages": [], "open_error": "no µm/px"})
    assert set(bare) == set(hospitals.FIELDS) and all(v == "" for v in bare.values())


def test_the_centre_table_gives_each_field_its_most_common_value_and_share(paths):
    centres = {(c["dataset"], c["center"]): c for c in hospitals.centre_table(hospitals.slide_rows(paths))}
    c17_1 = centres[("c17", 1)]
    assert c17_1["slides"] == 3 and c17_1["manufacturer"] == "3D Histech"
    assert c17_1["manufacturer_share"] == pytest.approx(2 / 3) and c17_1["jpegtables"] == "ccc"
    assert centres[("c16", 0)]["manufacturer_share"] == 1.0


def test_match_centres_lists_the_fields_that_differ(paths):
    m = {(r["c17_center"], r["c16_center"]): r
         for r in hospitals.match_centres(hospitals.centre_table(hospitals.slide_rows(paths)))}
    assert m[(0, 0)]["fields_equal"] == len(hospitals.FIELDS) and m[(0, 0)]["differ"] == ""   # mpp within 1 %
    assert m[(1, 0)]["differ"] == "jpegtables"
    assert "manufacturer" in m[(4, 0)]["differ"].split() and "software" in m[(4, 1)]["differ"].split()


def test_run_writes_the_three_tables(paths):
    slides, centres, matches = hospitals.run(paths)
    for name in ("hospital_slides.csv", "hospital_centres.csv", "hospital_matches.csv"):
        assert (paths.qc / name).read_text().count("\n") > 1
    assert len(slides) == 13 and len(centres) == 5 and len(matches) == 3 * 2
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_hospitals.py`
Expected: FAIL (cannot import `hospitals`).

- [ ] **Step 3: Implement**

`src/camelyon_mil/hospitals.py`:

```python
"""Which CAMELYON17 centre is which hospital (spec §4.5, check 3): the evidence, from each slide's scanner metadata.

The CAMELYON17 README lists the five hospitals but not which `center` index (0–4) is which. CAMELYON16's indices are
known: 0 = Radboud UMC, 1 = UMC Utrecht (its README's slide-ID ranges agree with the center column of its reference
file). A slide's signature, from its probe (probe.py): the scanner's manufacturer, the µm/px, the converter's
software and settings, and the tiling, compression and JPEG tables of the full-resolution page. A centre's signature
is each field's most common value, with the share of slides that have it. A CAMELYON17 centre whose signature equals
a CAMELYON16 centre's on every field most likely holds the same hospital's scans; centres that match none are new.
The decision (the mapping, and so the three new hospitals of H2) is the owner's: docs/data/hospital-mapping.csv."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .config import Paths
from .probe import probe_dir

FIELDS = ("vendor", "manufacturer", "mpp", "software", "tiff_software", "derivation", "compression_ratio",
          "tile", "compression", "jpegtables", "levels")
MPP_REL_TOL = 0.01        # two centres' µm/px count as equal within 1 %


def signature(info: dict) -> dict[str, str]:
    m = info.get("metadata") or {}
    p0 = (info.get("pages") or [{}])[0]
    mpp = info.get("mpp0")
    return {
        "vendor": m.get("vendor", ""),
        "manufacturer": m.get("manufacturer", ""),
        "mpp": f"{mpp:.4f}" if mpp else "",
        "software": m.get("philips.DICOM_SOFTWARE_VERSIONS", ""),
        "tiff_software": m.get("tiff.Software", ""),
        "derivation": m.get("philips.DICOM_DERIVATION_DESCRIPTION", ""),
        "compression_ratio": m.get("philips.DICOM_LOSSY_IMAGE_COMPRESSION_RATIO", ""),
        "tile": "x".join(str(v) for v in p0["tile"]) if p0.get("tile") else "",
        "compression": str(p0["compression"]) if "compression" in p0 else "",
        "jpegtables": p0.get("jpegtables") or "",
        "levels": str(len(info["level_dimensions"])) if info.get("level_dimensions") else "",
    }


def slide_rows(paths: Paths) -> list[dict]:
    rows = []
    for dataset in ("c16", "c17"):
        for j in sorted(probe_dir(paths, dataset).glob("*.json")):
            info = json.loads(j.read_text())
            rows.append({"dataset": dataset, "center": int(info["center"]), "slide_id": info["slide_id"],
                         **signature(info)})
    return rows


def centre_table(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["center"])].append(r)
    out = []
    for (dataset, center), rs in sorted(groups.items()):
        row: dict = {"dataset": dataset, "center": center, "slides": len(rs)}
        for f in FIELDS:
            value, n = Counter(r[f] for r in rs).most_common(1)[0]
            row[f], row[f + "_share"] = value, round(n / len(rs), 3)
        out.append(row)
    return out


def _same(field: str, a: str, b: str) -> bool:
    if field == "mpp" and a and b:
        return abs(float(a) - float(b)) <= MPP_REL_TOL * float(b)
    return a == b


def match_centres(centres: list[dict]) -> list[dict]:
    c16 = [c for c in centres if c["dataset"] == "c16"]
    out = []
    for a in (c for c in centres if c["dataset"] == "c17"):
        for b in c16:
            differ = [f for f in FIELDS if not _same(f, a[f], b[f])]
            out.append({"c17_center": a["center"], "c16_center": b["center"],
                        "fields_equal": len(FIELDS) - len(differ), "differ": " ".join(differ)})
    return out


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)


def run(paths: Paths) -> tuple[list[dict], list[dict], list[dict]]:
    slides = slide_rows(paths)
    centres = centre_table(slides)
    matches = match_centres(centres)
    _write(paths.qc / "hospital_slides.csv", slides)
    _write(paths.qc / "hospital_centres.csv", centres)
    _write(paths.qc / "hospital_matches.csv", matches)
    return slides, centres, matches
```

- [ ] **Step 4: Add `cm qc-hospitals`**

In `build_parser`:

```python
    sub.add_parser("qc-hospitals", help="check 3: the scanner signature of each centre, and which CAMELYON17 "
                                        "centres match a CAMELYON16 one (needs `cm probe` of both sets)")
```

In `main`:

```python
    if args.cmd == "qc-hospitals":
        from .hospitals import FIELDS, run
        from .manifest import read_records
        slides, centres, matches = run(paths)
        want = {"c16": 0, "c17": 0}
        for r in read_records(paths.manifest):
            want[r.dataset] += 1
        got = {d: sum(s["dataset"] == d for s in slides) for d in want}
        if got != want:
            print(f"warning: probed {got}, the manifest has {want}: run `cm probe` for the rest")
        for c in centres:
            print(f"{c['dataset']} centre {c['center']}: {c['slides']} slides; "
                  + "; ".join(f"{f} {c[f] or '–'} ({100 * c[f + '_share']:.0f} %)" for f in FIELDS))
        for m in matches:
            print(f"c17 centre {m['c17_center']} vs c16 centre {m['c16_center']}: {m['fields_equal']}/{len(FIELDS)} "
                  f"fields equal" + (f"; differ: {m['differ']}" if m["differ"] else ""))
        print(f"tables: {paths.qc / 'hospital_centres.csv'}, {paths.qc / 'hospital_matches.csv'}")
        return 0
```

- [ ] **Step 5: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_hospitals.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/hospitals.py src/camelyon_mil/cli.py tests/test_hospitals.py
git commit -m "feat(hospitals): cm qc-hospitals, scanner signatures per centre and CAMELYON17 against CAMELYON16 (check 3)" -m "<trailers>"
```

---

### Task 5: Near-duplicate slides (check 4)

**Files:**
- Create: `src/camelyon_mil/overlap.py`
- Modify: `src/camelyon_mil/cli.py` (`qc-overlap`)
- Test: `tests/test_overlap.py`

**Interfaces:**
- Consumes:
  - `features.feature_files(paths, "c16")` (Task 1) and `store.read_mask_and_thumbnail(path) -> (thumb, mask)`;
  - `probe.probe_dir`, `probe.load_image` and `probe.is_probed` (Task 3);
  - `manifest.read_records`, which gives each c17 slide's `patient_id`.
- Produces:
  - `overlap.MAX_DISTANCE = 10`;
  - `prepared(thumb, mask) -> np.ndarray`, a greyscale float image;
  - `phash(grey) -> np.ndarray`, 64 booleans;
  - `orientations(a) -> list[np.ndarray]`, 8 arrays;
  - `slide_hashes(thumb, mask) -> np.ndarray` of shape (8, 64);
  - `distances(a, b) -> np.ndarray` of shape (len(a), len(b)), int;
  - `run(paths, max_distance=MAX_DISTANCE) -> dict`.

  `run` writes:
  - `data/qc/overlap_candidates.csv`, with columns `kind,a,b,distance`, where kind is `c16-c17`, `c17-c17` or `c16-c16`;
  - `data/qc/overlap_nearest.csv`, with columns `c17_slide,patient_id,nearest_c16,distance`;
  - `data/qc/overlap_pairs.png`.

- [ ] **Step 1: Write the failing tests**

`tests/test_overlap.py`:

```python
import io

import numpy as np
import pytest
from helpers import synthetic_he
from PIL import Image

from camelyon_mil import overlap, tissue


def _layout(seed: int, h: int = 480, w: int = 720) -> np.ndarray:
    """Tissue pieces at fixed, seed-dependent places on white glass."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    for k in range(4):
        ph, pw = rng.integers(80, 180), rng.integers(80, 220)
        y, x = rng.integers(0, h - ph), rng.integers(0, w - pw)
        piece = synthetic_he(int(ph), int(pw), seed=seed * 10 + k)
        img[y:y + ph, x:x + pw] = np.minimum(img[y:y + ph, x:x + pw], piece)
    return img


def _hashes(img):
    return overlap.slide_hashes(img, tissue.tissue_mask(img))


def _distance(a, b) -> int:
    return int(overlap.distances(_hashes(a)[None], _hashes(b)[None])[0, 0])


def test_distances_take_the_smallest_over_the_second_slides_orientations():
    a = np.zeros((1, 8, 64), bool)
    b = np.ones((1, 8, 64), bool)
    b[0, 5, :3] = False                                         # orientation 5 differs from a in 61 bits
    assert overlap.distances(a, b).tolist() == [[61]]
    assert overlap.distances(b, a).tolist() == [[64]]           # b's upright hash against all of a's


@pytest.mark.parametrize("change", ["rot90", "rot270", "flip", "rescale", "jpeg"])
def test_the_same_slide_rotated_mirrored_rescaled_or_recompressed_stays_close(change):
    img = _layout(1)
    if change == "rot90":
        other = np.rot90(img).copy()
    elif change == "rot270":
        other = np.rot90(img, 3).copy()
    elif change == "flip":
        other = np.fliplr(img).copy()
    elif change == "rescale":
        other = np.asarray(Image.fromarray(img).resize((576, 384), Image.BILINEAR))
    else:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=60)
        other = np.asarray(Image.open(buf).convert("RGB"))
    assert _distance(other, img) <= 4


def test_different_slides_are_far_apart():
    assert min(_distance(_layout(1), _layout(s)) for s in (2, 3, 4)) > overlap.MAX_DISTANCE


def test_prepared_crops_to_the_tissue_and_whitens_the_glass():
    img = _layout(1)
    mask = tissue.tissue_mask(img)
    grey = overlap.prepared(img, mask)
    ys, xs = np.nonzero(mask)
    assert grey.shape == (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)
    assert grey[~mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]].min() == 255
    assert overlap.prepared(img, np.zeros_like(mask)).shape == img.shape[:2]     # no tissue: the whole image
```

The end-to-end test of `run`:

```python
def test_run_finds_the_rotated_copy_and_only_it(tmp_path):
    import csv
    import json

    from camelyon_mil import config, manifest, probe, store
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    a = _layout(1)
    for sid, img in (("tumor_001", a), ("normal_001", _layout(2))):
        store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.zeros((1, 2)), tile_size0=448.0,
                          mpp0=0.25, features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=img,
                          tissue_mask=tissue.tissue_mask(img),
                          attrs={"slide_id": sid, "mask_method": config.MASK_METHOD})
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    c17 = {"patient_000_node_0": np.rot90(a).copy(), "patient_000_node_1": _layout(5),
           "patient_001_node_0": _layout(6)}
    for sid, img in c17.items():
        np.savez_compressed(out17 / f"{sid}.npz", thumb=img, mask=tissue.tissue_mask(img))
        (out17 / f"{sid}.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "thumb": True}))
    recs = [SlideRecord(s, "c16", "train", 0, s, f"k/{s}", 1, "", "") for s in ("tumor_001", "normal_001")]
    recs += [SlideRecord(s, "c17", "labelled", 0, s[:11], f"k/{s}", 1, "", "") for s in c17]
    manifest.write_records(paths.manifest, recs)

    assert overlap.run(paths) == {"c16": 2, "c17": 3, "c17_missing": [], "candidates": 1}
    with open(paths.qc / "overlap_candidates.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["kind"], r["a"], r["b"]) for r in rows] == [("c16-c17", "tumor_001", "patient_000_node_0")]
    assert int(rows[0]["distance"]) <= 4
    with open(paths.qc / "overlap_nearest.csv") as f:
        assert len(list(csv.DictReader(f))) == 3
    assert (paths.qc / "overlap_pairs.png").exists()
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_overlap.py`
Expected: FAIL (cannot import `overlap`).

- [ ] **Step 3: Implement**

`src/camelyon_mil/overlap.py`:

```python
"""Near-duplicate slides across CAMELYON16 and CAMELYON17 (spec §4.5, check 4), by perceptual hashes of the
tissue-mask-level images.

A CAMELYON17 patient with a slide that is a near duplicate of a CAMELYON16 slide moves from held-out to excluded (the
SAP's rule); split.py applies the owner's confirmed list, docs/data/c17_duplicates.csv. The hash (pHash, Zauner 2010,
as the imagehash package computes it, without the dependency): the tissue's bounding box (from the tissue mask),
glass set to white, greyscale, resized to 32 × 32, its 2-D DCT, the 8 × 8 lowest frequencies, each bit = above their
median. The same section scanned or converted twice differs in colour, compression and the glass around it, but
hardly in this. A slide may also lie rotated or mirrored, so each image is hashed in its 8 orientations, and the
distance of slide a to slide b is the smallest Hamming distance (bits that differ, of 64) between a's upright hash
and any of b's. Pairs at most MAX_DISTANCE apart are candidates, which the owner judges side by side. Also compared:
CAMELYON17 slides of different patients (a duplicate there would put one section in adaptation and held-out), and
CAMELYON16 slides among themselves."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

from .config import Paths
from .features import feature_files
from .manifest import read_records
from .probe import is_probed, load_image, probe_dir
from .store import read_mask_and_thumbnail

HASH = 8                  # bits per side: 64-bit hashes
HIGHFREQ = 4              # the image is resized to HASH * HIGHFREQ = 32 px a side before the DCT
MAX_DISTANCE = 10         # candidates: at most 10 of 64 bits differ
SHEET_PAIRS = 12          # pairs shown when there is no candidate: the nearest CAMELYON16–17 pairs
SHEET_MAX = 60            # at most this many pairs on the sheet (the CSV has them all)
_LUMA = np.array([0.299, 0.587, 0.114])


def prepared(thumb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The greyscale tissue: cropped to the mask's bounding box, everything outside the mask white (255). A slide
    without tissue in its mask keeps the whole image."""
    grey = thumb.astype(np.float32) @ _LUMA.astype(np.float32)
    if not mask.any():
        return grey
    ys, xs = np.nonzero(mask)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    out = grey[sl].copy()
    out[~mask[sl]] = 255.0
    return out


def phash(grey: np.ndarray) -> np.ndarray:
    side = HASH * HIGHFREQ
    small = Image.fromarray(np.clip(grey, 0, 255).astype(np.uint8)).resize((side, side), Image.LANCZOS)
    d = dctn(np.asarray(small, np.float64), norm="ortho")[:HASH, :HASH]
    return (d > np.median(d)).ravel()


def orientations(a: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(a, k) for k in range(4)] + [np.rot90(np.fliplr(a), k) for k in range(4)]


def slide_hashes(thumb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.stack([phash(o) for o in orientations(prepared(thumb, mask))])


def distances(a: np.ndarray, b: np.ndarray, chunk: int = 64) -> np.ndarray:
    """a: (n, 8, 64), b: (m, 8, 64) → (n, m): per pair, min over b's orientations of the Hamming distance to a's
    upright hash (orientation 0)."""
    up = a[:, 0, :]
    out = np.empty((len(a), len(b)), np.int16)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = (up[i:i + chunk, None, None, :] != b[None, :, :, :]).sum(-1).min(-1)
    return out


def _pairs_sheet(pairs: list[tuple[str, str, int]], images: dict[str, np.ndarray], out_png: Path,
                 cell: int = 300) -> Path:
    rows = []
    for a, b, d in pairs:
        canvas = Image.new("RGB", (2 * cell, cell + 16), "white")
        for k, sid in enumerate((a, b)):
            im = Image.fromarray(images[sid]).convert("RGB")
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"{a}  ·  {b}  ·  distance {d}", fill="black")
        rows.append(canvas)
    sheet = Image.new("RGB", (2 * cell, max(1, len(rows)) * (cell + 16)), "white")
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * (cell + 16)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def _write(path: Path, header: list[str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(paths: Paths, max_distance: int = MAX_DISTANCE) -> dict:
    c16_ids, c16_h, images = [], [], {}
    for sid, p in feature_files(paths, "c16").items():
        thumb, mask = read_mask_and_thumbnail(p)
        c16_ids.append(sid)
        c16_h.append(slide_hashes(thumb, mask))
        images[sid] = thumb
    out17 = probe_dir(paths, "c17")
    c17 = [r for r in read_records(paths.manifest) if r.dataset == "c17"]
    have = [r for r in c17 if is_probed(out17, r.slide_id, coarse=True) and (out17 / f"{r.slide_id}.npz").exists()]
    have_ids = {r.slide_id for r in have}
    missing = sorted(r.slide_id for r in c17 if r.slide_id not in have_ids)
    c17_ids, c17_h, patient = [], [], {}
    for r in have:
        thumb, mask = load_image(out17, r.slide_id)
        c17_ids.append(r.slide_id)
        c17_h.append(slide_hashes(thumb, mask))
        images[r.slide_id], patient[r.slide_id] = thumb, r.patient_id
    h16 = np.stack(c16_h) if c16_h else np.zeros((0, 8, 64), bool)
    h17 = np.stack(c17_h) if c17_h else np.zeros((0, 8, 64), bool)

    candidates, nearest = [], []
    d1617 = distances(h17, h16)                                   # rows: c17, columns: c16
    for i, a in enumerate(c17_ids):
        if len(c16_ids):
            j = int(d1617[i].argmin())
            nearest.append((a, patient[a], c16_ids[j], int(d1617[i, j])))
        candidates += [("c16-c17", c16_ids[j], a, int(d1617[i, j])) for j in np.flatnonzero(d1617[i] <= max_distance)]
    d1717 = distances(h17, h17)
    for i in range(len(c17_ids)):
        for j in range(i + 1, len(c17_ids)):
            if patient[c17_ids[i]] != patient[c17_ids[j]] and min(d1717[i, j], d1717[j, i]) <= max_distance:
                candidates.append(("c17-c17", c17_ids[i], c17_ids[j], int(min(d1717[i, j], d1717[j, i]))))
    d1616 = distances(h16, h16)
    for i in range(len(c16_ids)):
        for j in range(i + 1, len(c16_ids)):
            if min(d1616[i, j], d1616[j, i]) <= max_distance:
                candidates.append(("c16-c16", c16_ids[i], c16_ids[j], int(min(d1616[i, j], d1616[j, i]))))

    candidates.sort(key=lambda c: (c[3], c[0], c[1], c[2]))
    _write(paths.qc / "overlap_candidates.csv", ["kind", "a", "b", "distance"], candidates)
    _write(paths.qc / "overlap_nearest.csv", ["c17_slide", "patient_id", "nearest_c16", "distance"],
           sorted(nearest, key=lambda n: (n[3], n[0])))
    shown = ([(a, b, d) for _, a, b, d in candidates] if candidates
             else [(c, a, d) for a, _, c, d in sorted(nearest, key=lambda n: n[3])[:SHEET_PAIRS]])
    if shown:
        _pairs_sheet(shown[:SHEET_MAX], images, paths.qc / "overlap_pairs.png")
    return {"c16": len(c16_ids), "c17": len(c17_ids), "c17_missing": missing, "candidates": len(candidates)}
```

- [ ] **Step 4: Add `cm qc-overlap`**

In `build_parser`:

```python
    sub.add_parser("qc-overlap", help="check 4: near-duplicate slides across CAMELYON16 and CAMELYON17 "
                                      "(perceptual hashes; needs `cm probe --set c17`)")
```

In `main`:

```python
    if args.cmd == "qc-overlap":
        from .overlap import MAX_DISTANCE, run
        s = run(paths)
        print(f"compared {s['c16']} CAMELYON16 and {s['c17']} CAMELYON17 slides; "
              f"{s['candidates']} candidate pairs at distance ≤ {MAX_DISTANCE} (of 64 bits)")
        if s["c17_missing"]:
            print(f"warning: {len(s['c17_missing'])} CAMELYON17 slides have no probe image: "
                  + ", ".join(s["c17_missing"][:20]) + (" …" if len(s["c17_missing"]) > 20 else ""))
        print(f"tables: {paths.qc / 'overlap_candidates.csv'}, {paths.qc / 'overlap_nearest.csv'}; "
              f"sheet: {paths.qc / 'overlap_pairs.png'}")
        return 0
```

- [ ] **Step 5: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_overlap.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass.

The controller measured these on 2026-12-22 with the plan's code: the same slide, rotated, mirrored, rescaled or recompressed, differs by 0–2 bits; different layouts by 20–28. If `test_different_slides_are_far_apart` or the closeness test fails, **do not change the thresholds in the test**. Report DONE_WITH_CONCERNS with the measured distances: the hash's discrimination is what the check depends on, and the controller rules on it.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/overlap.py src/camelyon_mil/cli.py tests/test_overlap.py
git commit -m "feat(overlap): cm qc-overlap, near-duplicate slides by perceptual hashes in 8 orientations (check 4)" -m "<trailers>"
```

---

### Task 6: Tinted glass (check 5, review item M3)

**Files:**
- Create: `src/camelyon_mil/glass.py`
- Modify: `src/camelyon_mil/cli.py` (`qc-glass`)
- Test: `tests/test_glass.py`

**Interfaces:**
- Consumes:
  - `features.feature_files`, `store.read_mask_and_thumbnail`;
  - `probe.probe_dir`, `probe.load_image`;
  - `tissue.tissue_mask(rgb, sat_threshold=…)`;
  - `config.SAT_THRESHOLD`, `MEDIAN_PX`, `MASK_FRACTION_WARN`;
  - `qc.load_official_mask(path, shape)`, `qc.agreement(ours, official) -> TissueAgreement(dice, precision, recall)`.
- Produces:
  - `glass.median_saturation(rgb) -> np.ndarray`;
  - `glass_level(sat) -> float`;
  - `guard_threshold(level) -> float`;
  - `assess(thumb, mask) -> dict`, with keys `glass, mask_fraction, flagged, guard_threshold, guard_mask`. `guard_mask` is None unless the slide is flagged.
  - `run(paths, jobs=4) -> list[dict]`. It writes `data/qc/glass.csv` with columns `dataset, slide_id, center, glass, mask_fraction, flagged, guard_threshold, guard_mask_fraction, dice, precision, recall, guard_dice, guard_precision, guard_recall` (the last six blank where they do not apply) and `data/qc/glass_flagged.png`.

- [ ] **Step 1: Write the failing tests**

`tests/test_glass.py`:

```python
import numpy as np
import pytest
from helpers import synthetic_he

from camelyon_mil import config, glass, tissue


def _slide(background, size=(400, 600)):
    """One tissue piece on glass of the given colour; returns the image and where the tissue is."""
    img = np.empty((*size, 3), np.uint8)
    img[:] = background
    piece = synthetic_he(160, 240, seed=4)
    inside = piece.min(axis=2) < 250
    img[120:280, 180:420][inside] = piece[inside]
    truth = np.zeros(size, bool)
    truth[120:280, 180:420] = inside
    return img, truth


def test_glass_level_is_the_most_common_saturation():
    sat = np.concatenate([np.full(900, 0.02), np.full(100, 0.5)])
    assert glass.glass_level(sat) == pytest.approx(0.02, abs=1 / 255)


def test_clear_glass_is_not_flagged_and_the_guard_changes_nothing():
    img, truth = _slide((250, 250, 250))
    a = glass.assess(img, tissue.tissue_mask(img))
    assert a["glass"] < config.SAT_THRESHOLD and not a["flagged"] and a["guard_mask"] is None
    assert glass.guard_threshold(a["glass"]) == config.SAT_THRESHOLD


def test_tinted_glass_is_flagged_and_the_guard_finds_the_tissue_again():
    img, truth = _slide((230, 215, 190))              # beige glass: saturation (230 - 190) / 230 ≈ 0.17
    mask = tissue.tissue_mask(img)
    a = glass.assess(img, mask)
    assert a["glass"] == pytest.approx(40 / 230, abs=2 / 255)
    assert a["flagged"] and a["mask_fraction"] > 0.95       # the fixed threshold takes the glass for tissue
    assert a["guard_threshold"] == pytest.approx(a["glass"] + config.SAT_THRESHOLD)
    guard = a["guard_mask"]
    assert guard.mean() < 0.4 and (guard & truth).sum() / truth.sum() > 0.8


def test_a_large_mask_is_flagged_even_on_clear_glass():
    img = synthetic_he(400, 400, seed=7)
    mask = np.ones(img.shape[:2], bool)                   # as on a slide that is mostly tissue
    a = glass.assess(img, mask)
    assert a["mask_fraction"] > config.MASK_FRACTION_WARN and a["flagged"]
```

The end-to-end test of `run`:

```python
def test_run_writes_the_table_and_the_sheet(tmp_path):
    import csv
    import json

    import tifffile

    from camelyon_mil import manifest, probe, store
    from camelyon_mil.manifest import SlideRecord

    paths = config.project_paths(tmp_path)
    tinted, truth = _slide((230, 215, 190))
    store.write_slide(paths.features / "c16" / "test_116.h5", coords0=np.zeros((1, 2)), tile_size0=448.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 1024))}, thumbnail=tinted,
                      tissue_mask=tissue.tissue_mask(tinted),
                      attrs={"slide_id": "test_116", "mask_method": config.MASK_METHOD})
    official = paths.qc / "official_masks" / "test_116_tissue.tif"
    official.parent.mkdir(parents=True)
    tifffile.imwrite(official, truth.astype(np.uint8) * 255)
    clear, _ = _slide((250, 250, 250))
    out17 = paths.qc / "probe" / "c17"
    out17.mkdir(parents=True)
    np.savez_compressed(out17 / "patient_000_node_0.npz", thumb=clear, mask=tissue.tissue_mask(clear))
    (out17 / "patient_000_node_0.json").write_text(json.dumps({"probe_version": probe.PROBE_VERSION, "thumb": True}))
    manifest.write_records(paths.manifest, [
        SlideRecord("test_116", "c16", "test", 1, "test_116", "k", 1, "", ""),
        SlideRecord("patient_000_node_0", "c17", "labelled", 3, "patient_000", "k", 1, "", "")])

    rows = glass.run(paths, jobs=1)
    with open(paths.qc / "glass.csv") as f:
        table = {r["slide_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 2 and set(table) == {"test_116", "patient_000_node_0"}
    t = table["test_116"]
    assert t["flagged"] == "True" and float(t["recall"]) > 0.95 and float(t["guard_recall"]) > 0.8
    assert float(t["precision"]) < float(t["guard_precision"])
    c = table["patient_000_node_0"]
    assert c["flagged"] == "False" and c["guard_mask_fraction"] == "" and c["guard_dice"] == ""
    assert (paths.qc / "glass_flagged.png").exists()
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_glass.py`
Expected: FAIL (cannot import `glass`).

- [ ] **Step 3: Implement**

`src/camelyon_mil/glass.py`:

```python
"""Tinted glass (spec §4.5, check 5; review item M3): how often the CLAM tissue mask takes glass for tissue.

The mask keeps the pixels whose median-filtered saturation exceeds SAT_THRESHOLD (8/255). Clear glass lies at about
0.016–0.030; tinted glass lies above the threshold (test_116's beige glass: about 34/255), and the mask covers the
whole image. A slide's glass level is the most common median-filtered saturation (the mode of a 255-bin histogram):
on a slide that is mostly glass, that is the glass. A slide is flagged if its glass level reaches SAT_THRESHOLD or
its mask covers more than MASK_FRACTION_WARN of the image; a slide that is mostly tissue is flagged too, and its
glass level is then the tissue's (the sheet shows which).

For the owner's decision, each flagged slide is also masked with a candidate guard: the threshold raised to the glass
level + SAT_THRESHOLD (8/255 above the glass, as the fixed threshold is 8/255 above zero). The guard changes nothing on
a slide whose glass level is below SAT_THRESHOLD. Nothing here changes a feature file or config.MASK_METHOD: whether
CAMELYON17 gets a guard is decided before stamp 1, and any change to the extraction is Plan 3's."""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.color import rgb2hsv

from .config import MASK_FRACTION_WARN, MEDIAN_PX, SAT_THRESHOLD, Paths
from .features import feature_files
from .manifest import read_records
from .probe import is_probed, load_image, probe_dir
from .qc import agreement, load_official_mask
from .store import read_mask_and_thumbnail
from .tissue import tissue_mask

BINS = 255
COLUMNS = ["dataset", "slide_id", "center", "glass", "mask_fraction", "flagged", "guard_threshold",
           "guard_mask_fraction", "dice", "precision", "recall", "guard_dice", "guard_precision", "guard_recall"]


def median_saturation(rgb: np.ndarray) -> np.ndarray:
    """The saturation tissue_mask thresholds: HSV saturation (0–1), median-filtered over MEDIAN_PX pixels."""
    return ndimage.median_filter(rgb2hsv(rgb)[..., 1], size=MEDIAN_PX)


def glass_level(sat: np.ndarray) -> float:
    h, edges = np.histogram(sat, bins=BINS, range=(0.0, 1.0))
    i = int(h.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


def guard_threshold(level: float) -> float:
    return SAT_THRESHOLD if level < SAT_THRESHOLD else level + SAT_THRESHOLD


def assess(thumb: np.ndarray, mask: np.ndarray) -> dict:
    level = glass_level(median_saturation(thumb))
    fraction = float(mask.mean())
    flagged = level >= SAT_THRESHOLD or fraction > MASK_FRACTION_WARN
    t = guard_threshold(level)
    return {"glass": level, "mask_fraction": fraction, "flagged": flagged, "guard_threshold": t,
            "guard_mask": tissue_mask(thumb, sat_threshold=t) if flagged else None}


def _one(job: tuple[str, str, int, str, str]) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """One slide, in a worker process: (row, thumbnail, guard mask); the images only for a flagged slide."""
    dataset, sid, center, source, official = job
    if dataset == "c16":
        thumb, mask = read_mask_and_thumbnail(Path(source))
    else:
        thumb, mask = load_image(Path(source), sid)
    a = assess(thumb, mask)
    row = {"dataset": dataset, "slide_id": sid, "center": center, "glass": round(a["glass"], 4),
           "mask_fraction": round(a["mask_fraction"], 4), "flagged": a["flagged"],
           "guard_threshold": round(a["guard_threshold"], 4), "guard_mask_fraction": ""}
    row.update(dict.fromkeys(COLUMNS[8:], ""))
    if not a["flagged"]:
        return row, None, None
    row["guard_mask_fraction"] = round(float(a["guard_mask"].mean()), 4)
    if official and Path(official).exists():
        off = load_official_mask(Path(official), mask.shape)
        before, after = agreement(mask, off), agreement(a["guard_mask"], off)
        row.update(dice=round(before.dice, 4), precision=round(before.precision, 4), recall=round(before.recall, 4),
                   guard_dice=round(after.dice, 4), guard_precision=round(after.precision, 4),
                   guard_recall=round(after.recall, 4))
    return row, thumb, a["guard_mask"]


def _sheet(flagged: list[tuple[dict, np.ndarray, np.ndarray]], masks: dict[str, np.ndarray], out_png: Path,
           cell: int = 260) -> Path:
    rows = []
    for row, thumb, guard in flagged:
        canvas = Image.new("RGB", (3 * cell, cell + 16), "white")
        for k, overlay in enumerate((None, masks[row["slide_id"]], guard)):
            arr = thumb.copy()
            if overlay is not None:
                arr[~overlay] = (arr[~overlay] * 0.35).astype(np.uint8)     # dim what the mask leaves out
            im = Image.fromarray(arr)
            im.thumbnail((cell, cell))
            canvas.paste(im, (k * cell, 16))
        ImageDraw.Draw(canvas).text((4, 2), f"{row['slide_id']}  glass {row['glass']:.3f}  mask "
                                    f"{row['mask_fraction']:.2f} → guard {row['guard_mask_fraction']:.2f}",
                                    fill="black")
        rows.append(canvas)
    sheet = Image.new("RGB", (3 * cell, max(1, len(rows)) * (cell + 16)), "white")
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * (cell + 16)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def run(paths: Paths, jobs: int = 4) -> list[dict]:
    """Every CAMELYON16 feature file and every CAMELYON17 probe image: writes data/qc/glass.csv and, for the
    flagged slides, data/qc/glass_flagged.png (image | current mask | guard mask; what a mask leaves out is
    dimmed)."""
    records = sorted(read_records(paths.manifest), key=lambda r: r.slide_id)
    centre = {r.slide_id: r.center for r in records}
    jobs_list = [("c16", sid, centre[sid], str(p), str(paths.qc / "official_masks" / f"{sid}_tissue.tif"))
                 for sid, p in feature_files(paths, "c16").items()]
    out17 = probe_dir(paths, "c17")
    jobs_list += [("c17", r.slide_id, r.center, str(out17), "") for r in records
                  if r.dataset == "c17" and is_probed(out17, r.slide_id, coarse=True)
                  and (out17 / f"{r.slide_id}.npz").exists()]
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as ex:
        results = list(ex.map(_one, jobs_list, chunksize=4))
    rows = [r for r, _, _ in results]
    with open(paths.qc / "glass.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    flagged = [(r, t, g) for r, t, g in results if r["flagged"]]
    if flagged:
        masks = {}
        for r, _, _ in flagged:
            if r["dataset"] == "c16":
                masks[r["slide_id"]] = read_mask_and_thumbnail(paths.features / "c16" / f"{r['slide_id']}.h5")[1]
            else:
                masks[r["slide_id"]] = load_image(out17, r["slide_id"])[1]
        _sheet(flagged, masks, paths.qc / "glass_flagged.png")
    return rows
```

- [ ] **Step 4: Add `cm qc-glass`**

In `build_parser`:

```python
    qg = sub.add_parser("qc-glass", help="check 5: tinted glass the tissue mask takes for tissue, on every "
                                         "CAMELYON16 feature file and CAMELYON17 probe image")
    qg.add_argument("--jobs", type=int, default=4)
```

In `main`:

```python
    if args.cmd == "qc-glass":
        from .glass import run
        rows = run(paths, jobs=args.jobs)
        for ds in ("c16", "c17"):
            rs = [r for r in rows if r["dataset"] == ds]
            fl = [r for r in rs if r["flagged"]]
            print(f"{ds}: {len(rs)} slides, {len(fl)} flagged: "
                  + ", ".join(f"{r['slide_id']} (glass {r['glass']:.3f}, mask {r['mask_fraction']:.2f} → "
                              f"{r['guard_mask_fraction']})" for r in fl[:30]) + (" …" if len(fl) > 30 else ""))
        print(f"table: {paths.qc / 'glass.csv'}; sheet: {paths.qc / 'glass_flagged.png'}")
        return 0
```

- [ ] **Step 5: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_glass.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/glass.py src/camelyon_mil/cli.py tests/test_glass.py
git commit -m "feat(glass): cm qc-glass, tinted glass per slide and a candidate guard, evaluated only (check 5, M3)" -m "<trailers>"
```

### Checkpoint C (controller and owner): the hospital mapping and the H2 set

1. **Run** `uv run cm qc-hospitals` and read the centre table and the matches.
2. **Verify the published scanners per hospital** with a web-fetch agent: Bándi et al., *From detection of individual metastases to classification of lymph node status at the patient level: the CAMELYON17 challenge*, IEEE TMI 2019, its table of centres, scanners and pixel sizes. Also check the CAMELYON17 README in the bucket. Record both sources with their URLs.
3. **Present the evidence to the owner:**
   - which CAMELYON17 centres match CAMELYON16's Radboud (centre 0) and Utrecht (centre 1) on every field;
   - which match none;
   - how this agrees with the paper's scanners and with the README order.

   Recommend a mapping. Settling the H2 set does not require naming all five hospitals: it only needs to know which three centres are new to the model.
4. **The owner decides.** Write `docs/data/hospital-mapping.csv` with the header `dataset,center,hospital,in_c16,basis`: one row per centre, 2 for CAMELYON16 and 5 for CAMELYON17. `in_c16` is `yes` or `no`, and the `no` rows are the H2 set. `basis` cites the evidence in one line.
5. **Commit:** `docs(data): the hospital mapping and the H2 set (owner decision, check 3)`.

If the evidence cannot separate the centres, the owner chooses between:
- (a) the README order, as a stated assumption, with a sensitivity analysis over the plausible alternatives;
- (b) deferring H2 to named centres only.

Ledger the choice.

### Checkpoint D (controller and owner): duplicates

1. **Run** `uv run cm qc-overlap`, then `open data/qc/overlap_pairs.png`.
2. **Present to the owner:**
   - the candidates, if any;
   - otherwise the nearest pairs and the distance distribution: minimum and fifth percentile of `overlap_nearest.csv`, against `MAX_DISTANCE`.
3. **The owner judges each candidate** as `duplicate` or `distinct`. Write `docs/data/c17_duplicates.csv` with the header `c17_slide,patient_id,other_slide,distance,decision,note` and one row per c16–c17 or c17–c17 candidate. Write a header-only file if there are none.
   - For a `c17-c17` pair, record the row under the slide of the higher patient number.
   - A `c16-c16` candidate is reported in the validation report, but is not a CAMELYON17 exclusion.
4. **Commit:** `docs(data): the owner's verdict on each near-duplicate candidate (check 4)`.

### Checkpoint E (controller and owner): tinted glass

1. **Run** `uv run cm qc-glass`, then `open data/qc/glass_flagged.png`.
2. **Present to the owner:**
   - how many CAMELYON17 slides have tinted glass, by centre;
   - how many CAMELYON16 slides the candidate guard would change. Expected: only test_116, whose `guard_recall` is in the table;
   - the three options from the review item M3:
     - (a) **no guard:** CAMELYON17 keeps the CAMELYON16 mask unchanged;
     - (b) **one guard:** it becomes part of `MASK_METHOD`. CAMELYON16 files the guard does not change are relabelled to the new method after a check that the recomputed mask is identical, and only the changed ones are re-extracted;
     - (c) **per-dataset masks:** CAMELYON17 alone gets the guard, under its own `MASK_METHOD`.

   Recommend one.
3. **The owner decides.** Record the decision with its reason and the numbers in `docs/notes/tissue-mask.md`, under a new section *CAMELYON17: the tinted-glass decision (2026-12-xx)*.
   - If (b) or (c): the rule's exact definition (as `glass.guard_threshold`) goes into the SAP. Implementing it in the extraction is a Plan 3 task, before any training.
4. **Commit:** `docs(tissue-mask): the tinted-glass decision for CAMELYON17 (owner, check 5)`.

---

### Task 7: The patient split

**Files:**
- Create: `src/camelyon_mil/split.py`
- Modify: `src/camelyon_mil/config.py` (`SPLIT_SEED`, `N_ADAPT_PER_CENTRE`)
- Modify: `src/camelyon_mil/cli.py` (`split`)
- Modify: `tests/test_manifest.py` (the census allowlist adds `split.py`)
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes:
  - `manifest.read_records`, `manifest.write_dicts`, `manifest.C17_LABELS` (Task 2);
  - `config.Paths.docs_data` (Task 1);
  - `docs/data/c17_duplicates.csv` (checkpoint D).
- Produces:
  - `split.POSITIVE_STAGES`, `NEGATIVE_STAGES`, `SplitError`;
  - `patient_positive(stage) -> bool`;
  - `allocate(sizes: dict[bool, int], n_adapt: int, rng) -> dict[bool, int]`;
  - `split_patients(patients: list[tuple[str, int, bool]], n_adapt=5, seed=SPLIT_SEED) -> dict[str, str]`;
  - `read_duplicates(path) -> dict[str, str]`, giving patient_id → note;
  - `apply_duplicates(roles, duplicates) -> dict[str, tuple[str, str]]`;
  - `run(paths, seed=SPLIT_SEED) -> list[dict]`.

  `run` writes three files:
  - `docs/data/c17_split.csv`, with columns `patient_id,center,role,note`;
  - `data/meta/c17_adaptation_labels.csv`, with columns `slide_id,patient_id,center,stage,patient_stage`;
  - `data/meta/c17_split_counts.csv`, with columns `center,role,patients,patients_positive,slides,slides_negative,slides_itc,slides_micro,slides_macro`.

- [ ] **Step 1: Write the failing tests**

`tests/test_split.py`:

```python
import csv

import numpy as np
import pytest

from camelyon_mil import config, manifest, split
from camelyon_mil.manifest import SlideRecord


def _patients(n_pos_per_centre=(8, 9, 10, 4, 0)):
    out = []
    for c, n_pos in enumerate(n_pos_per_centre):
        for k in range(20):
            out.append((f"patient_{20 * c + k:03d}", c, k < n_pos))
    return out


def test_stage_to_node_status():
    assert split.patient_positive("pN1mi") and split.patient_positive("pN2")
    assert not split.patient_positive("pN0") and not split.patient_positive("pN0(i+)")    # ITC is node-negative
    with pytest.raises(split.SplitError):
        split.patient_positive("pNx")


@pytest.mark.parametrize("sizes, want", [({False: 12, True: 8}, {False: 3, True: 2}),
                                         ({False: 11, True: 9}, {False: 3, True: 2}),
                                         ({False: 16, True: 4}, {False: 4, True: 1}),
                                         ({False: 20}, {False: 5})])
def test_allocate_is_proportional_by_largest_remainder(sizes, want):
    assert split.allocate(sizes, 5, np.random.default_rng(0)) == want


def test_a_tie_is_broken_at_random_but_the_total_holds():
    seen = {split.allocate({False: 10, True: 10}, 5, np.random.default_rng(s))[True] for s in range(40)}
    assert seen == {2, 3}
    with pytest.raises(split.SplitError):
        split.allocate({False: 3}, 5, np.random.default_rng(0))


def test_each_centre_gives_five_patients_stratified_and_the_rest_are_held_out():
    pts = _patients()                                    # positives per centre: 8, 9, 10, 4, 0 of 20
    roles = split.split_patients(pts, seed=7)
    assert set(roles) == {p for p, _, _ in pts} and set(roles.values()) == {"adaptation", "held-out"}
    want_pos = {8: {2}, 9: {2}, 10: {2, 3}, 4: {1}, 0: {0}}         # 10 of 20 is a tie: 2 or 3
    for c in range(5):
        mine = [(p, pos) for p, cc, pos in pts if cc == c]
        assert sum(roles[p] == "adaptation" for p, _ in mine) == 5
        n_pos = sum(pos for _, pos in mine)
        assert sum(pos for p, pos in mine if roles[p] == "adaptation") in want_pos[n_pos]


def test_the_split_depends_on_the_seed_only_never_on_input_order():
    pts = _patients()
    shuffled = [pts[i] for i in np.random.default_rng(1).permutation(len(pts))]
    assert split.split_patients(pts, seed=7) == split.split_patients(shuffled, seed=7)
    assert split.split_patients(pts, seed=7) != split.split_patients(pts, seed=8)


def test_a_held_out_duplicate_is_excluded_and_an_adaptation_one_keeps_its_role():
    roles = {"patient_001": "held-out", "patient_002": "adaptation", "patient_003": "held-out"}
    dup = {"patient_001": "duplicate of tumor_010 (patient_001_node_2)",
           "patient_002": "duplicate of normal_020 (patient_002_node_0)"}
    got = split.apply_duplicates(roles, dup)
    assert got["patient_001"] == ("excluded", dup["patient_001"])
    assert got["patient_002"] == ("adaptation", dup["patient_002"])
    assert got["patient_003"] == ("held-out", "")


def test_read_duplicates(tmp_path):
    p = tmp_path / "d.csv"
    with pytest.raises(split.SplitError, match="missing"):
        split.read_duplicates(p)
    p.write_text("c17_slide,patient_id,other_slide,distance,decision,note\n")
    assert split.read_duplicates(p) == {}
    p.write_text("c17_slide,patient_id,other_slide,distance,decision,note\n"
                 "patient_001_node_2,patient_001,tumor_010,3,duplicate,\n"
                 "patient_004_node_0,patient_004,normal_020,9,distinct,\n")
    assert split.read_duplicates(p) == {"patient_001": "duplicate of tumor_010 (patient_001_node_2)"}
    p.write_text("c17_slide,patient_id,other_slide,distance,decision,note\npatient_001_node_2,patient_001,x,3,maybe,\n")
    with pytest.raises(split.SplitError, match="maybe"):
        split.read_duplicates(p)
```

The end-to-end tests of `run`:

```python
def _project(tmp_path, seed=7):
    """A manifest of 100 patients × 5 nodes, their labels, and one confirmed duplicate of a held-out patient."""
    paths = config.project_paths(tmp_path)
    pts = _patients()
    recs, labels = [], []
    for pid, c, pos in pts:
        labels.append({"slide_id": pid, "level": "patient", "stage": "pN1" if pos else "pN0", "center": str(c)})
        for n in range(5):
            sid = f"{pid}_node_{n}"
            recs.append(SlideRecord(sid, "c17", "labelled", c, pid, f"CAMELYON17/images/{sid}.tif", 1, "", ""))
            stage = "macro" if pos and n == 0 else ("itc" if not pos and n == 1 else "negative")
            labels.append({"slide_id": sid, "level": "slide", "stage": stage, "center": str(c)})
    manifest.write_records(paths.manifest, recs)
    manifest.write_dicts(paths.sealed / "c17_labels.csv", labels)
    held = sorted(p for p, r in split.split_patients(pts, seed=seed).items() if r == "held-out")[0]
    dup = paths.docs_data / "c17_duplicates.csv"
    dup.parent.mkdir(parents=True)
    dup.write_text("c17_slide,patient_id,other_slide,distance,decision,note\n"
                   f"{held}_node_3,{held},tumor_010,2,duplicate,\n")
    return paths, held


def test_run_writes_the_split_without_labels_and_the_counts(tmp_path):
    paths, held = _project(tmp_path)
    rows = split.run(paths, seed=7)
    text = (paths.docs_data / "c17_split.csv").read_text()
    assert len(rows) == 100 and text.count("\n") == 101
    for leak in ("pN", "macro", "micro", "itc", "negative"):
        assert leak not in text, leak
    roles = {r["patient_id"]: r for r in rows}
    assert roles[held]["role"] == "excluded" and "tumor_010" in roles[held]["note"]
    for c in range(5):
        assert sum(r["role"] == "adaptation" for r in rows if r["center"] == c) == 5
    with open(paths.meta / "c17_adaptation_labels.csv") as f:
        adapt = list(csv.DictReader(f))
    assert len(adapt) == 125
    assert {a["patient_id"] for a in adapt} == {p for p, r in roles.items() if r["role"] == "adaptation"}
    with open(paths.meta / "c17_split_counts.csv") as f:
        counts = list(csv.DictReader(f))
    assert sum(int(c["slides"]) for c in counts) == 500 and sum(int(c["patients"]) for c in counts) == 100
    excluded = [c for c in counts if c["role"] == "excluded"]
    assert sum(int(c["patients"]) for c in excluded) == 1
    assert all(c["patients_positive"] == "" and c["slides_macro"] == "" for c in excluded)   # no label


def test_the_split_is_drawn_once(tmp_path):
    paths, _ = _project(tmp_path)
    split.run(paths, seed=7)
    before = (paths.docs_data / "c17_split.csv").read_bytes()
    split.run(paths, seed=7)
    assert (paths.docs_data / "c17_split.csv").read_bytes() == before      # the same inputs: left as it is
    (paths.docs_data / "c17_duplicates.csv").write_text("c17_slide,patient_id,other_slide,distance,decision,note\n")
    with pytest.raises(split.SplitError, match="would change"):
        split.run(paths, seed=7)
```

Append to `tests/test_cli.py`:

```python
def test_split_without_the_duplicates_decision_exits_1_and_says_why(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    pids = [f"patient_{k:03d}" for k in range(5)]                 # one centre of 5 patients, one node each
    manifest.write_records(paths.manifest, [manifest.SlideRecord(f"{p}_node_0", "c17", "labelled", 0, p, "k", 1, "",
                                                                 "") for p in pids])
    manifest.write_dicts(paths.sealed / "c17_labels.csv",
                         [{"slide_id": p, "level": "patient", "stage": "pN0", "center": "0"} for p in pids]
                         + [{"slide_id": f"{p}_node_0", "level": "slide", "stage": "negative", "center": "0"}
                            for p in pids])
    assert cli.main(["split"]) == 1
    assert "c17_duplicates.csv is missing" in capsys.readouterr().err
    assert not (paths.docs_data / "c17_split.csv").exists()
```

Extend the census test in `tests/test_manifest.py`:

```python
def test_only_config_bucket_and_manifest_mention_sealed():
    src = Path(manifest.__file__).parent
    assert {p.name for p in src.glob("*.py") if "sealed" in p.read_text().lower()} == {
        "config.py", "bucket.py", "manifest.py", "split.py"}
```

Rename the test to `test_only_config_bucket_manifest_and_split_mention_sealed`.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_split.py tests/test_manifest.py`
Expected: FAIL. `split` cannot be imported, and the census test fails until `split.py` exists.

- [ ] **Step 3: Implement**

In `src/camelyon_mil/config.py`, after `HED_SIGMA`:

```python
SPLIT_SEED = 2017          # the CAMELYON17 patient split (split.py): fixed before the split is drawn, drawn once
N_ADAPT_PER_CENTRE = 5     # adaptation patients per CAMELYON17 centre; the other 15 are held out (spec §4.2)
```

`src/camelyon_mil/split.py`:

```python
"""The CAMELYON17 patient split (spec §4.2): per centre, 5 patients for adaptation and 15 held out, stratified by
node status (pN1mi or worse), with a fixed seed (config.SPLIT_SEED), drawn once.

The one reader of data/sealed/c17_labels.csv before the evaluation. It writes:
- docs/data/c17_split.csv: patient_id, center, role (adaptation, held-out, excluded), note. No label: the file is
  committed and stamped with the SAP (stamp 1) before any training. An existing file is never rewritten with another
  result (SplitError): the split is drawn once;
- data/meta/c17_adaptation_labels.csv: the slide labels of the adaptation patients, for adapt (Plan 4);
- data/meta/c17_split_counts.csv: per centre and role, numbers of patients and slides by class, for the SAP's
  precision statement. Counts, not labels: an excluded patient's classes are left blank, as they would be its label.
The held-out labels stay sealed until stamp 2.

A held-out patient with a slide the owner confirmed as a near duplicate (check 4, docs/data/c17_duplicates.csv) is
excluded, not replaced: the SAP's rule. The split is drawn before the exclusions and does not depend on them."""
from __future__ import annotations

import csv
import io
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import N_ADAPT_PER_CENTRE, SPLIT_SEED, Paths
from .manifest import C17_LABELS, read_records, write_dicts

POSITIVE_STAGES = frozenset({"pN1mi", "pN1", "pN2", "pN3"})   # node status pN1mi or worse
NEGATIVE_STAGES = frozenset({"pN0", "pN0(i+)"})               # ITC only is node-negative (spec decision 4)
SLIDE_STAGES = ("negative", "itc", "micro", "macro")
SPLIT_CSV = "c17_split.csv"
ADAPT_LABELS = "c17_adaptation_labels.csv"
COUNTS_CSV = "c17_split_counts.csv"
DUPLICATES_CSV = "c17_duplicates.csv"


class SplitError(RuntimeError):
    """The split cannot be drawn, or would change a split already written."""


def patient_positive(stage: str) -> bool:
    if stage in POSITIVE_STAGES:
        return True
    if stage in NEGATIVE_STAGES:
        return False
    raise SplitError(f"unknown pN stage {stage!r}")


def allocate(sizes: dict[bool, int], n_adapt: int, rng: np.random.Generator) -> dict[bool, int]:
    """Adaptation places per stratum, in proportion to the strata's sizes, rounded by largest remainder; equal
    remainders are ordered at random (one draw per stratum, in the order False, True)."""
    total = sum(sizes.values())
    if not 0 < n_adapt <= total:
        raise SplitError(f"cannot take {n_adapt} of {total} patients")
    strata = sorted(sizes)
    quota = {s: n_adapt * sizes[s] / total for s in strata}
    out = {s: math.floor(quota[s]) for s in strata}
    tiebreak = dict(zip(strata, rng.random(len(strata)), strict=True))
    for s in sorted(strata, key=lambda s: (-(quota[s] - out[s]), tiebreak[s]))[: n_adapt - sum(out.values())]:
        out[s] += 1
    return out


def split_patients(patients: list[tuple[str, int, bool]], n_adapt: int = N_ADAPT_PER_CENTRE,
                   seed: int = SPLIT_SEED) -> dict[str, str]:
    """patients: (patient_id, center, positive) → patient_id → "adaptation" | "held-out". One Generator, seeded once,
    drawn from centre by centre (ascending): the tie-break, then the negative stratum, then the positive one, each
    sorted by patient_id before its draw. The split depends only on the seed and the data, never on input order."""
    if len({p for p, _, _ in patients}) != len(patients):
        raise SplitError("a patient is listed twice")
    rng = np.random.default_rng(seed)
    by_centre: dict[int, dict[bool, list[str]]] = defaultdict(lambda: {False: [], True: []})
    for pid, centre, positive in patients:
        by_centre[centre][bool(positive)].append(pid)
    roles: dict[str, str] = {}
    for centre in sorted(by_centre):
        strata = {s: sorted(ids) for s, ids in by_centre[centre].items() if ids}
        take = allocate({s: len(ids) for s, ids in strata.items()}, n_adapt, rng)
        for s in sorted(strata):
            chosen = set(rng.choice(strata[s], size=take[s], replace=False).tolist()) if take[s] else set()
            roles.update({pid: "adaptation" if pid in chosen else "held-out" for pid in strata[s]})
    return roles


def read_duplicates(path: Path) -> dict[str, str]:
    """patient_id → note, for the CAMELYON17 slides the owner confirmed as duplicates (decision "duplicate")."""
    if not path.exists():
        raise SplitError(f"{path} is missing: run `cm qc-overlap` and record the owner's decisions there (a file with "
                         "only the header if there is no candidate)")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if bad := sorted({r["decision"] for r in rows} - {"duplicate", "distinct"}):
        raise SplitError(f"{path}: decision must be 'duplicate' or 'distinct', not {bad}")
    out: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["decision"] == "duplicate":
            out[r["patient_id"]].append(f"duplicate of {r['other_slide']} ({r['c17_slide']})")
    return {p: "; ".join(notes) for p, notes in out.items()}


def apply_duplicates(roles: dict[str, str], duplicates: dict[str, str]) -> dict[str, tuple[str, str]]:
    """patient_id → (role, note). A held-out patient with a confirmed duplicate is excluded; an adaptation patient
    keeps its role, with the note: adaptation never touches an evaluated label."""
    out = {}
    for pid, role in roles.items():
        note = duplicates.get(pid, "")
        out[pid] = ("excluded" if note and role == "held-out" else role, note)
    return out


def _csv_text(rows: list[dict], fields: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _write_once(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text() == text:
            return
        raise SplitError(f"{path} exists and this split would change it: the split is drawn once (spec §4.2). Delete "
                         "it only if the change is intended, and record why (before stamp 1: the ledger; after: the "
                         "deviations table)")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _counts(records, final, patient_stage, slide_stage) -> list[dict]:
    acc: dict[tuple[int, str], dict] = {}
    for r in records:
        role = final[r.patient_id][0]
        a = acc.setdefault((r.center, role), {"center": r.center, "role": role, "patients": set(),
                                              "positive": set(), "slides": 0, **dict.fromkeys(SLIDE_STAGES, 0)})
        a["patients"].add(r.patient_id)
        if patient_positive(patient_stage[r.patient_id]):
            a["positive"].add(r.patient_id)
        a["slides"] += 1
        a[slide_stage[r.slide_id]] += 1
    out = []
    for _, a in sorted(acc.items()):
        row = {"center": a["center"], "role": a["role"], "patients": len(a["patients"]),
               "patients_positive": len(a["positive"]), "slides": a["slides"],
               **{f"slides_{s}": a[s] for s in SLIDE_STAGES}}
        if a["role"] == "excluded":       # a handful of patients: their classes would be their labels
            row.update({"patients_positive": "", **{f"slides_{s}": "" for s in SLIDE_STAGES}})
        out.append(row)
    return out


def run(paths: Paths, seed: int = SPLIT_SEED) -> list[dict]:
    records = sorted((r for r in read_records(paths.manifest) if r.dataset == "c17"), key=lambda r: r.slide_id)
    centre_of = {r.patient_id: r.center for r in records}
    with open(paths.sealed / C17_LABELS, newline="") as f:
        labels = list(csv.DictReader(f))
    patient_stage = {d["slide_id"]: d["stage"] for d in labels if d["level"] == "patient"}
    slide_stage = {d["slide_id"]: d["stage"] for d in labels if d["level"] == "slide"}
    if set(patient_stage) != set(centre_of) or set(slide_stage) != {r.slide_id for r in records}:
        raise SplitError("the CAMELYON17 labels and the manifest name different patients or slides")
    if bad := sorted(set(slide_stage.values()) - set(SLIDE_STAGES)):
        raise SplitError(f"unknown slide stages {bad}")
    roles = split_patients([(p, centre_of[p], patient_positive(patient_stage[p])) for p in sorted(centre_of)],
                           seed=seed)
    final = apply_duplicates(roles, read_duplicates(paths.docs_data / DUPLICATES_CSV))
    rows = [{"patient_id": p, "center": centre_of[p], "role": final[p][0], "note": final[p][1]} for p in sorted(final)]
    _write_once(paths.docs_data / SPLIT_CSV, _csv_text(rows, ["patient_id", "center", "role", "note"]))
    write_dicts(paths.meta / ADAPT_LABELS,
                [{"slide_id": r.slide_id, "patient_id": r.patient_id, "center": r.center,
                  "stage": slide_stage[r.slide_id], "patient_stage": patient_stage[r.patient_id]}
                 for r in records if final[r.patient_id][0] == "adaptation"])
    write_dicts(paths.meta / COUNTS_CSV, _counts(records, final, patient_stage, slide_stage))
    return rows
```

- [ ] **Step 4: Add `cm split`**

In `build_parser`:

```python
    sub.add_parser("split", help="draw the CAMELYON17 patient split once (docs/data/c17_split.csv; needs "
                                 "docs/data/c17_duplicates.csv)")
```

In `main`:

```python
    if args.cmd == "split":
        from collections import Counter

        from .split import SplitError, run
        try:
            rows = run(paths)
        except SplitError as e:
            print(f"cm split: {e}", file=sys.stderr)
            return 1
        by = Counter((r["center"], r["role"]) for r in rows)
        for c in sorted({r["center"] for r in rows}):
            print(f"centre {c}: " + ", ".join(f"{role} {by[(c, role)]}" for role in ("adaptation", "held-out",
                                                                                   "excluded")))
        print(f"split: {paths.docs_data / 'c17_split.csv'}; counts: {paths.meta / 'c17_split_counts.csv'}")
        return 0
```

The printout shows roles per centre, never a label.

- [ ] **Step 5: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_split.py tests/test_manifest.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/split.py src/camelyon_mil/config.py src/camelyon_mil/cli.py tests/test_split.py tests/test_manifest.py
git commit -m "feat(split): cm split, the CAMELYON17 patient split, stratified per centre, drawn once, no label in its file" -m "<trailers>"
```

### Checkpoint F (controller): draw the split

1. **Check the decisions are committed:** `docs/data/c17_duplicates.csv` must be committed (checkpoint D).
2. **Draw it once:** run `uv run cm split`. Expect 5 adaptation patients per centre.
3. **Read only the files without labels:**
   - `docs/data/c17_split.csv` (roles only);
   - `data/meta/c17_split_counts.csv` (aggregates).
4. **Commit `docs/data/c17_split.csv`:** `data(split): the CAMELYON17 patient split, seed 2017 (drawn once)`.

---

### Task 8: The data-validation report

**Files:**
- Create: `src/camelyon_mil/gitinfo.py`, `src/camelyon_mil/validation.py`
- Modify: `src/camelyon_mil/cli.py` (`data-report`)
- Test: `tests/test_validation.py`

**Interfaces:**
- Consumes:
  - `manifest.check_written(paths)` (Task 2), `features.feature_files` (Task 1);
  - the CSVs of Tasks 4–7 and of `cm qc-tumour` and `cm qc-tissue`: `data/qc/tumour_coverage.csv` and `data/qc/tissue_dice.csv`, with the columns as written by `cli.py` today;
  - `docs/data/hospital-mapping.csv`, `docs/data/c17_duplicates.csv`, `docs/data/c17_split.csv`;
  - `data/meta/c17_split_counts.csv`;
  - `data/qc/probe/<set>/failures.csv`;
  - `data/logs/failures-<set>.csv`, if present.
- Produces:
  - `gitinfo.git_head(root) -> str`;
  - `gitinfo.tracked_changes(root) -> list[str]`;
  - `gitinfo.is_tracked(root, rel) -> bool`;
  - `validation.C16_TEST_POSITIVE = 49` and `C16_TEST_NEGATIVE = 80`, the published class counts (spec §2);
  - `hanley_mcneil_halfwidth(auc, n_pos, n_neg, z=1.959964) -> float`;
  - `build_report(paths) -> str`;
  - `write_report(paths) -> Path`, which writes `docs/data-validation.md`.

- [ ] **Step 1: Write the failing tests**

`tests/test_validation.py`:

```python
import csv
import json
import subprocess

import h5py
import pytest

from camelyon_mil import config, gitinfo, glass, hospitals, validation

GIT = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *GIT, *args], check=True, capture_output=True)


def _h5(path, **attrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["complete"] = True
        for k, v in {"mask_method": config.MASK_METHOD, **attrs}.items():
            f.attrs[k] = json.dumps(v)


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_hanley_mcneil_reproduces_the_spec():
    assert validation.hanley_mcneil_halfwidth(0.95, 49, 80) == pytest.approx(0.0441, abs=5e-4)    # spec: ±0.045
    assert validation.hanley_mcneil_halfwidth(0.95, 98, 160) < validation.hanley_mcneil_halfwidth(0.95, 49, 80)


def test_gitinfo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-qm", "x")
    assert len(gitinfo.git_head(tmp_path)) == 40 and gitinfo.tracked_changes(tmp_path) == []
    (tmp_path / "b.txt").write_text("untracked")
    assert gitinfo.tracked_changes(tmp_path) == []
    assert gitinfo.is_tracked(tmp_path, "a.txt") and not gitinfo.is_tracked(tmp_path, "b.txt")
    (tmp_path / "a.txt").write_text("2")
    assert gitinfo.tracked_changes(tmp_path)


def test_a_report_without_inputs_names_the_commands(tmp_path):
    text = validation.build_report(config.project_paths(tmp_path))
    assert text.startswith("# Data validation\n") and "not run yet: `cm metadata`" in text
    for cmd in ("cm probe --set c17", "cm qc-hospitals", "cm qc-overlap", "cm qc-glass", "cm qc-tumour",
                "cm qc-tissue", "cm split"):
        assert f"`{cmd}`" in text, cmd


def test_a_full_report_shows_each_checks_numbers(tmp_path):
    paths = config.project_paths(tmp_path)
    _h5(paths.features / "c16" / "normal_001.h5", fetch="whole", md5_verified=True)
    _h5(paths.features / "c16" / "normal_002.h5", fetch="range", md5_verified=False)
    share = {f + "_share": 1.0 for f in hospitals.FIELDS}
    _csv(paths.qc / "hospital_centres.csv",
         [{"dataset": d, "center": c, "slides": 2, **dict.fromkeys(hospitals.FIELDS, m), **share}
          for d, c, m in (("c16", 0, "3D Histech"), ("c17", 3, "Philips"))])
    _csv(paths.qc / "hospital_matches.csv", [{"c17_center": 3, "c16_center": 0, "fields_equal": 0, "differ": "vendor"}])
    _csv(paths.docs_data / "hospital-mapping.csv",
         [{"dataset": "c17", "center": 3, "hospital": "Rijnstate", "in_c16": "no", "basis": "scanner"}])
    _csv(paths.qc / "overlap_candidates.csv", [{"kind": "c16-c17", "a": "normal_001", "b": "patient_060_node_1",
                                                "distance": 3}])
    _csv(paths.qc / "overlap_nearest.csv",
         [{"c17_slide": "patient_060_node_1", "patient_id": "patient_060", "nearest_c16": "normal_001", "distance": 3},
          {"c17_slide": "patient_061_node_0", "patient_id": "patient_061", "nearest_c16": "normal_002",
           "distance": 25}])
    _csv(paths.docs_data / "c17_duplicates.csv",
         [{"c17_slide": "patient_060_node_1", "patient_id": "patient_060", "other_slide": "normal_001",
           "distance": 3, "decision": "duplicate", "note": ""}])
    _csv(paths.docs_data / "c17_split.csv",
         [{"patient_id": "patient_060", "center": 3, "role": "excluded", "note": "duplicate of normal_001"},
          {"patient_id": "patient_061", "center": 3, "role": "held-out", "note": ""}])
    _csv(paths.qc / "tumour_coverage.csv",
         [{"slide_id": "tumor_001", "mask_method": "m", "lesions": 7, "tumour_mm2": 1, "pct_in_mask": 100,
           "pct_in_tiles": 99.3, "lesions_missed": 0, "lesions_unmeasured": 0, "lesions_excluded": 1,
           "lesions_excluded_missed": 0}])
    _csv(paths.qc / "tissue_dice.csv",
         [{"slide_id": "normal_001", "mask_method": "m", "dice": 0.9, "precision": 0.95, "recall": 0.85},
          {"slide_id": "normal_002", "mask_method": "m", "dice": 0.7, "precision": 0.9, "recall": 0.6}])
    _csv(paths.qc / "glass.csv",
         [{**dict.fromkeys(glass.COLUMNS, ""), "dataset": "c16", "slide_id": "test_116", "center": 1, "glass": 0.133,
           "mask_fraction": 0.998, "flagged": True, "guard_threshold": 0.164, "guard_mask_fraction": 0.31,
           "recall": 0.99, "guard_recall": 0.8}])
    _csv(paths.meta / "c17_split_counts.csv",
         [{"center": 3, "role": "held-out", "patients": 15, "patients_positive": 6, "slides": 75,
           "slides_negative": 55, "slides_itc": 5, "slides_micro": 5, "slides_macro": 10},
          {"center": 3, "role": "excluded", "patients": 1, "patients_positive": "", "slides": 5,
           "slides_negative": "", "slides_itc": "", "slides_micro": "", "slides_macro": ""}])
    text = validation.build_report(paths)
    assert "| range | no | 1 |" in text and "| whole | yes | 1 |" in text
    assert "Rijnstate" in text and "c16-c17 1" in text and "duplicates: 1" in text
    assert "excluded from the held-out set: patient_060" in text
    assert "7 lesions" in text and "0 missed" in text and "dice median 0.800" in text
    assert "c16: 1 of 1 slides flagged" in text
    assert f"{validation.hanley_mcneil_halfwidth(0.95, 15, 60):.3f}" in text and "centres 3" in text
    assert f"{validation.hanley_mcneil_halfwidth(0.95, 49, 80):.3f}" in text


def test_write_report(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "x").write_text("x")
    _git(tmp_path, "add", "x")
    _git(tmp_path, "commit", "-qm", "x")
    out = validation.write_report(config.project_paths(tmp_path))
    first, second = out.read_text().splitlines()[:2]
    assert out == tmp_path / "docs" / "data-validation.md" and first == "# Data validation"
    assert "`cm data-report`" in second and gitinfo.git_head(tmp_path) in second
```

`check_written` itself is tested in Task 2; here the manifest is absent, so section 2 says "not run yet".

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest -q tests/test_validation.py`
Expected: FAIL (no module).

- [ ] **Step 3: Implement `gitinfo.py`**

```python
"""The git state a report or a stamp records."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def git_head(root: Path) -> str:
    r = _git(root, "rev-parse", "HEAD")
    if r.returncode:
        raise RuntimeError(f"git rev-parse HEAD in {root}: {r.stderr.strip()}")
    return r.stdout.strip()


def tracked_changes(root: Path) -> list[str]:
    """`git status --porcelain` lines for tracked files that differ from HEAD (untracked files are not listed)."""
    r = _git(root, "status", "--porcelain", "--untracked-files=no")
    if r.returncode:
        raise RuntimeError(f"git status in {root}: {r.stderr.strip()}")
    return [line for line in r.stdout.splitlines() if line.strip()]


def is_tracked(root: Path, rel: str) -> bool:
    return _git(root, "ls-files", "--error-unmatch", rel).returncode == 0
```

- [ ] **Step 4: Implement `validation.py`**

Do not write the word "sealed" anywhere in this module: the census test forbids it. Write "the CAMELYON17 labels" instead.

```python
"""docs/data-validation.md: the data checks of spec §4.5, gathered from the files the checks wrote.

`cm data-report` recomputes only the manifest counts and the fetch provenance; every other section reads the CSVs of
the check command it names, and says "not run yet" while its file is missing. The report is generated: change a
check, then rerun it and this command."""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .config import Paths
from .features import FeatureSetError, feature_files
from .gitinfo import git_head
from .hospitals import FIELDS
from .manifest import check_written
from .overlap import MAX_DISTANCE
from .store import read_attrs

C16_TEST_POSITIVE = 49     # CAMELYON16 test: 49 slides with metastases, 80 without (Ehteshami Bejnordi et al. 2017)
C16_TEST_NEGATIVE = 80
PLANNING_AUC = 0.95
ROLES = ("adaptation", "held-out", "excluded")


def hanley_mcneil_halfwidth(auc: float, n_pos: int, n_neg: int, z: float = 1.959964) -> float:
    """Half-width of a 95 % CI of an AUC (Hanley & McNeil, Radiology 1982), for planning only."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return z * math.sqrt(var)


def _rows(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def _not_run(*commands: str) -> str:
    return "not run yet: " + ", then ".join(f"`{c}`" for c in commands)


def _integrity(paths: Paths) -> list[str]:
    try:
        files = feature_files(paths, "c16")
    except FeatureSetError as e:
        return [f"The CAMELYON16 feature files cannot be read: {e}"]
    if not files:
        return [_not_run("cm extract --set c16")]
    n: Counter = Counter()
    for p in files.values():
        a = read_attrs(p)
        n[(a.get("fetch", "unknown"), bool(a.get("md5_verified", False)))] += 1
    rows = [{"fetch": f, "md5_verified": "yes" if v else "no", "slides": k} for (f, v), k in sorted(n.items())]
    return [f"CAMELYON16, {len(files)} feature files, by how each slide was fetched:",
            _table(rows, ["fetch", "md5_verified", "slides"]),
            "A range-fetched slide's MD5 cannot be checked; its integrity rests on the checks of "
            "`docs/notes/range-reads.md`.",
            "CAMELYON17: pending, until the CAMELYON17 extraction (Plan 3)."]


def _counts(paths: Paths) -> list[str]:
    try:
        problems = check_written(paths)
    except FileNotFoundError:
        return [_not_run("cm metadata")]
    if not problems:
        return ["The manifest reproduces the documented counts (spec §2)."]
    return ["The manifest differs from the documented counts:", "\n".join(f"- {p}" for p in problems)]


def _hospitals(paths: Paths) -> list[str]:
    centres = _rows(paths.qc / "hospital_centres.csv")
    if centres is None:
        return [_not_run("cm probe --set c16", "cm probe --set c17", "cm qc-hospitals")]
    cols = ["dataset", "center", "slides"] + [c for f in ("manufacturer", "mpp", "tile", "compression", "jpegtables")
                                               for c in (f, f + "_share")]
    full = [m for m in _rows(paths.qc / "hospital_matches.csv") or [] if int(m["fields_equal"]) == len(FIELDS)]
    out = ["Each centre's most common value per field, and the share of its slides that have it "
           "(`data/qc/hospital_centres.csv`):", _table(centres, cols),
           f"CAMELYON17 centres equal to a CAMELYON16 centre on all {len(FIELDS)} fields: "
           + (", ".join(f"c17 {m['c17_center']} = c16 {m['c16_center']}" for m in full) or "none") + "."]
    decision = _rows(paths.docs_data / "hospital-mapping.csv")
    if decision is None:
        out.append("The owner's decision: not recorded yet (`docs/data/hospital-mapping.csv`).")
    else:
        out += ["The owner's decision (`docs/data/hospital-mapping.csv`; the centres with `in_c16 = no` are the H2 "
                "set):", _table(decision, ["dataset", "center", "hospital", "in_c16", "basis"])]
    return out


def _overlap(paths: Paths) -> list[str]:
    cands = _rows(paths.qc / "overlap_candidates.csv")
    if cands is None:
        return [_not_run("cm probe --set c17", "cm qc-overlap")]
    kinds = Counter(c["kind"] for c in cands)
    out = [f"Candidate pairs (Hamming distance ≤ {MAX_DISTANCE} of 64): "
           + ", ".join(f"{k} {kinds[k]}" for k in ("c16-c17", "c17-c17", "c16-c16")) + "."]
    if nearest := _rows(paths.qc / "overlap_nearest.csv"):
        d = [int(r["distance"]) for r in nearest]
        out.append(f"Each CAMELYON17 slide's nearest CAMELYON16 slide: distance min {min(d)}, median "
                   f"{statistics.median(d):g}, over {len(d)} slides.")
    dups = _rows(paths.docs_data / "c17_duplicates.csv")
    if dups is None:
        out.append("The owner's verdicts: not recorded yet (`docs/data/c17_duplicates.csv`).")
    else:
        confirmed = [r for r in dups if r["decision"] == "duplicate"]
        out.append(f"The owner's verdicts: candidates judged: {len(dups)}; duplicates: {len(confirmed)}"
                   + (" (" + ", ".join(f"{r['c17_slide']} = {r['other_slide']}" for r in confirmed) + ")"
                      if confirmed else "") + ".")
    if (split_rows := _rows(paths.docs_data / "c17_split.csv")) is not None:
        excluded = [r["patient_id"] for r in split_rows if r["role"] == "excluded"]
        out.append(f"Patients excluded from the held-out set: {', '.join(excluded) or 'none'}.")
    return out


def _tissue(paths: Paths) -> list[str]:
    out = []
    if (cov := _rows(paths.qc / "tumour_coverage.csv")) is None:
        out.append(_not_run("cm qc-tumour"))
    else:
        tot = {k: sum(int(r[k]) for r in cov)
               for k in ("lesions", "lesions_missed", "lesions_unmeasured", "lesions_excluded")}
        worst = min(cov, key=lambda r: float(r["pct_in_tiles"]))
        out.append(f"Tumour coverage (`cm qc-tumour`, the gate): {tot['lesions']} lesions on {len(cov)} CAMELYON16 "
                   f"train tumour slides; {tot['lesions_missed']} missed, {tot['lesions_unmeasured']} unmeasured, "
                   f"{tot['lesions_excluded']} wholly inside exclusions. Least tumour area in kept tiles: "
                   f"{float(worst['pct_in_tiles']):.1f} % ({worst['slide_id']}).")
    if (dice := _rows(paths.qc / "tissue_dice.csv")) is None:
        out.append(_not_run("cm qc-tissue"))
    else:
        parts = []
        for k in ("dice", "precision", "recall"):
            v = [float(r[k]) for r in dice]
            w = min(dice, key=lambda r: float(r[k]))
            parts.append(f"{k} median {statistics.median(v):.3f}, min {min(v):.3f} ({w['slide_id']})")
        out.append(f"Agreement with the official CAMELYON16 tissue masks (`cm qc-tissue`, descriptive), "
                   f"{len(dice)} slides: " + "; ".join(parts) + ".")
    if (gl := _rows(paths.qc / "glass.csv")) is None:
        out.append(_not_run("cm qc-glass"))
    else:
        for ds in ("c16", "c17"):
            rs = [r for r in gl if r["dataset"] == ds]
            fl = [r for r in rs if r["flagged"] == "True"]
            out.append(f"Tinted glass, {ds}: {len(fl)} of {len(rs)} slides flagged" + (":" if fl else "."))
            if fl:
                out.append(_table(fl, ["slide_id", "center", "glass", "mask_fraction", "guard_mask_fraction",
                                       "recall", "guard_recall"]))
        out.append("The decision for CAMELYON17: `docs/notes/tissue-mask.md`, *CAMELYON17: the tinted-glass "
                   "decision*.")
    return out


def _exclusions(paths: Paths) -> list[str]:
    def listed(path: Path, absent: str) -> str:
        rows = _rows(path)
        return absent if rows is None else (", ".join(r["slide_id"] for r in rows) or "none")
    c17_extracted = (paths.features / "c17").exists()
    return [f"CAMELYON16 extraction: {listed(paths.logs / 'failures-c16.csv', 'none')}.",
            "CAMELYON17 extraction: " + (listed(paths.logs / "failures-c17.csv", "none") if c17_extracted
                                         else "not run yet (Plan 3)") + ".",
            f"CAMELYON16 probe: {listed(paths.qc / 'probe' / 'c16' / 'failures.csv', 'not run yet')}.",
            f"CAMELYON17 probe: {listed(paths.qc / 'probe' / 'c17' / 'failures.csv', 'not run yet')}.",
            "Only a technical failure excludes a slide (spec §4.5, check 6)."]


def _split_counts(paths: Paths) -> list[dict] | None:
    return _rows(paths.meta / "c17_split_counts.csv")


def _sum(rows: list[dict], col: str) -> int | str:
    """The column's total; "–" for the class columns of excluded patients, which split.py leaves blank."""
    values = [r[col] for r in rows]
    return "–" if "" in values else sum(int(v) for v in values)


def _split(paths: Paths) -> list[str]:
    if (counts := _split_counts(paths)) is None:
        return [_not_run("cm split")]
    cols = ["center", "role", "patients", "patients_positive", "slides", "slides_negative", "slides_itc",
            "slides_micro", "slides_macro"]
    totals = [{"center": "all", "role": role, **{c: _sum(rs, c) for c in cols[2:]}}
              for role in ROLES if (rs := [r for r in counts if r["role"] == role])]
    return ["Patients and slides per centre and role (`data/meta/c17_split_counts.csv`: counts only, no slide's "
            "label):", _table(counts + totals, cols),
            "The split: `docs/data/c17_split.csv` (seed `config.SPLIT_SEED`, drawn once)."]


def _pos_neg(rows: list[dict]) -> tuple[int, int]:
    """Slides positive (micro or macro) and negative (no tumour, or ITC only: negative in the main analysis)."""
    return (sum(int(r["slides_micro"]) + int(r["slides_macro"]) for r in rows),
            sum(int(r["slides_negative"]) + int(r["slides_itc"]) for r in rows))


def _precision(paths: Paths) -> list[str]:
    rows = [{"set": "CAMELYON16 test", "positive": C16_TEST_POSITIVE, "negative": C16_TEST_NEGATIVE}]
    counts = _split_counts(paths)
    if counts is not None:
        held = [r for r in counts if r["role"] == "held-out"]
        p, n = _pos_neg(held)
        rows.append({"set": "CAMELYON17 held-out, all centres", "positive": p, "negative": n})
        if (mapping := _rows(paths.docs_data / "hospital-mapping.csv")) is not None:
            new = sorted({int(m["center"]) for m in mapping if m["dataset"] == "c17" and m["in_c16"] == "no"})
            p, n = _pos_neg([r for r in held if int(r["center"]) in new])
            rows.append({"set": f"H2: the new hospitals (centres {', '.join(map(str, new))}), pooled",
                         "positive": p, "negative": n})
        for c in sorted({int(r["center"]) for r in held}):
            p, n = _pos_neg([r for r in held if int(r["center"]) == c])
            rows.append({"set": f"CAMELYON17 held-out, centre {c}", "positive": p, "negative": n})
    for r in rows:
        r["half-width"] = (f"{hanley_mcneil_halfwidth(PLANNING_AUC, r['positive'], r['negative']):.3f}"
                           if r["positive"] and r["negative"] else "–")
    out = [f"The 95 % half-width of an AUC of {PLANNING_AUC} (Hanley–McNeil), for planning. Slides count as positive "
           "with micro- or macrometastases, as negative without tumour or with ITC only:",
           _table(rows, ["set", "positive", "negative", "half-width"]),
           "Hanley–McNeil treats slides as independent. On CAMELYON17 the SAP's bootstrap resamples patients (5 "
           "nodes each), so its intervals will be wider."]
    if counts is None:
        out.append(_not_run("cm split"))
    return out


SECTIONS: tuple[tuple[str, Callable[[Paths], list[str]]], ...] = (
    ("1. Slide integrity (spec §4.5, check 1)", _integrity),
    ("2. Manifest counts (check 2)", _counts),
    ("3. Hospital mapping (check 3)", _hospitals),
    ("4. CAMELYON16/17 overlap (check 4)", _overlap),
    ("5. Tissue detection (check 5)", _tissue),
    ("6. Exclusions (check 6)", _exclusions),
    ("7. The CAMELYON17 split", _split),
    ("8. Precision of the planned estimates", _precision),
)


def build_report(paths: Paths) -> str:
    try:
        head = git_head(paths.root)
    except RuntimeError:
        head = "unknown (not a git repository)"
    parts = ["# Data validation",
             f"Generated by `cm data-report` on {datetime.now(UTC):%Y-%m-%d} at git commit {head}. Do not edit: "
             "rerun the checks and the command."]
    for title, section in SECTIONS:
        parts += [f"## {title}", *section(paths)]
    return parts[0] + "\n" + "\n\n".join(parts[1:]) + "\n"


def write_report(paths: Paths) -> Path:
    out = paths.root / "docs" / "data-validation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(paths))
    return out
```

The header is two lines: `build_report` joins the title and the generated-by line with a single newline, and everything after with blank lines. `test_write_report` checks that.

- [ ] **Step 5: Add `cm data-report`**

```python
    sub.add_parser("data-report", help="write docs/data-validation.md from the outputs of the data checks")
```

```python
    if args.cmd == "data-report":
        from .validation import write_report
        print(f"wrote {write_report(paths)}")
        return 0
```

- [ ] **Step 6: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_validation.py tests/test_manifest.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass, including the census test.

- [ ] **Step 7: Commit**

```bash
git add src/camelyon_mil/gitinfo.py src/camelyon_mil/validation.py src/camelyon_mil/cli.py tests/test_validation.py
git commit -m "feat(validation): cm data-report, docs/data-validation.md from the checks' outputs, with the precision statement" -m "<trailers>"
```

---

### Task 9: The stamp tool

**Files:**
- Create: `src/camelyon_mil/stamp.py`
- Modify: `src/camelyon_mil/cli.py` (`stamp`, `stamp-verify`, `stamp-upgrade`)
- Modify: `pyproject.toml` and `uv.lock` (`uv add opentimestamps-client`)
- Test: `tests/test_stamp.py`

**Interfaces:**
- Consumes: `gitinfo.git_head`, `tracked_changes`, `is_tracked` (Task 8).
- Produces:
  - `stamp.StampError`;
  - `digest(path) -> str`, the hex SHA-256;
  - `ots_command() -> list[str]`;
  - `create(root, name, files, *, run_ots=True, runner=subprocess.run, now=None) -> Path`, returning the MANIFEST path;
  - `verify(root, name) -> list[str]`, the problems found;
  - `upgrade(root, name, runner=subprocess.run) -> int`;
  - `info(root, name, runner=subprocess.run) -> str`;
  - `parse_manifest(text) -> tuple[dict[str, str], list[tuple[str, str]]]`.

- [ ] **Step 1: Add the dependency**

Run: `uv add opentimestamps-client && uv run ots --version`
Expected: a version prints.

If the package cannot be installed on Python 3.12:
- revert `pyproject.toml` and `uv.lock`;
- report BLOCKED with the error. The controller then rules between `uvx --from opentimestamps-client ots` and a pinned fork.

- [ ] **Step 2: Write the failing tests**

`tests/test_stamp.py`. No test runs the real `ots`: a fake runner stands in for it.

```python
import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from camelyon_mil import cli, gitinfo, stamp

GIT = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]
FILES = ["docs/SAP.md", "docs/data/c17_split.csv"]


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *GIT, *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "docs" / "data").mkdir(parents=True)
    (root / "docs" / "SAP.md").write_text("# SAP\n")
    (root / "docs" / "data" / "c17_split.csv").write_text("patient_id,center,role,note\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "x")
    return root


class FakeOts:
    """Stands in for subprocess.run on the ots client; `stamp` writes a proof unless write=False."""

    def __init__(self, write: bool = True):
        self.calls, self.write = [], write

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.write and cmd[-2] == "stamp":
            Path(cmd[-1] + ".ots").write_bytes(b"proof")
        return subprocess.CompletedProcess(cmd, 0, stdout="info text", stderr="")


def test_create_writes_each_files_sha256_and_the_git_commit(repo):
    m = stamp.create(repo, "stamp1", FILES, run_ots=False, now=datetime(2026, 12, 23, tzinfo=UTC))
    assert m == repo / "stamps" / "stamp1" / "MANIFEST.txt"
    header, entries = stamp.parse_manifest(m.read_text())
    assert header["git commit"] == gitinfo.git_head(repo) and header["created"] == "2026-12-23T00:00:00Z"
    assert entries == [(hashlib.sha256((repo / f).read_bytes()).hexdigest(), f) for f in FILES]


def test_a_stamp_is_never_overwritten(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    with pytest.raises(stamp.StampError, match="never overwritten"):
        stamp.create(repo, "stamp1", FILES, run_ots=False)


def test_uncommitted_changes_to_tracked_files_refuse_the_stamp(repo):
    (repo / "docs" / "SAP.md").write_text("# SAP, edited\n")
    with pytest.raises(stamp.StampError, match="uncommitted"):
        stamp.create(repo, "stamp1", FILES, run_ots=False)


def test_a_file_outside_the_repository_or_missing_is_refused(repo, tmp_path):
    (tmp_path / "x").write_text("x")
    with pytest.raises(stamp.StampError, match="outside the repository"):
        stamp.create(repo, "stamp1", [tmp_path / "x"], run_ots=False)
    with pytest.raises(stamp.StampError, match="not a file"):
        stamp.create(repo, "stamp1", ["docs/none.md"], run_ots=False)
    with pytest.raises(stamp.StampError, match="stamp name"):
        stamp.create(repo, "../x", FILES, run_ots=False)
    assert not (repo / "stamps").exists()


def test_an_untracked_file_is_stamped_and_named_in_the_header(repo):
    (repo / "runs").mkdir()
    (repo / "runs" / "model.pt").write_bytes(b"weights")
    text = stamp.create(repo, "stamp2", [*FILES, "runs/model.pt"], run_ots=False).read_text()
    assert "# not in git: runs/model.pt\n" in text
    assert text.endswith(f"{hashlib.sha256(b'weights').hexdigest()}  runs/model.pt\n")


def test_verify_finds_changed_and_missing_files(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    assert stamp.verify(repo, "stamp1") == []
    (repo / "docs" / "SAP.md").write_text("changed")
    (repo / "docs" / "data" / "c17_split.csv").unlink()
    assert stamp.verify(repo, "stamp1") == ["docs/SAP.md: changed since the stamp",
                                            "docs/data/c17_split.csv: missing"]
    with pytest.raises(stamp.StampError, match="no stamp"):
        stamp.verify(repo, "stamp9")


def test_ots_stamps_the_manifest(repo):
    ots = FakeOts()
    m = stamp.create(repo, "stamp1", FILES, runner=ots)
    assert ots.calls == [([*stamp.ots_command(), "stamp", str(m)], {"check": True})]
    assert m.with_name("MANIFEST.txt.ots").read_bytes() == b"proof"


def test_no_proof_is_an_error_and_the_manifest_stays_for_a_retry(repo):
    with pytest.raises(stamp.StampError, match="no proof"):
        stamp.create(repo, "stamp1", FILES, runner=FakeOts(write=False))
    assert (repo / "stamps" / "stamp1" / "MANIFEST.txt").exists()


def test_upgrade_and_info_call_ots_on_the_proof(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    with pytest.raises(stamp.StampError, match="without OpenTimestamps"):
        stamp.upgrade(repo, "stamp1", runner=FakeOts())
    proof = repo / "stamps" / "stamp1" / "MANIFEST.txt.ots"
    proof.write_bytes(b"proof")
    ots = FakeOts()
    assert stamp.upgrade(repo, "stamp1", runner=ots) == 0
    assert stamp.info(repo, "stamp1", runner=ots) == "info text"
    assert [c[0] for c in ots.calls] == [[*stamp.ots_command(), "upgrade", str(proof)],
                                         [*stamp.ots_command(), "info", str(proof)]]


def test_the_cli_stamps_without_ots_and_verifies(repo, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(repo))
    assert cli.main(["stamp", "stamp1", *FILES, "--no-ots"]) == 0
    assert cli.main(["stamp-verify", "stamp1"]) == 0
    assert "every file matches its hash" in capsys.readouterr().out
    (repo / "docs" / "SAP.md").write_text("changed")
    assert cli.main(["stamp-verify", "stamp1"]) == 1
    assert cli.main(["stamp", "stamp1", *FILES, "--no-ots"]) == 1         # never overwritten
```

- [ ] **Step 3: Implement**

`src/camelyon_mil/stamp.py`:

```python
"""Time stamps by OpenTimestamps (spec decision 7, §5 *Protocol*).

`cm stamp <name> <file>...` writes stamps/<name>/MANIFEST.txt, the SHA-256 of each file and the git commit, then
`ots stamp` sends that file's SHA-256 (only that) to the public OpenTimestamps calendars and saves their proof as
MANIFEST.txt.ots. Within hours the calendars anchor it in a Bitcoin block; `cm stamp-upgrade <name>` then fetches
the complete proof. Anyone can check that the files existed, unchanged, at that time: recompute the hashes (`cm
stamp-verify <name>`) and verify the proof (`ots verify`, or opentimestamps.org). The git commit in the manifest
fixes the whole code tree, since a commit's hash covers every tracked file. A stamp is never overwritten."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .gitinfo import git_head, is_tracked, tracked_changes

STAMPS = "stamps"
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


class StampError(RuntimeError):
    """The stamp cannot be made, or does not match its files."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ots_command() -> list[str]:
    exe = Path(sys.executable).with_name("ots")
    return [str(exe)] if exe.exists() else ["ots"]


def _stamp_dir(root: Path, name: str) -> Path:
    if not _NAME.fullmatch(name):
        raise StampError(f"stamp name {name!r}: lower-case letters, digits and hyphens only")
    return root / STAMPS / name


def _relative(root: Path, f: Path | str) -> str:
    p = Path(f)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        rel = p.relative_to(root.resolve())
    except ValueError:
        raise StampError(f"{f} is outside the repository {root}") from None
    if not p.is_file():
        raise StampError(f"{rel} is not a file")
    return rel.as_posix()


def parse_manifest(text: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    header, entries = {}, []
    for line in text.splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition(": ")
            header[key] = value
        elif line.strip():
            hexd, rel = line.split("  ", 1)
            entries.append((hexd, rel))
    return header, entries


def create(root: Path, name: str, files: list[Path | str], *, run_ots: bool = True,
           runner: Callable[..., subprocess.CompletedProcess] = subprocess.run, now: datetime | None = None) -> Path:
    d = _stamp_dir(root, name)
    if d.exists():
        raise StampError(f"{d} exists: a stamp is never overwritten")
    if changes := tracked_changes(root):
        raise StampError("uncommitted changes to tracked files; commit first, so the git commit describes the code:\n"
                         + "\n".join(changes))
    rels = [_relative(root, f) for f in files]
    if len(set(rels)) != len(rels):
        raise StampError("a file is listed twice")
    untracked = [r for r in rels if not is_tracked(root, r)]
    when = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"# stamp: {name}", f"# created: {when}", f"# git commit: {git_head(root)}",
             "# format: the SHA-256 of each file, two spaces, its path from the repository root"]
    lines += [f"# not in git: {r}" for r in untracked]
    lines += [f"{digest(root / r)}  {r}" for r in rels]
    d.mkdir(parents=True)
    manifest = d / "MANIFEST.txt"
    manifest.write_text("\n".join(lines) + "\n")
    if run_ots:
        runner([*ots_command(), "stamp", str(manifest)], check=True)
        if not manifest.with_name(manifest.name + ".ots").exists():
            raise StampError(f"ots wrote no proof next to {manifest}; the manifest stays: run "
                             f"`{' '.join(ots_command())} stamp {manifest}` again by hand")
    return manifest


def verify(root: Path, name: str) -> list[str]:
    manifest = _stamp_dir(root, name) / "MANIFEST.txt"
    if not manifest.exists():
        raise StampError(f"no stamp {name}")
    problems = []
    for hexd, rel in parse_manifest(manifest.read_text())[1]:
        p = root / rel
        if not p.is_file():
            problems.append(f"{rel}: missing")
        elif digest(p) != hexd:
            problems.append(f"{rel}: changed since the stamp")
    return problems


def _ots_file(root: Path, name: str) -> Path:
    ots = _stamp_dir(root, name) / "MANIFEST.txt.ots"
    if not ots.exists():
        raise StampError(f"{ots} does not exist: the stamp was made without OpenTimestamps")
    return ots


def upgrade(root: Path, name: str, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    return runner([*ots_command(), "upgrade", str(_ots_file(root, name))]).returncode


def info(root: Path, name: str, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    r = runner([*ots_command(), "info", str(_ots_file(root, name))], capture_output=True, text=True)
    return r.stdout or r.stderr
```

- [ ] **Step 4: Add the CLI commands**

```python
    st = sub.add_parser("stamp", help="hash files into stamps/<name>/MANIFEST.txt and time-stamp it with "
                                      "OpenTimestamps (sends one SHA-256 to the public calendars)")
    st.add_argument("name")
    st.add_argument("files", nargs="+")
    st.add_argument("--no-ots", action="store_true", help="write the manifest only, without the network")
    sv = sub.add_parser("stamp-verify", help="recompute the hashes of a stamp's files; show its proof")
    sv.add_argument("name")
    su = sub.add_parser("stamp-upgrade", help="fetch the Bitcoin-anchored proof of a stamp (hours after the stamp)")
    su.add_argument("name")
```

```python
    if args.cmd in ("stamp", "stamp-verify", "stamp-upgrade"):
        from . import stamp
        try:
            if args.cmd == "stamp":
                print(f"wrote {stamp.create(paths.root, args.name, args.files, run_ots=not args.no_ots)}")
                return 0
            if args.cmd == "stamp-upgrade":
                return stamp.upgrade(paths.root, args.name)
            problems = stamp.verify(paths.root, args.name)
            print("\n".join(problems) if problems else f"stamp {args.name}: every file matches its hash")
            with contextlib.suppress(stamp.StampError):
                print(stamp.info(paths.root, args.name))
            return 1 if problems else 0
        except stamp.StampError as e:
            print(f"cm {args.cmd}: {e}", file=sys.stderr)
            return 1
```

- [ ] **Step 5: Run the tests and check they pass**

Run: `uv run pytest -q tests/test_stamp.py tests/test_cli.py && uv run ruff check src tests`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/stamp.py src/camelyon_mil/cli.py tests/test_stamp.py pyproject.toml uv.lock
git commit -m "feat(stamp): cm stamp, stamp-verify and stamp-upgrade, OpenTimestamps over a manifest of SHA-256 and the git commit" -m "<trailers>"
```

### Final whole-branch review (controller, SDD)

After Task 9, run the SDD final review over `git merge-base main HEAD..HEAD`. Then:
- a fix wave, then a scoped re-review;
- run the fast suite and ruff;
- regenerate the report: `uv run cm data-report`, then commit `docs/data-validation.md`.

---

### Task 10 (controller and owner): the SAP

This task is not dispatched. The controller drafts and the owner decides: "I draft, you decide", the owner's choice on 2026-12-22. The owner must be able to defend every sentence, so each choice is explained plainly, with its reason.

**Files:**
- Create: `docs/SAP.md`
- Modify: `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md`, for short pointers in §4.5 and §5 to `docs/SAP.md` and `docs/data-validation.md`

- [ ] **Step 1: Verify the facts the SAP cites**

Use a web-fetch agent; record each fact with its source URL in the ledger.
- **CLAM's defaults:** from the CLAM repository's `main.py` and `utils/core_utils.py` (`mahmoodlab/CLAM`): learning rate, weight decay (`--reg`), dropout, optimiser, maximum epochs, the early-stopping patience and `stop_epoch`, and the attention sizes of `size_dict` "small". The spec says 2e-4, patience 20 after epoch 50: if the argparse default and the README's example commands differ, report both.
- **The SAP guideline:** the items of Gamble et al., JAMA 2017;318(23):2337–2343 (its sections and checklist).
- **TRIPOD+AI:** the items of Collins et al., BMJ 2024;385:e078378 that an SAP pre-specifies.
- **Already verified, cite only:**
  - the clinical anchors 0.884 and 0.810 (Ehteshami Bejnordi et al., JAMA 2017);
  - HED-light σ = 0.05 (Tellez et al., MedIA 2019; `docs/notes/hed-augmentation.md`).

- [ ] **Step 2: Draft the skeleton**

Write `docs/SAP.md` in this outline, which follows Gamble et al. Each section is filled from the spec and from the checkpoints' decisions:

1. **Administrative information:**
   - title, version, date;
   - roles: the owner is the author and decides every choice; the drafting was assisted by an AI model, and the SAP says so;
   - revision history;
   - stamps (stamp 1 covers this SAP; stamp 2 will cover the frozen models).
2. **Introduction:** background and rationale; objectives (H1, H2, the descriptive endpoints).
3. **Study methods:**
   - design: a retrospective diagnostic-accuracy study of a frozen model on public data;
   - data and analysis sets: CAMELYON16 train and test, the CAMELYON17 adaptation and held-out sets, and the H2 set from checkpoint C;
   - the CAMELYON17 split and its seed (`docs/data/c17_split.csv`);
   - sample size and precision (§8 of `docs/data-validation.md`);
   - framework: thresholds against clinical anchors;
   - no interim analysis;
   - timing of stamps 1 and 2.
4. **Statistical principles:**
   - confidence level;
   - multiplicity: the fixed sequence H1 → H2, everything else descriptive and labelled exploratory;
   - protocol deviations: the dated deviations table;
   - the analysis sets.
5. **Data and preprocessing:**
   - tiles and encoders;
   - the stain arms;
   - the tissue mask and the tinted-glass decision (checkpoint E);
   - the hospital mapping (checkpoint C);
   - the overlap rule and its result (checkpoint D);
   - technical exclusions only (check 6).
6. **Model development, pre-specified:**
   - the arms;
   - the hyperparameters (Step 1's values);
   - cross-validation and early stopping;
   - the ensemble;
   - the threshold rule;
   - the adaptation recipe;
   - the seeds.
7. **Analysis:**
   - outcome definitions: slide positive = micro or macro; ITC negative; patient positive = pN1mi or worse; patient score = the maximum of its 5 nodes;
   - the primary analysis (H1);
   - the key secondary analysis (H2);
   - the descriptive endpoints;
   - the sensitivity analyses;
   - missing data (technically failed slides; the worst case);
   - the explainability analyses (spec §6);
   - software and versions.
8. **Reporting:** the tables and figures; the TRIPOD+AI items, and where each will be reported.
9. **References.**
10. **Appendix:** the decision log, one row per decision below, with the owner's answer and reason.

- [ ] **Step 3: Ask the owner each open choice, in batches of at most 4**

Use AskUserQuestion. Each question stands alone: it explains the choice in plain words, with the recommended option first and its reason. The choices are:

| # | Choice | Recommended | Why |
|---|---|---|---|
| D1 | CLAM hyperparameters | the values Step 1 verified; if the README and the defaults differ, the README's example (2e-4) as in the spec | the spec's decision 11: no tuning, published defaults |
| D2 | Bootstrap | percentile, 10,000 resamples, fixed seed. CAMELYON16 stratified by class; CAMELYON17 resampling patients within hospital | simple, and defensible; the cluster bootstrap respects the 5 nodes per patient |
| D3 | The H1/H2 decision rule | the lower bound of the two-sided 95 % CI above the anchor (one-sided α = 0.025) | standard and conservative |
| D4 | The triage threshold | the largest threshold whose out-of-fold sensitivity on CAMELYON16 train is ≥ 0.95, applied to the ensemble; the per-fold effect reported | spec decision 5 and §4.4 |
| D5 | Calibration | logistic calibration intercept (slope fixed at 1) and slope, Brier score, a loess-smoothed calibration plot | the usual triplet (Van Calster 2019) |
| D6 | Patient level | the maximum of the 5 node scores; positive = pN1mi or worse | spec §5 |
| D7 | The overlap rule | candidates at Hamming ≤ 10 of 64, confirmed by eye; a held-out patient with a confirmed duplicate is excluded (checkpoint D's result) | spec §4.5(4) |
| D8 | The H2 set and the hospital names | checkpoint C's decision | spec decision 3 |
| D9 | Tinted glass | checkpoint E's decision | review item M3 |
| D10 | Technically failed slides | excluded from the main analysis; counted as misclassified in the worst-case sensitivity analysis | spec §5 |
| D11 | Arm comparisons | paired bootstrap AUC differences: M vs A-raw, A-mac vs A-raw, A-mac vs M, B-mean vs M, B-r50 vs A-raw; on CAMELYON16 test and on the H2 set; exploratory | spec decision 2 and the arms table |
| D12 | Adaptation | paired differences unadapted → recalibrated → fine-tuned on the held-out set (all centres, and the H2 set) | spec decision 6 |
| D13 | Explainability details | as in spec §6: a tile counts as tumour at ≥ 50 % in a polygon; deletion of the top 1, 5 and 20 tiles and the top 1 % and 5 %, against 100 random draws; k = 8 | spec §6 |
| D14 | Error-review categories | germinal centre, sinus histiocytes, capsule or fat, artefact (fold, blur, pen, bubble), very small deposit, other | spec §6.4 |
| D15 | Seeds | one master seed for training and folds, recorded with the software versions; the split seed 2017 as drawn | reproducibility |
| D16 | The AI-assistance statement | stated in the administrative section | honesty |

- [ ] **Step 4: Write each section from the answers**

Write each section in plain, short sentences. Then:
- show the owner the whole document;
- apply their edits;
- repeat until they approve it.

- [ ] **Step 5: Regenerate the report and commit**

Run `uv run cm data-report`, then commit `docs/SAP.md`, `docs/data-validation.md` and the spec pointers:

`docs(SAP): the statistical analysis plan, version 1.0 (owner-approved)`

### Task 11 (controller and owner): stamp 1

- [ ] **Step 1: Ask the owner for the go**

The question names exactly what leaves the machine: one SHA-256, sent to the public OpenTimestamps calendars.

- [ ] **Step 2: Stamp**

```bash
uv run cm stamp stamp1 docs/SAP.md docs/data/c17_split.csv docs/data/c17_duplicates.csv docs/data/hospital-mapping.csv docs/data-validation.md docs/superpowers/specs/2026-12-19-camelyon-mil-design.md uv.lock
```

Expected: `wrote stamps/stamp1/MANIFEST.txt`, with `MANIFEST.txt.ots` next to it.

Commit: `stamp(1): the SAP, the CAMELYON17 split and the design, time-stamped before any training`.

- [ ] **Step 3: Upgrade the proof**

At least 3 hours later, once Bitcoin has confirmed the anchor:
1. Run `uv run cm stamp-upgrade stamp1`, then `uv run cm stamp-verify stamp1`.
2. Commit the upgraded `.ots`: `stamp(1): the Bitcoin-anchored proof`.
3. Ledger the block height `ots info` reports.

- [ ] **Step 4: Finish**

1. Run superpowers:finishing-a-development-branch. The merge into local `main` needs the owner's explicit go.
2. Update the memory file `project-stratifai-showcase.md`:
   - stamp 1 made;
   - the H2 set;
   - the tinted-glass decision;
   - the next plan: Plan 3, `mil` with CV on CAMELYON16, and the CAMELYON17 extraction (smoke run first, plus any guard implementation).
