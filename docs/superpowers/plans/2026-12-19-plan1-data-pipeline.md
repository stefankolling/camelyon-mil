# Plan 1: data pipeline and feature extraction

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a tested pipeline that streams every CAMELYON16 and CAMELYON17 slide from the public bucket and writes one HDF5 feature file per slide. It ends with a 20-slide pilot and the owner's go/no-go for the full run.

**Architecture:** small, single-purpose modules in `src/camelyon_mil/`:
- `manifest` reads the bucket listing and the label files.
- `fetch` downloads in parallel and checks MD5.
- `slide`, `tissue`, `grid` and `tiles` find the tissue and cut 112 µm tiles.
- `stain` provides the Macenko and HED transforms in torch.
- `encoders` holds Phikon-v2 and ResNet-50.
- `store` writes HDF5.
- `extract` runs the per-slide pipeline, and `runner` the batch loop with resume.
- `qc` does tissue Dice, contact sheets and the augmentation gallery.
- `cli` is the `cm` command.

Every module is tested without the network. Real-slide and model tests are behind pytest markers.

**Tech stack:** Python 3.12 (uv), PyTorch with MPS, transformers (Phikon-v2), torchvision (ResNet-50), OpenSlide (openslide-bin), h5py, Pillow, scikit-image, SciPy, tifffile + imagecodecs, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-19-camelyon-mil-design.md`. Read §3, §4.1–4.3 and §4.5.

**Dry run (2026-12-19):** every code block of this plan was extracted into a scratch project and run before hand-over: ruff clean, and 74 of 74 tests pass (offline, `tumor_108`, both models, the bucket). A failure during execution therefore points to a changed environment or a typo in transfer, not to the plan's logic: investigate it, do not loosen the test.

**Smoke dry run on `tumor_108` (2026-12-19, same code, 4 workers, MPS):** 10,557 tiles in 235 s with every variant and the JPEGs. Stage seconds: Phikon-v2 raw 33.2 (318 tiles/s), Macenko 33.8, 4 HED views 138.1, ResNet-50 4.7, JPEG 2.5, waiting for readers 22.0. HDF5 404 MB. Task 14 re-measures these on the pilot; a result far below them means something changed.

**Later plans (not in this one):** 2 analysis plan, split, data checks and stamp 1 · 3 MIL training, adaptation, stamp 2 and evaluation · 4 explainability and report · 5 Hugging Face package and demo.

## Global constraints

- **Environment:** Python 3.12 via `uv`, and every command is `uv run …`. The repository root is `~/Coding/camelyon-mil`.
- **Local only:** never `git push`, never publish anything. Commit after every task. The repo-local identity `Stefan <stefankolling@gmail.com>` is already set. End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Tile geometry:** `TILE_UM = 112.0`, `TARGET_MPP = 0.5`, `TILE_PX = 224`. A tile is kept if ≥ 25% of it is tissue. The tissue mask is computed at ~16 µm/px.
- **Phikon-v2:** repo `owkin/phikon-v2`, revision `2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd`. Use the CLS token, fp16 on MPS.
- **ResNet-50:** torchvision `IMAGENET1K_V1`, cut after `layer3`, average-pooled to 1024 dimensions.
- **Batching:** batches always have 64 tiles (MPS recompiles for every new shape; the last batch is padded). Use 4 DataLoader workers and regions of 8 × 8 tiles.
- **Feature names in HDF5:** `phikon_raw`, `resnet50_raw`, `phikon_macenko`, and `phikon_hed` (shape `(4, N, 1024)`, CAMELYON16 training slides only).
- **Tiles kept:** JPEG tiles (quality 90) only for the CAMELYON16 test slides.
- **Labels:** CAMELYON16 test labels exist only in `data/sealed/c16_test_labels.csv`; no other code reads them. CAMELYON17 labels go to `data/meta/c17_labels.csv`, which only Plan 2's split uses.
- **pytest markers:** `data` (needs `data/slides/tumor_108.tif`, which is already present, MD5 `115fc4481e0519fff513f34d975d4397`), `model` (downloads weights) and `network` (talks to the bucket).
- **Spawn safety:** macOS DataLoader workers spawn, so everything a worker receives must be picklable (module-level functions and `functools.partial`, never lambdas).
- **Names:** test function names are `test_<behaviour>` in snake_case.
- **Shared machine:** this MacBook is also the CI runner for two other repositories. A long run must stay stoppable at any moment (it resumes per slide). Never start, stop or resize Colima, and never stop Gradle daemons.

---

### Task 1: Project scaffold and configuration

**Files:**
- Create: `pyproject.toml`, `src/camelyon_mil/__init__.py`, `src/camelyon_mil/config.py`, `src/camelyon_mil/cli.py`, `tests/conftest.py`, `tests/test_config.py`

**Interfaces:**
- Produces: the constants listed in Global constraints; `Paths(root)` with properties `data, meta, sealed, slides, features, qc, logs, manifest`; `find_root(start=None) -> Path`; `project_paths(root=None) -> Paths`; the `tumor_108` pytest fixture; the `cm` entry point.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "camelyon-mil"
version = "0.1.0"
description = "Slide-level metastasis detection on CAMELYON16, adapted and validated on CAMELYON17"
requires-python = ">=3.12,<3.13"
dependencies = [
  "numpy>=2.1",
  "torch>=2.6",
  "torchvision>=0.21",
  "transformers>=4.48",
  "openslide-python>=1.4",
  "openslide-bin>=4.0",
  "h5py>=3.12",
  "pillow>=11.0",
  "scikit-image>=0.25",
  "scipy>=1.14",
  "tifffile>=2025.1.10",
  "imagecodecs>=2025.3.30",
]

[project.scripts]
cm = "camelyon_mil.cli:main"

[dependency-groups]
dev = ["pytest>=8.3", "ruff>=0.9"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/camelyon_mil"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
markers = [
  "data: needs data/slides/tumor_108.tif",
  "model: downloads model weights",
  "network: talks to the CAMELYON bucket",
]

[tool.ruff]
line-length = 120
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

- [ ] **Step 2: Write the failing test `tests/test_config.py`**

```python
from pathlib import Path

from camelyon_mil import config


def test_tile_geometry_is_consistent():
    assert config.TILE_UM / config.TARGET_MPP == config.TILE_PX


def test_paths_hang_off_root(tmp_path):
    p = config.project_paths(tmp_path)
    assert p.manifest == tmp_path / "data" / "meta" / "manifest.csv"
    assert p.sealed == tmp_path / "data" / "sealed"
    assert p.features.parent == p.data


def test_find_root_walks_up_to_pyproject(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.delenv("CM_ROOT", raising=False)
    assert config.find_root(sub) == tmp_path.resolve()


def test_find_root_prefers_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    assert config.find_root(Path("/")) == tmp_path
```

- [ ] **Step 3: Write `tests/conftest.py`**

```python
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUMOR_108 = ROOT / "data" / "slides" / "tumor_108.tif"


@pytest.fixture
def tumor_108() -> Path:
    if not TUMOR_108.exists():
        pytest.skip("data/slides/tumor_108.tif not present")
    return TUMOR_108
```

- [ ] **Step 4: Install and run the test; it fails because `camelyon_mil` does not exist**

Run: `uv sync && uv run pytest tests/test_config.py -v`
Expected: the collection error `ModuleNotFoundError: No module named 'camelyon_mil'` (or ImportError).

- [ ] **Step 5: Write `src/camelyon_mil/__init__.py`, `config.py` and a minimal `cli.py`**

`src/camelyon_mil/__init__.py`:
```python
__version__ = "0.1.0"
```

`src/camelyon_mil/config.py`:
```python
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
BATCH_SIZE = 64            # fixed: MPS recompiles for every new input shape
REGION_TILES = 8           # region edge in tiles, read in one go
NUM_WORKERS = 4            # benchmark 2026-12-19: more readers were slower
N_AUG_VIEWS = 4
HED_SIGMA = 0.05           # Tellez et al. 2019 "HED-light"; verified in Task 8
JPEG_QUALITY = 90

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
    def manifest(self) -> Path:
        return self.meta / "manifest.csv"


def find_root(start: Path | None = None) -> Path:
    env = os.environ.get("CM_ROOT")
    if env:
        return Path(env)
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("no pyproject.toml above the current directory; set CM_ROOT")


def project_paths(root: Path | None = None) -> Paths:
    return Paths(root or find_root())
```

`src/camelyon_mil/cli.py` (Task 13 extends it):
```python
"""The `cm` command."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cm", description="CAMELYON MIL pipeline")
    ap.add_subparsers(dest="cmd", required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Run the tests and the linter**

Run: `uv run pytest tests/test_config.py -v && uv run ruff check . && uv run cm --help`
Expected: 4 passed, ruff reports no errors, and the help text shows `usage: cm`.

- [ ] **Step 7: Commit (including the generated `uv.lock`)**

```bash
git add pyproject.toml uv.lock src tests
git commit -m "feat: project scaffold, constants and paths" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Bucket listing and metadata download

**Files:**
- Create: `src/camelyon_mil/bucket.py`, `tests/test_bucket.py`

**Interfaces:**
- Consumes: `config.BUCKET_URL`.
- Produces:
  - `METADATA_KEYS: tuple[str, ...]`
  - `object_url(key) -> str`
  - `list_objects(prefix, urlopen=...) -> Iterator[tuple[str, int]]`
  - `write_listing(path, rows) -> int`
  - `local_name(key) -> str` (replaces `/` with `_`)
  - `download_small(key, dest, urlopen=...) -> Path`
  - `fetch_metadata(meta_dir, urlopen=...) -> Path`, which writes `meta_dir/bucket.csv` and `meta_dir/raw/<local_name(key)>` (superseded by the seal: `fetch_metadata(paths)` writes the reference file, the full checksum files and the full listing to `data/sealed/` only; see Task 3)

- [ ] **Step 1: Write the failing tests `tests/test_bucket.py`**

```python
import pytest

from camelyon_mil import bucket

PAGE1 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>true</IsTruncated><NextContinuationToken>tok1</NextContinuationToken>
<Contents><Key>CAMELYON16/images/normal_001.tif</Key><Size>100</Size></Contents>
</ListBucketResult>"""
PAGE2 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>false</IsTruncated>
<Contents><Key>CAMELYON16/images/tumor_001.tif</Key><Size>200</Size></Contents>
</ListBucketResult>"""


class FakeResp:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_list_objects_follows_continuation_token():
    calls = []

    def fake(url, timeout):
        calls.append(url)
        return FakeResp(PAGE2 if "continuation-token=tok1" in url else PAGE1)

    got = list(bucket.list_objects("CAMELYON16/", fake))
    assert got == [("CAMELYON16/images/normal_001.tif", 100), ("CAMELYON16/images/tumor_001.tif", 200)]
    assert len(calls) == 2


def test_object_url_quotes_the_key():
    assert bucket.object_url("CAMELYON16/a b.tif").endswith("/CAMELYON16/a%20b.tif")


def test_local_name_flattens_the_key():
    assert bucket.local_name("CAMELYON16/evaluation/reference.csv") == "CAMELYON16_evaluation_reference.csv"


def test_fetch_metadata_writes_listing_and_raw_files(tmp_path):
    def fake(url, timeout):
        if "list-type=2" in url:
            return FakeResp(PAGE2)
        return FakeResp(b"payload:" + url.encode())

    listing = bucket.fetch_metadata(tmp_path, fake)
    lines = listing.read_text().splitlines()
    assert lines[0] == "key,size"
    assert len(lines) == 3  # one object per prefix
    for key in bucket.METADATA_KEYS:
        assert (tmp_path / "raw" / bucket.local_name(key)).read_bytes().startswith(b"payload:")


@pytest.mark.network
def test_the_real_bucket_lists_the_reference_file():
    keys = dict(bucket.list_objects("CAMELYON16/evaluation/"))
    assert keys["CAMELYON16/evaluation/reference.csv"] == 12182
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_bucket.py -v`
Expected: FAIL with `ImportError: cannot import name 'bucket'`.

- [ ] **Step 3: Write `src/camelyon_mil/bucket.py`**

```python
"""Read the public CAMELYON bucket: the object listing and the small metadata files."""
from __future__ import annotations

import csv
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .config import BUCKET_URL

_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

METADATA_KEYS: tuple[str, ...] = (
    "CAMELYON16/README.md",
    "CAMELYON16/checksums.md5",
    "CAMELYON16/evaluation/reference.csv",
    "CAMELYON17/README.md",
    "CAMELYON17/checksums.md5",
    "CAMELYON17/stages.csv",
)

Opener = Callable[..., object]


def object_url(key: str) -> str:
    return BUCKET_URL + urllib.parse.quote(key)


def list_objects(prefix: str, urlopen: Opener = urllib.request.urlopen) -> Iterator[tuple[str, int]]:
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        with urlopen(BUCKET_URL + "?" + urllib.parse.urlencode(query), timeout=60) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall("s:Contents", _NS):
            yield item.find("s:Key", _NS).text, int(item.find("s:Size", _NS).text)
        if root.find("s:IsTruncated", _NS).text != "true":
            return
        token = root.find("s:NextContinuationToken", _NS).text


def write_listing(path: Path, rows: Iterable[tuple[str, int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "size"])
        for key, size in rows:
            w.writerow([key, size])
            n += 1
    return n


def local_name(key: str) -> str:
    return key.replace("/", "_")


def download_small(key: str, dest: Path, urlopen: Opener = urllib.request.urlopen) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(object_url(key), timeout=120) as resp:
        data = resp.read()
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return dest


def fetch_metadata(meta_dir: Path, urlopen: Opener = urllib.request.urlopen) -> Path:
    listing = meta_dir / "bucket.csv"
    rows = [row for prefix in ("CAMELYON16/", "CAMELYON17/") for row in list_objects(prefix, urlopen)]
    write_listing(listing, rows)
    for key in METADATA_KEYS:
        download_small(key, meta_dir / "raw" / local_name(key), urlopen)
    return listing
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_bucket.py -v -m "not network" && uv run ruff check .`
Expected: 4 passed, 1 deselected, and ruff clean. The network test runs in Task 14.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/bucket.py tests/test_bucket.py
git commit -m "feat(bucket): list the CAMELYON bucket and fetch metadata files" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Manifest with sealed test labels

**Files:**
- Create: `src/camelyon_mil/manifest.py`, `tests/test_manifest.py`

**Interfaces:**
- Consumes: `config.Paths`; the raw files written by `bucket.fetch_metadata`: `meta/raw/CAMELYON17_stages.csv`, `meta/raw/CAMELYON16_checksums.md5` and `meta/raw/CAMELYON17_checksums.md5` (the image lines only), and the CAMELYON16 reference file `sealed/raw/CAMELYON16_evaluation_reference.csv`. Since the seal (final fix wave, 2026-12-19) the reference file, the full checksum files and the full bucket listing (`sealed/bucket_full.csv`) live only in `data/sealed/`; `meta/` keeps the image keys only.
- Produces:
  - `SlideRecord` (frozen dataclass) with the fields `slide_id: str, dataset: str ("c16"|"c17"), subset: str ("train"|"test"|"labelled"), center: int, patient_id: str, key: str, size: int, md5: str, label: str`. `label` is set only for CAMELYON16 training slides (`negative|micro|macro`) and is `""` otherwise.
  - `parse_checksums(text) -> dict[str, str]`
  - `build(listing_csv, reference_csv, stages_csv, c16_md5, c17_md5) -> tuple[list[SlideRecord], list[dict], list[dict]]`
  - `write_records(path, records)`, `read_records(path) -> list[SlideRecord]`, `write_dicts(path, rows)`
  - `check_counts(records, c17_labels) -> list[str]` (an empty list means OK)
  - `build_and_write(paths) -> list[str]`

- [ ] **Step 1: Write the failing tests `tests/test_manifest.py`**

```python
import csv

from camelyon_mil import manifest
from camelyon_mil.config import project_paths


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fixture_files(tmp_path):
    listing = _write(tmp_path / "bucket.csv", "key,size\n"
                     "CAMELYON16/images/normal_001.tif,10\nCAMELYON16/images/tumor_001.tif,20\n"
                     "CAMELYON16/images/test_001.tif,30\n"
                     + "".join(f"CAMELYON17/images/patient_000_node_{i}.tif,{40 + i}\n" for i in range(5)))
    reference = _write(tmp_path / "ref.csv", "image,type,class,center\n"
                       "normal_001.tif,normal,negative,0\ntumor_001.tif,tumor,micro,1\n"
                       "test_001.tif,tumor,macro,1\n")
    stages = _write(tmp_path / "stages.csv", "patient,stage,center\npatient_000.zip,pN1mi,3\n"
                    + "".join(f"patient_000_node_{i}.tif,{'micro' if i == 2 else 'negative'},3\n"
                              for i in range(5)))
    c16 = _write(tmp_path / "c16.md5", "aa *images/normal_001.tif\nbb *images/tumor_001.tif\n"
                 "cc *images/test_001.tif\ndd *README.md\n")
    c17 = _write(tmp_path / "c17.md5", "".join(f"e{i} *images/patient_000_node_{i}.tif\n" for i in range(5)))
    return listing, reference, stages, c16, c17


def test_parse_checksums_strips_binary_marker():
    assert manifest.parse_checksums("aa *images/x.tif\n\nbb  README.md\n") == {
        "images/x.tif": "aa", "README.md": "bb"}


def test_build_seals_test_labels_and_separates_c17_labels(tmp_path):
    records, sealed, c17 = manifest.build(*_fixture_files(tmp_path))
    by_id = {r.slide_id: r for r in records}
    assert by_id["normal_001"].label == "negative" and by_id["normal_001"].subset == "train"
    assert by_id["tumor_001"].md5 == "bb" and by_id["tumor_001"].size == 20 and by_id["tumor_001"].center == 1
    assert by_id["test_001"].subset == "test" and by_id["test_001"].label == ""
    assert sealed == [{"slide_id": "test_001", "class": "macro", "center": "1"}]
    node = by_id["patient_000_node_2"]
    assert (node.dataset, node.subset, node.patient_id, node.label, node.md5) == (
        "c17", "labelled", "patient_000", "", "e2")
    assert {"slide_id": "patient_000", "level": "patient", "stage": "pN1mi", "center": "3"} in c17
    assert {"slide_id": "patient_000_node_2", "level": "slide", "stage": "micro", "center": "3"} in c17


def test_records_round_trip(tmp_path):
    records, _, _ = manifest.build(*_fixture_files(tmp_path))
    manifest.write_records(tmp_path / "m.csv", records)
    assert manifest.read_records(tmp_path / "m.csv") == records


def _complete_records():
    recs, labels = [], []
    def c16(sid, subset, label, center=0):
        recs.append(manifest.SlideRecord(sid, "c16", subset, center, sid, f"k/{sid}", 1, "m", label))
    for i in range(159):
        c16(f"normal_{i:03d}", "train", "negative")
    for i in range(53):
        c16(f"tumor_{i:03d}", "train", "micro")
    for i in range(53, 111):
        c16(f"tumor_{i + 1:03d}", "train", "macro")
    for i in range(1, 130):
        c16(f"test_{i + 1 if i >= 49 else i:03d}", "test", "")
    stages = ["negative"] * 318 + ["itc"] * 36 + ["micro"] * 59 + ["macro"] * 87
    for p in range(100):
        for n in range(5):
            sid = f"patient_{p:03d}_node_{n}"
            recs.append(manifest.SlideRecord(sid, "c17", "labelled", p // 20, f"patient_{p:03d}", "k", 1, "m", ""))
            labels.append({"slide_id": sid, "level": "slide", "stage": stages[p * 5 + n], "center": str(p // 20)})
    return recs, labels


def test_check_counts_accepts_the_documented_numbers():
    recs, labels = _complete_records()
    assert manifest.check_counts(recs, labels) == []


def test_check_counts_reports_a_missing_slide():
    recs, labels = _complete_records()
    problems = manifest.check_counts([r for r in recs if r.slide_id != "normal_000"], labels)
    assert any("negative" in p for p in problems)


def test_build_and_write_creates_the_three_files(tmp_path):
    paths = project_paths(tmp_path)
    listing, reference, stages, c16, c17 = _fixture_files(tmp_path / "src")
    raw = paths.meta / "raw"
    raw.mkdir(parents=True)
    (paths.meta / "bucket.csv").write_text(listing.read_text())
    (raw / "CAMELYON16_evaluation_reference.csv").write_text(reference.read_text())
    (raw / "CAMELYON17_stages.csv").write_text(stages.read_text())
    (raw / "CAMELYON16_checksums.md5").write_text(c16.read_text())
    (raw / "CAMELYON17_checksums.md5").write_text(c17.read_text())
    problems = manifest.build_and_write(paths)
    assert problems  # the tiny fixture is far from the documented counts
    assert paths.manifest.exists()
    with open(paths.sealed / "c16_test_labels.csv") as f:
        assert next(csv.DictReader(f))["slide_id"] == "test_001"
    assert (paths.meta / "c17_labels.csv").exists()
    assert "macro" not in paths.manifest.read_text()  # no test label leaks into the manifest
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_manifest.py -v`
Expected: FAIL with `ImportError: cannot import name 'manifest'`.

- [ ] **Step 3: Write `src/camelyon_mil/manifest.py`**

```python
"""One table of all slides, built from the bucket listing and the official label files.

Test labels never enter the manifest. CAMELYON16 test labels go to data/sealed/ (read only by
the evaluation, plan 3). CAMELYON17 labels go to data/meta/c17_labels.csv (read only by the
patient split, plan 2)."""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .config import Paths


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    dataset: str      # "c16" | "c17"
    subset: str       # c16: "train" | "test"; c17: "labelled"
    center: int
    patient_id: str   # c16: no patient IDs are published, so = slide_id; c17: "patient_004"
    key: str
    size: int
    md5: str
    label: str        # c16 train only: negative | micro | macro; otherwise ""


def parse_checksums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        md5, name = line.split(maxsplit=1)
        out[name.strip().lstrip("*")] = md5
    return out


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build(listing_csv: Path, reference_csv: Path, stages_csv: Path, c16_md5: Path, c17_md5: Path):
    sizes = {r["key"]: int(r["size"]) for r in _read_csv(listing_csv)}
    md5_16 = parse_checksums(Path(c16_md5).read_text())
    md5_17 = parse_checksums(Path(c17_md5).read_text())
    records: list[SlideRecord] = []
    sealed: list[dict[str, str]] = []
    c17_labels: list[dict[str, str]] = []
    for r in _read_csv(reference_csv):
        sid = r["image"].removesuffix(".tif")
        key = f"CAMELYON16/images/{sid}.tif"
        subset = "test" if sid.startswith("test_") else "train"
        if subset == "test":
            sealed.append({"slide_id": sid, "class": r["class"], "center": r["center"]})
        records.append(SlideRecord(sid, "c16", subset, int(r["center"]), sid, key, sizes[key],
                                   md5_16[f"images/{sid}.tif"], r["class"] if subset == "train" else ""))
    for r in _read_csv(stages_csv):
        name = r["patient"]
        if not name.endswith(".tif"):
            c17_labels.append({"slide_id": name.removesuffix(".zip"), "level": "patient",
                               "stage": r["stage"], "center": r["center"]})
            continue
        sid = name.removesuffix(".tif")
        m = re.fullmatch(r"(patient_\d{3})_node_\d", sid)
        if m is None:
            raise ValueError(f"unexpected CAMELYON17 slide name: {name}")
        key = f"CAMELYON17/images/{name}"
        records.append(SlideRecord(sid, "c17", "labelled", int(r["center"]), m.group(1), key, sizes[key],
                                   md5_17[f"images/{name}"], ""))
        c17_labels.append({"slide_id": sid, "level": "slide", "stage": r["stage"], "center": r["center"]})
    return records, sealed, c17_labels


def write_records(path: Path, records: list[SlideRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(SlideRecord)])
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def read_records(path: Path) -> list[SlideRecord]:
    out = []
    for r in _read_csv(path):
        r["center"] = int(r["center"])
        r["size"] = int(r["size"])
        out.append(SlideRecord(**r))
    return out


def write_dicts(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["slide_id"])
        w.writeheader()
        w.writerows(rows)


def check_counts(records: list[SlideRecord], c17_labels: list[dict[str, str]]) -> list[str]:
    """Compare with the counts documented in the READMEs and in Ehteshami Bejnordi et al. 2017."""
    problems: list[str] = []
    c16 = [r for r in records if r.dataset == "c16"]
    train = Counter(r.label for r in c16 if r.subset == "train")
    for label, want in {"negative": 159, "micro": 53, "macro": 58}.items():
        if train[label] != want:
            problems.append(f"c16 train {label}: {train[label]} != {want}")
    n_test = sum(r.subset == "test" for r in c16)
    if n_test != 129:
        problems.append(f"c16 test: {n_test} != 129")
    ids = {r.slide_id for r in c16}
    if "test_049" in ids:
        problems.append("test_049 (removed duplicate) is present")
    if "tumor_111" not in ids:
        problems.append("tumor_111 (renamed normal_86) is missing")
    c17 = [r for r in records if r.dataset == "c17"]
    if len(c17) != 500:
        problems.append(f"c17 slides: {len(c17)} != 500")
    stages = Counter(d["stage"] for d in c17_labels if d["level"] == "slide")
    for label, want in {"negative": 318, "itc": 36, "micro": 59, "macro": 87}.items():
        if stages[label] != want:
            problems.append(f"c17 {label}: {stages[label]} != {want}")
    if sorted(Counter(r.center for r in c17).values()) != [100] * 5:
        problems.append("c17: not 100 slides in each of 5 centres")
    per_patient = Counter(r.patient_id for r in c17)
    if len(per_patient) != 100 or set(per_patient.values()) != {5}:
        problems.append("c17: not 100 patients with 5 nodes each")
    return problems


def build_and_write(paths: Paths) -> list[str]:
    raw = paths.meta / "raw"
    records, sealed, c17 = build(paths.meta / "bucket.csv", raw / "CAMELYON16_evaluation_reference.csv",
                                 raw / "CAMELYON17_stages.csv", raw / "CAMELYON16_checksums.md5",
                                 raw / "CAMELYON17_checksums.md5")
    write_records(paths.manifest, records)
    write_dicts(paths.sealed / "c16_test_labels.csv", sealed)
    write_dicts(paths.meta / "c17_labels.csv", c17)
    return check_counts(records, c17)
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_manifest.py -v && uv run ruff check .`
Expected: 6 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/manifest.py tests/test_manifest.py
git commit -m "feat(manifest): slide table with sealed test labels and count checks" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Parallel download with MD5 check, and the prefetcher

**Files:**
- Create: `src/camelyon_mil/fetch.py`, `tests/test_fetch.py`

**Interfaces:**
- Produces:
  - `ChecksumError(RuntimeError)`
  - `md5_file(path) -> str`
  - `download(url, dest, *, expected_md5=None, n_streams=8, timeout=300, retries=3, chunk=1<<20) -> Path`. It returns immediately if `dest` already exists with the right MD5, and never leaves `dest.part` or a bad `dest` behind.
  - `FetchItem(url: str, dest: Path, md5: str | None)`
  - `Prefetcher(items, n_ahead=2, download_fn=download)`, which iterates as `(FetchItem, Path | BaseException)` in input order.

- [ ] **Step 1: Write the failing tests `tests/test_fetch.py`**

```python
import hashlib
import http.server
import os
import threading
import time

import pytest

from camelyon_mil import fetch


class RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        data = self.payload
        rng = self.headers.get("Range")
        if rng:
            a, b = (int(v) for v in rng.removeprefix("bytes=").split("-"))
            data = self.payload[a:b + 1]
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    payload = os.urandom(3_000_017)
    handler = type("H", (RangeHandler,), {"payload": payload})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/slide.tif", payload
    srv.shutdown()


def test_download_reassembles_parallel_ranges(server, tmp_path):
    url, payload = server
    out = fetch.download(url, tmp_path / "s.tif", expected_md5=hashlib.md5(payload).hexdigest(), n_streams=7)
    assert out.read_bytes() == payload
    assert not (tmp_path / "s.tif.part").exists()


def test_download_rejects_a_bad_checksum_and_leaves_nothing(server, tmp_path):
    url, _ = server
    with pytest.raises(fetch.ChecksumError):
        fetch.download(url, tmp_path / "s.tif", expected_md5="0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_download_skips_an_existing_good_file(tmp_path):
    f = tmp_path / "s.tif"
    f.write_bytes(b"abc")
    assert fetch.download("http://invalid.invalid/s.tif", f, expected_md5=hashlib.md5(b"abc").hexdigest()) == f


def test_prefetcher_keeps_order_reports_errors_and_limits_concurrency(tmp_path):
    lock, active, peak = threading.Lock(), [0], [0]

    def fake(url, dest, expected_md5=None):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        if url == "u3":
            raise OSError("boom")
        return dest

    items = [fetch.FetchItem(f"u{i}", tmp_path / f"{i}.tif", None) for i in range(6)]
    out = list(fetch.Prefetcher(items, n_ahead=2, download_fn=fake))
    assert [item.url for item, _ in out] == [f"u{i}" for i in range(6)]
    assert isinstance(out[3][1], OSError)
    assert out[0][1] == tmp_path / "0.tif"
    assert peak[0] <= 2
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_fetch.py -v`
Expected: FAIL with `ImportError: cannot import name 'fetch'`.

- [ ] **Step 3: Write `src/camelyon_mil/fetch.py`**

```python
"""Parallel ranged downloads with MD5 verification, and a prefetching iterator."""
from __future__ import annotations

import hashlib
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


class ChecksumError(RuntimeError):
    pass


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _content_length(url: str, timeout: float) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def _fetch_range(url: str, part: Path, start: int, end: int, timeout: float, retries: int, chunk: int) -> None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "r+b") as f:
                f.seek(start)
                got = 0
                while block := r.read(chunk):
                    f.write(block)
                    got += len(block)
            if got != end - start + 1:
                raise OSError(f"short read: {got} of {end - start + 1} bytes")
            return
        except OSError:
            if attempt == retries - 1:
                raise


def download(url: str, dest: Path, *, expected_md5: str | None = None, n_streams: int = 8,
             timeout: float = 300, retries: int = 3, chunk: int = 1 << 20) -> Path:
    if dest.exists() and (expected_md5 is None or md5_file(dest) == expected_md5):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _content_length(url, timeout)
    part = dest.with_name(dest.name + ".part")
    with open(part, "wb") as f:
        f.truncate(size)
    step = max(1, -(-size // n_streams))
    ranges = [(a, min(size, a + step) - 1) for a in range(0, size, step)]
    try:
        with ThreadPoolExecutor(max_workers=n_streams) as ex:
            futures = [ex.submit(_fetch_range, url, part, a, b, timeout, retries, chunk) for a, b in ranges]
            for fut in futures:
                fut.result()
        if expected_md5 is not None and (got := md5_file(part)) != expected_md5:
            raise ChecksumError(f"{dest.name}: md5 {got} != {expected_md5}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


@dataclass(frozen=True)
class FetchItem:
    url: str
    dest: Path
    md5: str | None


class Prefetcher:
    """Yields (item, path or exception) in input order, with up to n_ahead downloads running."""

    def __init__(self, items: Iterable[FetchItem], n_ahead: int = 2,
                 download_fn: Callable[..., Path] = download):
        self.items = list(items)
        self.n_ahead = n_ahead
        self.download_fn = download_fn

    def __iter__(self) -> Iterator[tuple[FetchItem, Path | BaseException]]:
        it = iter(self.items)
        window: deque[tuple[FetchItem, Future]] = deque()
        with ThreadPoolExecutor(max_workers=self.n_ahead) as ex:
            def submit_next() -> None:
                item = next(it, None)
                if item is not None:
                    window.append((item, ex.submit(self.download_fn, item.url, item.dest,
                                                   expected_md5=item.md5)))
            try:
                for _ in range(self.n_ahead):
                    submit_next()
                while window:
                    item, fut = window.popleft()
                    try:
                        result: Path | BaseException = fut.result()
                    except Exception as e:  # reported to the caller, which records the failure
                        result = e
                    submit_next()
                    yield item, result
            finally:
                for _, fut in window:
                    fut.cancel()
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_fetch.py -v && uv run ruff check .`
Expected: 4 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/fetch.py tests/test_fetch.py
git commit -m "feat(fetch): parallel ranged download with MD5 check and prefetcher" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Slide readers and level choice

**Files:**
- Create: `src/camelyon_mil/slide.py`, `tests/test_slide.py`

**Interfaces:**
- Produces:
  - `SlideReader` (Protocol) with the attributes `mpp0: float`, `level_downsamples: Sequence[float]` and `level_dimensions: Sequence[tuple[int,int]]` (width, height), and the methods `read_region(x0, y0, level, w, h) -> np.ndarray` (RGB uint8, shape (h, w, 3); origin in level-0 px, size in level px; outside the slide is white) and `metadata() -> dict[str, str]`.
  - `level_mpp(reader, level) -> float`
  - `pick_level(reader, target_mpp, tolerance=1.05) -> int`: the coarsest level with mpp ≤ target × tolerance, else 0.
  - `OpenSlideReader(path)`, and `open_slide(path) -> OpenSlideReader`, which is module-level and therefore picklable inside `functools.partial`.
  - `ArrayReader(image, mpp0, n_levels=4, meta=None)`: an in-memory pyramid with 2× steps, for tests.

- [ ] **Step 1: Write the failing tests `tests/test_slide.py`**

```python
import numpy as np
import pytest

from camelyon_mil import slide


class FakeLevels:
    def __init__(self, mpp0, n=9):
        self.mpp0 = mpp0
        self.level_downsamples = [2.0 ** i for i in range(n)]
        self.level_dimensions = [(100_000 // 2 ** i, 80_000 // 2 ** i) for i in range(n)]


@pytest.mark.parametrize("mpp0, target, want", [
    (0.226, 0.5, 1),    # Utrecht-like: level 1 = 0.452 µm/px
    (0.243, 0.5, 1),    # Radboud-like: level 1 = 0.486 µm/px
    (0.26, 0.5, 1),     # level 1 = 0.52, within the 5% slack
    (0.30, 0.5, 0),     # level 1 = 0.60 would upsample, so read level 0
    (0.226, 16.0, 6),   # level 6 = 14.5 µm/px; level 7 = 28.9 is too coarse
])
def test_pick_level(mpp0, target, want):
    assert slide.pick_level(FakeLevels(mpp0), target) == want


def test_array_reader_builds_a_two_times_pyramid():
    img = np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    r = slide.ArrayReader(img, mpp0=0.25, n_levels=3)
    assert r.level_dimensions == ((96, 64), (48, 32), (24, 16))
    assert r.level_downsamples == (1.0, 2.0, 4.0)
    assert np.array_equal(r.read_region(0, 0, 0, 96, 64), img)


def test_array_reader_pads_outside_with_white():
    img = np.zeros((32, 32, 3), np.uint8)
    out = slide.ArrayReader(img, mpp0=1.0, n_levels=2).read_region(16, 16, 1, 16, 16)  # level-1 origin (8, 8)
    assert out.shape == (16, 16, 3)
    assert (out[:8, :8] == 0).all() and (out[8:, :] == 255).all() and (out[:, 8:] == 255).all()


@pytest.mark.data
def test_openslide_reader_on_tumor_108(tumor_108):
    r = slide.open_slide(tumor_108)
    assert abs(r.mpp0 - 0.2263) < 1e-3
    assert slide.pick_level(r, 0.5) == 1
    assert r.metadata()["manufacturer"] == "Hamamatsu"
    region = r.read_region(60_000, 50_000, 1, 300, 200)
    assert region.shape == (200, 300, 3) and region.dtype == np.uint8
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_slide.py -v`
Expected: FAIL with `ImportError: cannot import name 'slide'`.

- [ ] **Step 3: Write `src/camelyon_mil/slide.py`**

```python
"""Uniform access to a whole-slide image: real files through OpenSlide, arrays in tests."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


class SlideReader(Protocol):
    mpp0: float
    level_downsamples: Sequence[float]
    level_dimensions: Sequence[tuple[int, int]]

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray: ...

    def metadata(self) -> dict[str, str]: ...


def level_mpp(reader: SlideReader, level: int) -> float:
    return reader.mpp0 * reader.level_downsamples[level]


def pick_level(reader: SlideReader, target_mpp: float, tolerance: float = 1.05) -> int:
    """The coarsest level that is at least as fine as target_mpp (with 5% slack), so we only downsample."""
    ok = [i for i in range(len(reader.level_downsamples)) if level_mpp(reader, i) <= target_mpp * tolerance]
    return max(ok) if ok else 0


class OpenSlideReader:
    _META_KEYS = {"vendor": "openslide.vendor", "manufacturer": "philips.DICOM_MANUFACTURER",
                  "mpp_x": "openslide.mpp-x", "mpp_y": "openslide.mpp-y"}
    _META_PREFIXES = ("philips.DICOM_", "tiff.")   # scanner details for the hospital mapping (plan 2)

    def __init__(self, path: Path):
        import openslide

        self._s = openslide.OpenSlide(str(path))
        mpp = self._s.properties.get(openslide.PROPERTY_NAME_MPP_X)
        if mpp is None:
            raise ValueError(f"{Path(path).name}: no µm/px in the slide metadata")
        self.mpp0 = float(mpp)
        self.level_downsamples = tuple(float(d) for d in self._s.level_downsamples)
        self.level_dimensions = tuple(tuple(d) for d in self._s.level_dimensions)

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray:
        rgba = self._s.read_region((int(x0), int(y0)), level, (int(w), int(h)))
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.split()[3])
        return np.asarray(white)

    def metadata(self) -> dict[str, str]:
        props = self._s.properties
        out = {k: props.get(v, "") for k, v in self._META_KEYS.items()}
        out.update({k: str(v)[:200] for k, v in props.items() if k.startswith(self._META_PREFIXES)})
        return out

    def close(self) -> None:
        self._s.close()


def open_slide(path: Path | str) -> OpenSlideReader:
    return OpenSlideReader(Path(path))


class ArrayReader:
    """An in-memory pyramid with 2× steps, for tests."""

    def __init__(self, image: np.ndarray, mpp0: float, n_levels: int = 4, meta: dict[str, str] | None = None):
        self.mpp0 = mpp0
        self._levels = [np.ascontiguousarray(image)]
        for _ in range(1, n_levels):
            prev = self._levels[-1]
            h, w = prev.shape[:2]
            self._levels.append(np.asarray(Image.fromarray(prev).resize((max(1, w // 2), max(1, h // 2)),
                                                                       Image.BOX)))
        self.level_dimensions = tuple((a.shape[1], a.shape[0]) for a in self._levels)
        self.level_downsamples = tuple(self.level_dimensions[0][0] / d[0] for d in self.level_dimensions)
        self._meta = meta or {"vendor": "array", "manufacturer": "test", "mpp_x": str(mpp0), "mpp_y": str(mpp0)}

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray:
        ds = self.level_downsamples[level]
        arr = self._levels[level]
        out = np.full((h, w, 3), 255, np.uint8)
        x, y = int(np.floor(x0 / ds)), int(np.floor(y0 / ds))
        xs, ys = max(x, 0), max(y, 0)
        xe, ye = min(x + w, arr.shape[1]), min(y + h, arr.shape[0])
        if xe > xs and ye > ys:
            out[ys - y:ye - y, xs - x:xe - x] = arr[ys:ye, xs:xe]
        return out

    def metadata(self) -> dict[str, str]:
        return dict(self._meta)
```

- [ ] **Step 4: Run the tests; they pass (including the `data` test on `tumor_108`)**

Run: `uv run pytest tests/test_slide.py -v && uv run ruff check .`
Expected: 8 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/slide.py tests/test_slide.py
git commit -m "feat(slide): OpenSlide and array readers, level choice by µm/px" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Tissue mask and the micrometre tile grid

**Files:**
- Create: `src/camelyon_mil/tissue.py`, `src/camelyon_mil/grid.py`, `tests/helpers.py`, `tests/test_tissue_grid.py`

**Interfaces:**
- Consumes: `slide.pick_level`, `slide.level_mpp`, `config.MASK_UM_PER_PX`, `config.TILE_UM`, `config.MIN_TISSUE_FRACTION`.
- Produces:
  - `tissue_mask(rgb, sat_floor=0.05, min_object_px=64) -> np.ndarray[bool]`
  - `mask_level_image(reader, um_per_px=MASK_UM_PER_PX) -> tuple[np.ndarray, float]`, returning the RGB image of the whole level and that level's mpp
  - `TileGrid(coords0: np.ndarray (N,2) int64 top-left (x, y) in level-0 px, tile_size0: float)` with `__len__`
  - `make_grid(level0_dims, mpp0, mask, mask_mpp, tile_um=TILE_UM, min_fraction=MIN_TISSUE_FRACTION) -> TileGrid`, with tiles in raster order (rows, then columns)
  - `tests/helpers.py: synthetic_he(h, w, seed=0, he=None, max_c=(1.9705, 1.0308)) -> np.ndarray (h, w, 3) uint8`, an H&E-like ellipse on white: nuclei of pure haematoxylin, stroma of pure eosin, mixtures at the edges, so that Macenko can recover the stain vectors

- [ ] **Step 1: Write `tests/helpers.py`** (used here and in Tasks 8 and 11)

```python
"""Synthetic slides for tests."""
import numpy as np
from scipy.ndimage import gaussian_filter

HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])


def synthetic_he(h: int, w: int, seed: int = 0, he: np.ndarray | None = None,
                 max_c: tuple[float, float] = (1.9705, 1.0308)) -> np.ndarray:
    """An H&E-like ellipse on white. Nuclei are pure haematoxylin, stroma is pure eosin, the edges mix.
    Optical density = he @ concentrations (Beer–Lambert, Io = 240), so Macenko can recover `he`."""
    he = HE_REF if he is None else np.asarray(he, float)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2) / (w * 0.35)) ** 2 + ((yy - h / 2) / (h * 0.35)) ** 2 <= 1
    nuclei = np.clip(gaussian_filter((rng.random((h, w)) < 0.01).astype(float), 1.5) / 0.035, 0, 1)
    texture = gaussian_filter(rng.random((h, w)), 3)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    conc = np.stack([nuclei * max_c[0], (1 - nuclei) * (0.75 + 0.25 * texture) * max_c[1]]) * inside
    rgb = 240.0 * np.exp(-np.einsum("ck,khw->chw", he, conc)) - 1
    rgb[:, ~inside] = 255
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).transpose(1, 2, 0)
```

- [ ] **Step 2: Write the failing tests `tests/test_tissue_grid.py`**

```python
import numpy as np
import pytest
from helpers import synthetic_he

from camelyon_mil import grid, slide, tissue


def test_tissue_mask_finds_the_stained_ellipse_and_drops_specks():
    img = synthetic_he(200, 300)
    img[5:8, 5:8] = (150, 60, 140)          # 9-pixel speck far from the tissue
    yy, xx = np.mgrid[0:200, 0:300]
    truth = ((xx - 150) / 105) ** 2 + ((yy - 100) / 70) ** 2 <= 1
    mask = tissue.tissue_mask(img)
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.95
    assert not mask[5:8, 5:8].any()


def test_tissue_mask_fills_holes():
    img = synthetic_he(200, 300)
    img[95:105, 145:155] = 255              # white hole inside the tissue
    assert tissue.tissue_mask(img)[100, 150]


def test_tissue_mask_ignores_blank_and_black():
    assert not tissue.tissue_mask(np.full((50, 50, 3), 255, np.uint8)).any()
    assert not tissue.tissue_mask(np.zeros((50, 50, 3), np.uint8)).any()


def test_grid_tile_size_follows_micrometres():
    mask = np.ones((10, 10), bool)
    g = grid.make_grid((4480, 4480), mpp0=0.25, mask=mask, mask_mpp=112.0)
    assert g.tile_size0 == pytest.approx(448.0)
    assert len(g) == 100


def test_grid_counts_the_same_tiles_on_two_scanners():
    """The same 10 mm × 6 mm of tissue, imaged at 0.25 and at 0.226 µm/px."""
    counts = []
    for mpp0 in (0.25, 0.226):
        dims = (int(10_000 / mpp0), int(6_000 / mpp0))
        mask = np.ones((6_000 // 16, 10_000 // 16), bool)
        counts.append(len(grid.make_grid(dims, mpp0, mask, mask_mpp=16.0)))
    assert counts[0] == counts[1] == (10_000 // 112) * (6_000 // 112)


def test_grid_respects_the_tissue_fraction():
    mask = np.zeros((4, 8), bool)            # 28 µm per mask px: each 112 µm tile covers 4 × 4 mask px
    mask[0:2, 0:2] = True                    # tile 0: 4 of 16 px = 25% tissue; tile 1: none
    g = grid.make_grid((224 * 2, 224), mpp0=0.5, mask=mask, mask_mpp=28.0)
    assert [tuple(c) for c in g.coords0] == [(0, 0)]
    g_strict = grid.make_grid((224 * 2, 224), mpp0=0.5, mask=mask, mask_mpp=28.0, min_fraction=0.3)
    assert len(g_strict) == 0


def test_grid_tiles_stay_inside_the_slide_and_come_in_raster_order():
    img = synthetic_he(256, 384)
    r = slide.ArrayReader(img, mpp0=4.0, n_levels=4)
    thumb, mask_mpp = tissue.mask_level_image(r)
    assert mask_mpp == 16.0
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    assert len(g) > 0
    assert (g.coords0 + g.tile_size0 <= np.array(r.level_dimensions[0]) + 1).all()
    keys = [(y, x) for x, y in g.coords0]
    assert keys == sorted(keys)


@pytest.mark.data
def test_grid_on_tumor_108_is_plausible(tumor_108):
    r = slide.open_slide(tumor_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    # benchmark: 12,961 tiles of 101 µm, so about 10,600 tiles of 112 µm
    assert 8_000 < len(g) < 14_000
```

- [ ] **Step 3: Run them; they fail**

Run: `uv run pytest tests/test_tissue_grid.py -v`
Expected: FAIL with `ImportError: cannot import name 'grid'`.

- [ ] **Step 4: Write `src/camelyon_mil/tissue.py`**

```python
"""Tissue mask from a low-resolution level: stained tissue is saturated, glass is not."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.color import rgb2hsv
from skimage.filters import threshold_otsu

from .config import MASK_UM_PER_PX
from .slide import SlideReader, level_mpp, pick_level


def tissue_mask(rgb: np.ndarray, sat_floor: float = 0.05, min_object_px: int = 64) -> np.ndarray:
    sat = rgb2hsv(rgb)[..., 1]
    thr = sat_floor
    if sat.max() > sat.min():
        thr = max(float(threshold_otsu(sat)), sat_floor)
    mask = ndimage.binary_fill_holes(sat > thr)
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_object_px
        keep[0] = False
        mask = keep[labels]
    return mask


def mask_level_image(reader: SlideReader, um_per_px: float = MASK_UM_PER_PX) -> tuple[np.ndarray, float]:
    level = pick_level(reader, um_per_px)
    w, h = reader.level_dimensions[level]
    return reader.read_region(0, 0, level, w, h), level_mpp(reader, level)
```

- [ ] **Step 5: Write `src/camelyon_mil/grid.py`**

```python
"""Tile grid in micrometres, so every tile covers the same tissue area on every scanner."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MIN_TISSUE_FRACTION, TILE_UM


@dataclass(frozen=True)
class TileGrid:
    coords0: np.ndarray   # (N, 2) int64: top-left (x, y) in level-0 pixels
    tile_size0: float     # tile edge in level-0 pixels (= TILE_UM / mpp0)

    def __len__(self) -> int:
        return int(self.coords0.shape[0])


_EPS = 1e-6  # keeps exact boundaries (e.g. 4.0 mask px) from rounding to the next pixel


def make_grid(level0_dims: tuple[int, int], mpp0: float, mask: np.ndarray, mask_mpp: float,
              tile_um: float = TILE_UM, min_fraction: float = MIN_TISSUE_FRACTION) -> TileGrid:
    """Tiles of tile_um × tile_um, laid out in micrometres from the slide's top-left corner."""
    w0, h0 = level0_dims
    tile0 = tile_um / mpp0
    nx, ny = int(w0 * mpp0 / tile_um + _EPS), int(h0 * mpp0 / tile_um + _EPS)
    sat = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def bounds(n: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
        edges = np.arange(n + 1) * (tile_um / mask_mpp)       # tile edges in mask pixels
        lo = np.clip(np.floor(edges[:-1] + _EPS).astype(np.int64), 0, limit)
        hi = np.clip(np.ceil(edges[1:] - _EPS).astype(np.int64), 0, limit)
        return lo, hi

    x_lo, x_hi = bounds(nx, mask.shape[1])
    y_lo, y_hi = bounds(ny, mask.shape[0])
    inside = (sat[np.ix_(y_hi, x_hi)] - sat[np.ix_(y_lo, x_hi)]
              - sat[np.ix_(y_hi, x_lo)] + sat[np.ix_(y_lo, x_lo)])
    area = (y_hi - y_lo)[:, None] * (x_hi - x_lo)[None, :]
    frac = np.where(area > 0, inside / np.maximum(area, 1), 0.0)
    iy, ix = np.nonzero(frac >= min_fraction)
    coords = np.stack([np.round(ix * tile0), np.round(iy * tile0)], axis=1).astype(np.int64)
    return TileGrid(coords.reshape(-1, 2), tile0)
```

- [ ] **Step 6: Run the tests; they pass**

Run: `uv run pytest tests/test_tissue_grid.py -v && uv run ruff check .`
Expected: 8 passed, and ruff clean. If `test_grid_on_tumor_108_is_plausible` falls outside the range, print `len(g)` and stop to investigate: do not widen the range.

- [ ] **Step 7: Commit**

```bash
git add src/camelyon_mil/tissue.py src/camelyon_mil/grid.py tests/helpers.py tests/test_tissue_grid.py
git commit -m "feat(tissue,grid): saturation tissue mask and 112 µm tile grid" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Region-based tile reading and fixed-size batches

**Files:**
- Create: `src/camelyon_mil/tiles.py`, `tests/test_tiles.py`

**Interfaces:**
- Consumes: `grid.TileGrid`, `slide.SlideReader`, `config.TILE_PX`, `config.REGION_TILES`.
- Produces:
  - `read_tile_direct(reader, x0, y0, tile0, level, tile_px=TILE_PX) -> np.ndarray (tile_px, tile_px, 3) uint8`, the slow reference path
  - `RegionTiles(reader_factory, grid, level, ds, region_tiles=REGION_TILES, tile_px=TILE_PX)`, a `torch.utils.data.Dataset` whose items are `(tiles uint8 (n,3,224,224), idx int64 (n,))`
  - `collate_regions(batch) -> (tiles, idx)`
  - `fixed_batches(chunks, batch_size) -> Iterator[(tiles (B,3,224,224), idx (B,), n_valid)]`; the last batch is padded by repeating its first element

- [ ] **Step 1: Write the failing tests `tests/test_tiles.py`**

```python
import functools

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from camelyon_mil import grid, slide, tiles, tissue


def _smooth_image(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = np.stack([gaussian_filter(rng.random((h, w)), 3) for _ in range(3)], -1)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return img.astype(np.uint8)


def _array_factory(img, mpp0):
    return slide.ArrayReader(img, mpp0=mpp0, n_levels=4)


@pytest.fixture
def setup():
    img = _smooth_image(3000, 4000)
    mpp0 = 0.226                                   # level 1 = 0.452 µm/px: a real resampling factor
    reader = _array_factory(img, mpp0)
    mask = np.ones((10, 10), bool)
    g = grid.make_grid(reader.level_dimensions[0], mpp0, mask, mask_mpp=mpp0 * 400)
    level = slide.pick_level(reader, 0.5)
    factory = functools.partial(_array_factory, img, mpp0)
    return reader, g, level, factory


def test_region_tiles_cover_every_tile_exactly_once(setup):
    reader, g, level, factory = setup
    ds = tiles.RegionTiles(factory, g, level, reader.level_downsamples[level], region_tiles=3)
    seen = np.concatenate([ds[i][1].numpy() for i in range(len(ds))])
    assert sorted(seen.tolist()) == list(range(len(g)))


def _assert_same_tile(got_chw: torch.Tensor, ref_hwc: np.ndarray, label: str) -> None:
    """Pillow's resampler is not exactly shift-invariant: the same pixels at another offset in a larger
    image can round 1–2 grey levels differently, with no bias. A wrong tile or a misplaced box differs
    by tens of grey levels."""
    diff = np.abs(got_chw.numpy().transpose(1, 2, 0).astype(int) - ref_hwc.astype(int))
    assert diff.max() <= 2 and diff.mean() < 0.25, f"{label}: max {diff.max()}, mean {diff.mean():.3f}"


def test_region_tiles_match_the_direct_reader(setup):
    reader, g, level, factory = setup
    ds = tiles.RegionTiles(factory, g, level, reader.level_downsamples[level], region_tiles=3)
    for i in range(len(ds)):
        batch, idx = ds[i]
        for k, j in enumerate(idx.tolist()):
            _assert_same_tile(batch[k], tiles.read_tile_direct(reader, *g.coords0[j], g.tile_size0, level),
                              f"tile {j}")
    assert batch.shape[1:] == (3, 224, 224) and batch.dtype == torch.uint8


def test_fixed_batches_pads_only_the_last_batch():
    chunks = [(torch.full((n, 3, 2, 2), v, dtype=torch.uint8), torch.arange(s, s + n))
              for v, s, n in [(1, 0, 5), (2, 5, 70), (3, 75, 3)]]
    out = list(tiles.fixed_batches(chunks, 64))
    assert [b[0].shape[0] for b in out] == [64, 64]
    assert [b[2] for b in out] == [64, 14]
    assert torch.equal(out[1][1][:14], torch.arange(64, 78))
    assert (out[1][1][14:] == 64).all()          # padding repeats the first element


def test_fixed_batches_handles_an_exact_multiple():
    chunks = [(torch.zeros((64, 3, 2, 2), dtype=torch.uint8), torch.arange(64))]
    out = list(tiles.fixed_batches(chunks, 64))
    assert len(out) == 1 and out[0][2] == 64


@pytest.mark.data
def test_region_tiles_match_direct_reads_on_tumor_108(tumor_108):
    r = slide.open_slide(tumor_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    level = slide.pick_level(r, 0.5)
    ds = tiles.RegionTiles(functools.partial(slide.open_slide, tumor_108), g, level, r.level_downsamples[level])
    batch, idx = ds[len(ds) // 2]
    for k in range(min(5, len(idx))):
        _assert_same_tile(batch[k], tiles.read_tile_direct(r, *g.coords0[idx[k]], g.tile_size0, level), f"tile {k}")
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_tiles.py -v`
Expected: FAIL with `ImportError: cannot import name 'tiles'`.

- [ ] **Step 3: Write `src/camelyon_mil/tiles.py`**

```python
"""Read tiles efficiently: one large region per read, cut into 112 µm tiles and resized to 224 px.

Benchmark 2026-12-19: reading 8 × 8-tile regions was 2.5× faster than reading single tiles,
because each 512 px JPEG block of the file is decoded once instead of up to four times."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import REGION_TILES, TILE_PX
from .grid import TileGrid
from .slide import SlideReader

_MARGIN = 2  # level px of context on each side, so the resampling filter never runs off the image


def _read_box(reader: SlideReader, level: int, x0f: float, y0f: float, w_l: float, h_l: float):
    """Read level-L pixels covering a box given in level-L float coordinates.
    Returns the image and the box origin's offset inside it."""
    ds = reader.level_downsamples[level]
    lx = max(math.floor(x0f) - _MARGIN, 0)
    ly = max(math.floor(y0f) - _MARGIN, 0)
    w = math.ceil(x0f + w_l) + _MARGIN - lx
    h = math.ceil(y0f + h_l) + _MARGIN - ly
    img = reader.read_region(int(round(lx * ds)), int(round(ly * ds)), level, w, h)
    return img, (x0f - lx, y0f - ly)


def _resize(img: Image.Image, ox: float, oy: float, t: float, tile_px: int) -> np.ndarray:
    return np.asarray(img.resize((tile_px, tile_px), Image.BILINEAR, box=(ox, oy, ox + t, oy + t)))


def read_tile_direct(reader: SlideReader, x0: float, y0: float, tile0: float, level: int,
                     tile_px: int = TILE_PX) -> np.ndarray:
    """Reference path for a single tile (slow; used by tests and for small samples)."""
    ds = reader.level_downsamples[level]
    t = tile0 / ds
    img, (ox, oy) = _read_box(reader, level, x0 / ds, y0 / ds, t, t)
    return _resize(Image.fromarray(img), ox, oy, t, tile_px)


class RegionTiles(Dataset):
    """Each item is one region of up to region_tiles × region_tiles grid tiles, read in one go."""

    def __init__(self, reader_factory: Callable[[], SlideReader], grid: TileGrid, level: int, ds: float,
                 region_tiles: int = REGION_TILES, tile_px: int = TILE_PX):
        self.factory = reader_factory
        self.grid = grid
        self.level = level
        self.ds = ds
        self.tile_px = tile_px
        span = region_tiles * grid.tile_size0
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, (x, y) in enumerate(grid.coords0):
            groups[(int(x // span), int(y // span))].append(i)
        ordered = sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        self.regions = [np.asarray(v, np.int64) for _, v in ordered]
        self._reader: SlideReader | None = None

    def __len__(self) -> int:
        return len(self.regions)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._reader is None:
            self._reader = self.factory()
        idx = self.regions[i]
        c = self.grid.coords0[idx].astype(np.float64) / self.ds      # level-L coordinates
        t = self.grid.tile_size0 / self.ds
        x_min, y_min = c[:, 0].min(), c[:, 1].min()
        img, (ox, oy) = _read_box(self._reader, self.level, x_min, y_min,
                                  c[:, 0].max() - x_min + t, c[:, 1].max() - y_min + t)
        pil = Image.fromarray(img)
        out = np.empty((len(idx), 3, self.tile_px, self.tile_px), np.uint8)
        for k, (x, y) in enumerate(c):
            out[k] = _resize(pil, x - x_min + ox, y - y_min + oy, t, self.tile_px).transpose(2, 0, 1)
        return torch.from_numpy(out), torch.from_numpy(idx)


def collate_regions(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    tiles, idx = zip(*batch, strict=True)
    return torch.cat(tiles), torch.cat(idx)


def fixed_batches(chunks: Iterable[tuple[torch.Tensor, torch.Tensor]],
                  batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, int]]:
    """Re-batch into a fixed size; the last batch is padded, and n_valid says how many are real."""
    buf_t: list[torch.Tensor] = []
    buf_i: list[torch.Tensor] = []
    n = 0
    for t, i in chunks:
        buf_t.append(t)
        buf_i.append(i)
        n += len(i)
        while n >= batch_size:
            all_t, all_i = torch.cat(buf_t), torch.cat(buf_i)
            yield all_t[:batch_size], all_i[:batch_size], batch_size
            buf_t, buf_i = [all_t[batch_size:]], [all_i[batch_size:]]
            n -= batch_size
    if n:
        all_t, all_i = torch.cat(buf_t), torch.cat(buf_i)
        pad = batch_size - n
        yield (torch.cat([all_t, all_t[:1].expand(pad, *all_t.shape[1:])]),
               torch.cat([all_i, all_i[:1].expand(pad)]), n)
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_tiles.py -v && uv run ruff check .`
Expected: 5 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/tiles.py tests/test_tiles.py
git commit -m "feat(tiles): region reads cut into 224 px tiles, fixed-size batches" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Stain transforms (HED augmentation and Macenko), with the HED definition verified

**Files:**
- Create: `src/camelyon_mil/stain.py`, `tests/test_stain.py`, `docs/notes/hed-augmentation.md`
- Possibly modify: `src/camelyon_mil/config.py` (`HED_SIGMA`, only if Step 1 says so)

**Interfaces:**
- Produces:
  - `rgb_to_hed(x float (B,3,H,W) in [0,1], clamp=True) -> stains`
  - `hed_to_rgb(stains) -> float [0,1]`; with `clamp=True` these use the same maths as `skimage.color.rgb2hed` and `hed2rgb`. The augmentation uses `clamp=False`, so that a perturbation of zero returns the image unchanged (skimage's clamp of negative stain values to 0 does not round-trip).
  - `HedPerturbation(alpha: tuple[float,float,float], beta: tuple[float,float,float])` with `.draw(seed, sigma)` (static) and `.apply(x_uint8 (B,3,H,W)) -> uint8`
  - `view_seed(slide_id, view) -> int` (stable across runs)
  - `MACENKO_HE_REF (3,2)`, `MACENKO_MAXC_REF (2,)`, `IO = 240.0`
  - `StainEstimationError`
  - `MacenkoParams(he (3,2), max_c (2,))`
  - `macenko_estimate(pixels (N,3) uint8, io=IO, alpha=1.0, beta=0.15, min_pixels=1000) -> MacenkoParams`
  - `macenko_apply(x_uint8 (B,3,H,W), params, he_ref=MACENKO_HE_REF, maxc_ref=MACENKO_MAXC_REF, io=IO) -> uint8`
  - `sample_pixels(tiles (n,3,h,w) uint8, max_pixels=200_000, seed=0) -> (N,3) uint8`

- [ ] **Step 1: Verify the HED-light definition before writing code** (the augmented views are computed during extraction, so the definition must be right before the long run)

Read Tellez et al., "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology", *Medical Image Analysis* 2019 (arXiv:1902.06543). Use the section on HED colour augmentation. Write `docs/notes/hed-augmentation.md` with:
- the exact quote of the definition: the colour space, the formula for the perturbation, and the ranges for HED-light;
- whether the perturbed quantity is skimage's normalised `rgb2hed` output or raw optical density;
- one deliberate deviation: we perturb the stain values before skimage's clamp at zero (see Interfaces), so that α = 1, β = 0 leaves the image unchanged.

Decision rule:
- If the paper perturbs skimage `rgb2hed` stains as `s·α + β` with α ∈ [1−σ, 1+σ] and β ∈ [−σ, σ], keep the implementation below and set `HED_SIGMA` to the paper's HED-light σ.
- If the paper perturbs raw optical density, change `HedPerturbation.apply` to multiply β by `-_LOG_ADJUST` (≈ 13.8, converting OD units into skimage units). Record this in the note.
- If the paper cannot be read, write that in the note and keep σ = 0.05 in skimage units. The augmentation gallery in Task 14 is then the deciding check, done by the owner.

- [ ] **Step 2: Write the failing tests `tests/test_stain.py`**

```python
import numpy as np
import pytest
import torch
from helpers import HE_REF, synthetic_he
from skimage.color import hed2rgb, rgb2hed

from camelyon_mil import stain


def _batch(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.transpose(2, 0, 1).copy())[None]


def test_rgb_to_hed_matches_skimage():
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    ours = stain.rgb_to_hed(_batch(img).float() / 255)[0].permute(1, 2, 0).numpy()
    assert np.allclose(ours, rgb2hed(img), atol=1e-5)


def test_hed_to_rgb_matches_skimage():
    hed = rgb2hed(np.random.default_rng(1).integers(0, 256, (16, 16, 3), dtype=np.uint8))
    ours = stain.hed_to_rgb(torch.from_numpy(hed.transpose(2, 0, 1)).float()[None])[0].permute(1, 2, 0).numpy()
    assert np.allclose(ours, hed2rgb(hed), atol=1e-5)


def test_identity_perturbation_keeps_the_image():
    x = _batch(synthetic_he(64, 64))
    same = stain.HedPerturbation((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)).apply(x)
    assert (same.int() - x.int()).abs().max() <= 1


def test_perturbation_draw_is_deterministic_and_bounded():
    a = stain.HedPerturbation.draw(stain.view_seed("tumor_001", 0), 0.05)
    assert a == stain.HedPerturbation.draw(stain.view_seed("tumor_001", 0), 0.05)
    assert a != stain.HedPerturbation.draw(stain.view_seed("tumor_001", 1), 0.05)
    assert all(0.95 <= v <= 1.05 for v in a.alpha) and all(-0.05 <= v <= 0.05 for v in a.beta)
    out = a.apply(_batch(synthetic_he(32, 32)))
    assert out.dtype == torch.uint8


def _cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def test_macenko_recovers_the_stain_vectors():
    params = stain.macenko_estimate(synthetic_he(256, 256).reshape(-1, 3))
    assert _cos(params.he[:, 0], HE_REF[:, 0]) > 0.99   # haematoxylin first
    assert _cos(params.he[:, 1], HE_REF[:, 1]) > 0.99


def test_macenko_apply_with_reference_params_is_identity():
    img = synthetic_he(256, 256)[96:160, 96:160]     # tissue only: glass is not in the stain plane
    params = stain.MacenkoParams(stain.MACENKO_HE_REF, stain.MACENKO_MAXC_REF)
    out = stain.macenko_apply(_batch(img), params)[0].permute(1, 2, 0).numpy()
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 2


def test_macenko_maps_foreign_stains_onto_the_reference():
    foreign = np.array([[0.65, 0.30], [0.70, 0.85], [0.29, 0.43]])   # a bluer H, a redder E
    foreign = foreign / np.linalg.norm(foreign, axis=0)
    img = synthetic_he(256, 256, he=foreign)
    normalised = stain.macenko_apply(_batch(img), stain.macenko_estimate(img.reshape(-1, 3)))
    again = stain.macenko_estimate(normalised[0].permute(1, 2, 0).numpy().reshape(-1, 3))
    assert _cos(again.he[:, 0], HE_REF[:, 0]) > 0.98 and _cos(again.he[:, 1], HE_REF[:, 1]) > 0.98


def test_macenko_refuses_a_blank_image():
    with pytest.raises(stain.StainEstimationError):
        stain.macenko_estimate(np.full((5000, 3), 250, np.uint8))


def test_sample_pixels_caps_the_count():
    tiles = np.random.default_rng(0).integers(0, 256, (10, 3, 100, 100), dtype=np.uint8)
    assert stain.sample_pixels(tiles, max_pixels=5000).shape == (5000, 3)
```

- [ ] **Step 3: Run them; they fail**

Run: `uv run pytest tests/test_stain.py -v`
Expected: FAIL with `ImportError: cannot import name 'stain'`.

- [ ] **Step 4: Write `src/camelyon_mil/stain.py`**

```python
"""Stain transforms in torch, so they run on the GPU inside the extraction batch.

HED: colour deconvolution after Ruifrok & Johnston, the same maths as skimage.color.rgb2hed and
hed2rgb. Augmentation after Tellez et al. 2019 (definition: docs/notes/hed-augmentation.md).
Macenko et al. 2009: stain vectors estimated once per slide, then applied to every tile."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from skimage.color.colorconv import hed_from_rgb, rgb_from_hed

_LOG_ADJUST = math.log(1e-6)   # negative; skimage's normalisation constant

MACENKO_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MACENKO_MAXC_REF = np.array([1.9705, 1.0308])
IO = 240.0


def rgb_to_hed(x: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    m = torch.as_tensor(hed_from_rgb, dtype=torch.float32, device=x.device)
    logs = torch.log(x.float().clamp_min(1e-6)) / _LOG_ADJUST
    stains = torch.einsum("bchw,cd->bdhw", logs, m)
    return stains.clamp_min(0) if clamp else stains


def hed_to_rgb(stains: torch.Tensor) -> torch.Tensor:
    m = torch.as_tensor(rgb_from_hed, dtype=torch.float32, device=stains.device)
    log_rgb = -torch.einsum("bchw,cd->bdhw", stains * (-_LOG_ADJUST), m)
    return torch.exp(log_rgb).clamp(0, 1)


@dataclass(frozen=True)
class HedPerturbation:
    alpha: tuple[float, float, float]
    beta: tuple[float, float, float]

    @staticmethod
    def draw(seed: int, sigma: float) -> HedPerturbation:
        rng = np.random.default_rng(seed)
        return HedPerturbation(tuple(rng.uniform(1 - sigma, 1 + sigma, 3).tolist()),
                               tuple(rng.uniform(-sigma, sigma, 3).tolist()))

    def apply(self, x_uint8: torch.Tensor) -> torch.Tensor:
        dev = x_uint8.device
        a = torch.tensor(self.alpha, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        b = torch.tensor(self.beta, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        y = hed_to_rgb(rgb_to_hed(x_uint8.float() / 255, clamp=False) * a + b)
        return (y * 255).round().clamp(0, 255).to(torch.uint8)


def view_seed(slide_id: str, view: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{slide_id}:{view}".encode()).digest()[:8], "little")


class StainEstimationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MacenkoParams:
    he: np.ndarray      # (3, 2): haematoxylin column, then eosin column
    max_c: np.ndarray   # (2,): 99th-percentile concentrations


def macenko_estimate(pixels: np.ndarray, io: float = IO, alpha: float = 1.0, beta: float = 0.15,
                     min_pixels: int = 1000) -> MacenkoParams:
    od = -np.log((pixels.reshape(-1, 3).astype(np.float64) + 1) / io)
    od_hat = od[np.all(od > beta, axis=1)]
    if len(od_hat) < min_pixels:
        raise StainEstimationError(f"only {len(od_hat)} stained pixels")
    _, eig = np.linalg.eigh(np.cov(od_hat.T))
    plane = eig[:, 1:3]
    plane = plane * np.where(plane.sum(axis=0, keepdims=True) < 0, -1.0, 1.0)  # fix eigenvector signs
    proj = od_hat @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    he = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)
    he = he / np.linalg.norm(he, axis=0, keepdims=True)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    max_c = np.percentile(conc, 99, axis=1)
    if np.any(max_c <= 0) or np.any(he.sum(axis=0) <= 0):
        raise StainEstimationError("degenerate stain vectors")
    return MacenkoParams(he, max_c)


def macenko_apply(x_uint8: torch.Tensor, params: MacenkoParams, he_ref: np.ndarray = MACENKO_HE_REF,
                  maxc_ref: np.ndarray = MACENKO_MAXC_REF, io: float = IO) -> torch.Tensor:
    dev = x_uint8.device
    b, _, h, w = x_uint8.shape
    od = -torch.log((x_uint8.float() + 1) / io).reshape(b, 3, -1)
    pinv = torch.as_tensor(np.linalg.pinv(params.he), dtype=torch.float32, device=dev)          # (2, 3)
    conc = torch.einsum("kc,bcn->bkn", pinv, od)
    conc = conc * torch.as_tensor(maxc_ref / params.max_c, dtype=torch.float32, device=dev).view(1, 2, 1)
    ref = torch.as_tensor(he_ref, dtype=torch.float32, device=dev)
    # "- 1" inverts the "+ 1" in the optical density, so a slide already at the reference is unchanged
    out = io * torch.exp(-torch.einsum("ck,bkn->bcn", ref, conc)) - 1
    return out.clamp(0, 255).round().to(torch.uint8).reshape(b, 3, h, w)


def sample_pixels(tiles: np.ndarray, max_pixels: int = 200_000, seed: int = 0) -> np.ndarray:
    px = tiles.transpose(0, 2, 3, 1).reshape(-1, 3)
    if len(px) > max_pixels:
        px = px[np.random.default_rng(seed).choice(len(px), max_pixels, replace=False)]
    return px
```

- [ ] **Step 5: Run the tests; they pass**

Run: `uv run pytest tests/test_stain.py -v && uv run ruff check .`
Expected: 9 passed, and ruff clean. If the skimage comparison fails, read `skimage/color/colorconv.py` (`separate_stains` / `combine_stains`) in the installed version and match its maths exactly. Do not loosen the tolerance.

- [ ] **Step 6: Commit**

```bash
git add src/camelyon_mil/stain.py src/camelyon_mil/config.py tests/test_stain.py docs/notes/hed-augmentation.md
git commit -m "feat(stain): HED augmentation and per-slide Macenko in torch" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Encoders (Phikon-v2, ResNet-50)

**Files:**
- Create: `src/camelyon_mil/encoders.py`, `tests/test_encoders.py`

**Interfaces:**
- Consumes: `config.PHIKON_REPO`, `config.PHIKON_REVISION`.
- Produces:
  - `pick_device() -> torch.device`
  - `imagenet_normalise(x_uint8, dtype) -> Tensor`
  - the `Encoder` Protocol (`name: str`, `dim: int`, `__call__(x_uint8 (B,3,224,224)) -> float32 CPU (B, dim)`)
  - `PhikonV2(device=None, dtype=torch.float16, revision=PHIKON_REVISION)` and `ResNet50Trunc(device=None, dtype=torch.float16)`; both have `dim = 1024`, and their names are `"phikon"` and `"resnet50"`

- [ ] **Step 1: Write the failing tests `tests/test_encoders.py`**

```python
import functools

import numpy as np
import pytest
import torch

from camelyon_mil import encoders, grid, slide, tiles, tissue


def test_imagenet_normalise_matches_the_formula():
    x = torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)
    y = encoders.imagenet_normalise(x, torch.float32)
    want = (1 - torch.tensor(encoders.IMAGENET_MEAN)) / torch.tensor(encoders.IMAGENET_STD)
    assert torch.allclose(y[0, :, 0, 0], want)


@pytest.fixture(scope="module")
def real_tiles():
    from conftest import TUMOR_108
    if not TUMOR_108.exists():
        pytest.skip("data/slides/tumor_108.tif not present")
    r = slide.open_slide(TUMOR_108)
    thumb, mask_mpp = tissue.mask_level_image(r)
    g = grid.make_grid(r.level_dimensions[0], r.mpp0, tissue.tissue_mask(thumb), mask_mpp)
    level = slide.pick_level(r, 0.5)
    ds = tiles.RegionTiles(functools.partial(slide.open_slide, TUMOR_108), g, level, r.level_downsamples[level])
    batch, _ = ds[len(ds) // 2]
    return batch[:8]


def _cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


@pytest.mark.model
@pytest.mark.data
def test_phikon_shapes_and_fp16_agreement(real_tiles):
    f16 = encoders.PhikonV2(dtype=torch.float16)(real_tiles)
    f32 = encoders.PhikonV2(dtype=torch.float32)(real_tiles)
    assert f16.shape == (len(real_tiles), 1024) and f16.dtype == torch.float32
    assert _cos_rows(f16, f32).min() > 0.999


@pytest.mark.model
@pytest.mark.data
def test_phikon_matches_the_official_transformers_pipeline(real_tiles):
    """Our preprocessing + model against Owkin's published recipe: AutoImageProcessor, then CLS."""
    from PIL import Image
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(encoders.PHIKON_REPO, revision=encoders.PHIKON_REVISION)
    pils = [Image.fromarray(t.permute(1, 2, 0).numpy()) for t in real_tiles]
    pixels = proc(pils, return_tensors="pt")["pixel_values"]
    assert torch.allclose(pixels, encoders.imagenet_normalise(real_tiles, torch.float32), atol=1e-5)
    enc = encoders.PhikonV2(dtype=torch.float32)
    with torch.inference_mode():
        official = enc.model(pixel_values=pixels.to(enc.device)).last_hidden_state[:, 0].float().cpu()
    assert _cos_rows(enc(real_tiles), official).min() > 0.9999


@pytest.mark.model
@pytest.mark.data
def test_resnet50_trunc_shapes_and_fp16_agreement(real_tiles):
    f16 = encoders.ResNet50Trunc(dtype=torch.float16)(real_tiles)
    f32 = encoders.ResNet50Trunc(dtype=torch.float32)(real_tiles)
    assert f16.shape == (len(real_tiles), 1024)
    assert _cos_rows(f16, f32).min() > 0.999
    assert np.isfinite(f16.numpy()).all()
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_encoders.py -v`
Expected: FAIL with `ImportError: cannot import name 'encoders'`.

- [ ] **Step 3: Write `src/camelyon_mil/encoders.py`**

```python
"""Frozen tile encoders. Both return one 1024-dimensional vector per 224 px tile."""
from __future__ import annotations

from typing import Protocol

import torch

from .config import PHIKON_REPO, PHIKON_REVISION

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(Protocol):
    name: str
    dim: int

    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor: ...


def pick_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def imagenet_normalise(x_uint8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.to(dtype) / 255 - mean) / std


class PhikonV2:
    """Owkin Phikon-v2 (ViT-L/16, DINOv2), CLS token. Pinned revision; non-commercial licence."""
    name = "phikon"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype = torch.float16,
                 revision: str = PHIKON_REVISION):
        from transformers import AutoModel

        self.device = device or pick_device()
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(PHIKON_REPO, revision=revision).eval().to(self.device, dtype)

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = imagenet_normalise(x_uint8.to(self.device), self.dtype)
        return self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu()


class ResNet50Trunc:
    """ImageNet ResNet-50 cut after layer3 and average-pooled: the CLAM baseline encoder."""
    name = "resnet50"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype = torch.float16):
        from torchvision.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.device = device or pick_device()
        self.dtype = dtype
        self.net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3,
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.net = self.net.eval().to(self.device, dtype)

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return self.net(imagenet_normalise(x_uint8.to(self.device), self.dtype)).float().cpu()
```

- [ ] **Step 4: Run the tests; they pass** (the first run downloads ~1.2 GB for Phikon-v2 and ~100 MB for ResNet-50)

Run: `uv run pytest tests/test_encoders.py -v && uv run ruff check .`
Expected: 4 passed, and ruff clean. If the fp16 agreement fails for Phikon-v2, report the minimum cosine to the owner before changing anything. fp16 is a design decision.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/encoders.py tests/test_encoders.py
git commit -m "feat(encoders): Phikon-v2 (pinned) and truncated ResNet-50" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Per-slide HDF5 store

**Files:**
- Create: `src/camelyon_mil/store.py`, `tests/test_store.py`

**Interfaces:**
- Produces:
  - `write_slide(path, *, coords0, tile_size0, mpp0, features: dict[str, np.ndarray], thumbnail, tissue_mask, attrs: dict, tiles_jpeg: list[bytes] | None = None)`. It writes to `<path>.tmp`, sets `complete=True` last, then renames. Besides `coords0` (level-0 px) it stores `coords_um` (µm, float32).
  - `tmp_path_for(path) -> Path`
  - `is_complete(path) -> bool`
  - `read_attrs(path) -> dict` (values JSON-decoded)
  - `read_coords(path) -> tuple[np.ndarray, float]`
  - `read_coords_um(path) -> np.ndarray`
  - `read_features(path, name) -> np.ndarray (float16)`
  - `feature_names(path) -> list[str]`
  - `read_tile_jpeg(path, i) -> bytes`
  - `read_mask_and_thumbnail(path) -> tuple[np.ndarray, np.ndarray]` (thumbnail, mask)

- [ ] **Step 1: Write the failing tests `tests/test_store.py`**

```python
import numpy as np

from camelyon_mil import store


def _write(path, jpeg=None):
    rng = np.random.default_rng(0)
    feats = {"phikon_raw": rng.normal(size=(5, 1024)), "phikon_hed": rng.normal(size=(4, 5, 1024))}
    store.write_slide(path, coords0=np.arange(10).reshape(5, 2), tile_size0=495.6, mpp0=0.25,
                      features=feats, thumbnail=np.zeros((8, 8, 3), np.uint8), tissue_mask=np.eye(8, dtype=bool),
                      attrs={"slide_id": "tumor_001", "metadata": {"manufacturer": "Hamamatsu"},
                             "n_tiles": np.int64(5), "level_mpp": np.float64(0.45)},
                      tiles_jpeg=jpeg)
    return feats


def test_round_trip(tmp_path):
    p = tmp_path / "tumor_001.h5"
    feats = _write(p, jpeg=[b"\xff\xd8a", b"\xff\xd8bb", b"\xff\xd8c", b"d", b"e"])
    assert store.is_complete(p)
    assert store.feature_names(p) == ["phikon_hed", "phikon_raw"]
    raw = store.read_features(p, "phikon_raw")
    assert raw.dtype == np.float16 and np.allclose(raw, feats["phikon_raw"], atol=1e-2)
    assert store.read_features(p, "phikon_hed").shape == (4, 5, 1024)
    coords, t = store.read_coords(p)
    assert coords.tolist()[1] == [2, 3] and t == 495.6
    assert store.read_coords_um(p).tolist()[1] == [0.5, 0.75]
    a = store.read_attrs(p)
    assert a["slide_id"] == "tumor_001" and a["metadata"]["manufacturer"] == "Hamamatsu" and a["n_tiles"] == 5
    assert store.read_tile_jpeg(p, 1) == b"\xff\xd8bb"
    thumb, mask = store.read_mask_and_thumbnail(p)
    assert thumb.shape == (8, 8, 3) and mask.dtype == bool and mask.sum() == 8


def test_an_unfinished_tmp_file_is_not_complete(tmp_path):
    p = tmp_path / "x.h5"
    store.tmp_path_for(p).write_bytes(b"garbage")
    assert not store.is_complete(p)


def test_a_corrupt_file_is_not_complete(tmp_path):
    p = tmp_path / "x.h5"
    p.write_bytes(b"not hdf5")
    assert not store.is_complete(p)


def test_rewriting_replaces_the_file(tmp_path):
    p = tmp_path / "x.h5"
    _write(p)
    _write(p)
    assert store.is_complete(p) and not store.tmp_path_for(p).exists()
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_store.py -v`
Expected: FAIL with `ImportError: cannot import name 'store'`.

- [ ] **Step 3: Write `src/camelyon_mil/store.py`**

```python
"""One HDF5 file per slide. A file counts as complete only once `complete` is set, which happens last."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np


def tmp_path_for(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serialisable: {type(o)}")


def write_slide(path: Path, *, coords0: np.ndarray, tile_size0: float, mpp0: float,
                features: dict[str, np.ndarray], thumbnail: np.ndarray, tissue_mask: np.ndarray, attrs: dict,
                tiles_jpeg: list[bytes] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(path)
    with h5py.File(tmp, "w") as f:
        f.create_dataset("coords0", data=np.asarray(coords0, np.int64))
        f.create_dataset("coords_um", data=(np.asarray(coords0, np.float64) * mpp0).astype(np.float32))
        g = f.create_group("features")
        for name, arr in features.items():
            g.create_dataset(name, data=np.asarray(arr, np.float16), chunks=True, compression="lzf")
        f.create_dataset("thumbnail", data=thumbnail, compression="lzf")
        f.create_dataset("tissue_mask", data=np.asarray(tissue_mask, bool), compression="lzf")
        if tiles_jpeg is not None:
            ds = f.create_dataset("tiles_jpeg", (len(tiles_jpeg),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for i, b in enumerate(tiles_jpeg):
                ds[i] = np.frombuffer(b, np.uint8)
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v, default=_json_default)
        f.attrs["tile_size0"] = float(tile_size0)
        f.attrs["mpp0"] = float(mpp0)
        f.attrs["complete"] = True
    os.replace(tmp, path)


def is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            return bool(f.attrs.get("complete", False))
    except OSError:
        return False


def read_attrs(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        out = {}
        for k, v in f.attrs.items():
            out[k] = json.loads(v) if isinstance(v, str) else (v.item() if isinstance(v, np.generic) else v)
        return out


def read_coords(path: Path) -> tuple[np.ndarray, float]:
    with h5py.File(path, "r") as f:
        return f["coords0"][()], float(f.attrs["tile_size0"])


def read_coords_um(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["coords_um"][()]


def read_features(path: Path, name: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["features"][name][()]


def feature_names(path: Path) -> list[str]:
    with h5py.File(path, "r") as f:
        return sorted(f["features"].keys())


def read_tile_jpeg(path: Path, i: int) -> bytes:
    with h5py.File(path, "r") as f:
        return f["tiles_jpeg"][i].tobytes()


def read_mask_and_thumbnail(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        return f["thumbnail"][()], f["tissue_mask"][()]
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_store.py -v && uv run ruff check .`
Expected: 4 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/store.py tests/test_store.py
git commit -m "feat(store): atomic per-slide HDF5 with completion marker" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Per-slide extraction

**Files:**
- Create: `src/camelyon_mil/extract.py`, `tests/test_extract.py`

**Interfaces:**
- Consumes: everything from Tasks 5–10.
- Produces:
  - `ExtractOptions(with_views=False, keep_jpeg=False, macenko=True, batch_size=BATCH_SIZE, region_tiles=REGION_TILES, num_workers=NUM_WORKERS, n_views=N_AUG_VIEWS, hed_sigma=HED_SIGMA, macenko_sample_tiles=64)` (a frozen dataclass)
  - `NoTissueError`
  - `encode_jpeg(tile_chw_uint8, quality=JPEG_QUALITY) -> bytes`
  - `estimate_slide_macenko(reader, grid, level, slide_id, n_sample=64) -> MacenkoParams` (raises `StainEstimationError`); Task 12's gallery reuses it
  - `extract_slide(slide_path, slide_id, out_path, encoders: dict[str, Encoder], opts: ExtractOptions | None = None, reader_factory=open_slide, device=None, variant_encoder="phikon", extra_attrs: dict | None = None) -> dict` with the keys `slide_id, n_tiles, seconds, tiles_per_s, macenko_error, timings`. `timings` holds seconds per stage: `setup`, `macenko_estimate`, `read_wait`, `<name>_raw` per encoder, `macenko`, `hed`, `jpeg`.
- Output features: `<name>_raw` for every encoder; `phikon_macenko`; `phikon_hed` with shape `(n_views, N, dim)` if `with_views`. If the Macenko estimate fails for a slide, `phikon_macenko` holds a copy of `phikon_raw`, and the attrs say `macenko_failed: true` plus `macenko_error`. That way every slide has every feature set, and the A-mac arm handles the failure as "no normalisation" without a special case.
- Attrs include `md5` (via `extra_attrs`, from the manifest), `mpp0`, scanner metadata, the Phikon-v2 revision and the code version.

- [ ] **Step 1: Write the failing tests `tests/test_extract.py`**

```python
import functools

import numpy as np
import pytest
import torch
from helpers import synthetic_he

from camelyon_mil import extract, slide, store, tiles


class StubEncoder:
    """Mean and standard deviation per colour channel: cheap, and sensitive to every pixel."""
    name = "stub"
    dim = 6

    def __call__(self, x_uint8):
        x = x_uint8.float().cpu() / 255
        return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], 1)


def _factory(img, mpp0, _path=None):
    return slide.ArrayReader(img, mpp0=mpp0, n_levels=4)


@pytest.fixture
def synthetic():
    img = synthetic_he(384, 576, seed=3)
    return img, functools.partial(_factory, img, 4.0)


def _opts(**kw):
    return extract.ExtractOptions(num_workers=0, batch_size=16, region_tiles=4, **kw)


def test_extract_writes_every_variant_with_correct_tile_order(tmp_path, synthetic):
    img, factory = synthetic
    out = tmp_path / "s.h5"
    stats = extract.extract_slide("unused", "tumor_999", out, {"phikon": StubEncoder()},
                                  _opts(with_views=True, keep_jpeg=True), reader_factory=factory,
                                  device=torch.device("cpu"), extra_attrs={"md5": "abc"})
    assert store.is_complete(out)
    n = stats["n_tiles"]
    assert n > 20 and stats["macenko_error"] == ""
    assert {"phikon_raw", "macenko", "hed", "jpeg", "read_wait"} <= set(stats["timings"])
    assert set(store.feature_names(out)) == {"phikon_raw", "phikon_macenko", "phikon_hed"}
    assert store.read_features(out, "phikon_hed").shape == (4, n, 6)
    reader = factory(None)
    coords, t0 = store.read_coords(out)
    raw = store.read_features(out, "phikon_raw")
    level = slide.pick_level(reader, 0.5)
    for j in [0, n // 2, n - 1]:
        ref = tiles.read_tile_direct(reader, *coords[j], t0, level)
        want = StubEncoder()(torch.from_numpy(ref.transpose(2, 0, 1).copy())[None])[0].numpy()
        assert np.allclose(raw[j], want, atol=2e-2), f"tile {j} is out of order"
    hed = store.read_features(out, "phikon_hed")
    assert not np.allclose(hed[0], hed[1])          # views differ
    assert store.read_tile_jpeg(out, n - 1)[:2] == b"\xff\xd8"
    attrs = store.read_attrs(out)
    assert attrs["n_tiles"] == n and len(attrs["hed_views"]) == 4 and "macenko" in attrs
    assert attrs["md5"] == "abc" and attrs["macenko_failed"] is False
    assert np.allclose(store.read_coords_um(out), coords * 4.0)


def test_a_failed_macenko_estimate_falls_back_to_raw(tmp_path, synthetic, monkeypatch):
    _, factory = synthetic

    def fail(*args, **kwargs):
        raise extract.StainEstimationError("only 12 stained pixels")

    monkeypatch.setattr(extract, "macenko_estimate", fail)
    out = tmp_path / "s.h5"
    stats = extract.extract_slide("unused", "normal_999", out, {"phikon": StubEncoder()}, _opts(),
                                  reader_factory=factory, device=torch.device("cpu"))
    assert stats["macenko_error"] == "only 12 stained pixels"
    assert np.array_equal(store.read_features(out, "phikon_macenko"), store.read_features(out, "phikon_raw"))
    assert store.read_attrs(out)["macenko_failed"] is True


def test_extract_without_views_or_jpeg(tmp_path, synthetic):
    _, factory = synthetic
    out = tmp_path / "s.h5"
    extract.extract_slide("unused", "patient_000_node_0", out, {"phikon": StubEncoder()}, _opts(),
                          reader_factory=factory, device=torch.device("cpu"))
    assert set(store.feature_names(out)) == {"phikon_raw", "phikon_macenko"}
    with pytest.raises(KeyError):
        store.read_tile_jpeg(out, 0)


def test_extract_raises_on_a_blank_slide(tmp_path):
    blank = functools.partial(_factory, np.full((256, 256, 3), 255, np.uint8), 4.0)
    with pytest.raises(extract.NoTissueError):
        extract.extract_slide("unused", "x", tmp_path / "x.h5", {"phikon": StubEncoder()}, _opts(),
                              reader_factory=blank, device=torch.device("cpu"))
    assert not (tmp_path / "x.h5").exists()


def test_encode_jpeg_returns_a_jpeg():
    tile = torch.zeros((3, 224, 224), dtype=torch.uint8)
    assert extract.encode_jpeg(tile)[:2] == b"\xff\xd8"
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_extract.py -v`
Expected: FAIL with `ImportError: cannot import name 'extract'`.

- [ ] **Step 3: Write `src/camelyon_mil/extract.py`**

```python
"""Extract all feature sets for one slide: tissue → 112 µm grid → regions → fixed batches → encoders."""
from __future__ import annotations

import functools
import io
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import __version__
from .config import (
    BATCH_SIZE,
    HED_SIGMA,
    JPEG_QUALITY,
    N_AUG_VIEWS,
    NUM_WORKERS,
    PHIKON_REVISION,
    REGION_TILES,
    TARGET_MPP,
    TILE_PX,
    TILE_UM,
)
from .encoders import Encoder, pick_device
from .grid import TileGrid, make_grid
from .slide import SlideReader, level_mpp, open_slide, pick_level
from .stain import (
    HedPerturbation,
    MacenkoParams,
    StainEstimationError,
    macenko_apply,
    macenko_estimate,
    sample_pixels,
    view_seed,
)
from .store import write_slide
from .tiles import RegionTiles, collate_regions, fixed_batches, read_tile_direct
from .tissue import mask_level_image, tissue_mask


@dataclass(frozen=True)
class ExtractOptions:
    with_views: bool = False       # HED-augmented views: CAMELYON16 training slides
    keep_jpeg: bool = False        # keep the tiles themselves: CAMELYON16 test slides
    macenko: bool = True
    batch_size: int = BATCH_SIZE
    region_tiles: int = REGION_TILES
    num_workers: int = NUM_WORKERS
    n_views: int = N_AUG_VIEWS
    hed_sigma: float = HED_SIGMA
    macenko_sample_tiles: int = 64


class NoTissueError(RuntimeError):
    pass


def encode_jpeg(tile_chw_uint8: torch.Tensor, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(tile_chw_uint8.permute(1, 2, 0).numpy()).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def estimate_slide_macenko(reader: SlideReader, grid: TileGrid, level: int, slide_id: str,
                           n_sample: int = 64) -> MacenkoParams:
    """Stain vectors from a fixed random sample of the slide's tissue tiles (seeded by the slide ID).
    Raises StainEstimationError. Used by extraction and by the QC gallery, so both show the same colours."""
    rng = np.random.default_rng(view_seed(slide_id, -1))
    pick = rng.choice(len(grid), min(len(grid), n_sample), replace=False)
    sample = np.stack([read_tile_direct(reader, *grid.coords0[i], grid.tile_size0, level).transpose(2, 0, 1)
                       for i in pick])
    return macenko_estimate(sample_pixels(sample, seed=0))


def extract_slide(slide_path: Path | str, slide_id: str, out_path: Path, encoders: dict[str, Encoder],
                  opts: ExtractOptions | None = None,
                  reader_factory: Callable[[Path | str], SlideReader] = open_slide,
                  device: torch.device | None = None, variant_encoder: str = "phikon",
                  extra_attrs: dict | None = None) -> dict:
    opts = opts or ExtractOptions()
    device = device or pick_device()
    timings: dict[str, float] = defaultdict(float)
    t_start = time.perf_counter()
    reader = reader_factory(slide_path)
    level = pick_level(reader, TARGET_MPP)
    thumb, mask_mpp = mask_level_image(reader)
    mask = tissue_mask(thumb)
    grid = make_grid(reader.level_dimensions[0], reader.mpp0, mask, mask_mpp)
    n = len(grid)
    if n == 0:
        raise NoTissueError(f"{slide_id}: no tissue found")
    attrs: dict = {
        "slide_id": slide_id, "mpp0": reader.mpp0, "level": level, "level_mpp": level_mpp(reader, level),
        "mask_mpp": mask_mpp, "tile_um": TILE_UM, "tile_px": TILE_PX, "n_tiles": n,
        "phikon_revision": PHIKON_REVISION, "metadata": reader.metadata(), "code_version": __version__,
        **(extra_attrs or {}),
    }
    timings["setup"] = time.perf_counter() - t_start

    mac, mac_error = None, ""
    if opts.macenko:
        t = time.perf_counter()
        try:
            mac = estimate_slide_macenko(reader, grid, level, slide_id, opts.macenko_sample_tiles)
            attrs["macenko"] = {"he": mac.he, "max_c": mac.max_c}
        except StainEstimationError as e:
            mac_error = str(e)
            attrs["macenko_error"] = mac_error
        attrs["macenko_failed"] = mac is None
        timings["macenko_estimate"] = time.perf_counter() - t

    views = ([HedPerturbation.draw(view_seed(slide_id, v), opts.hed_sigma) for v in range(opts.n_views)]
             if opts.with_views else [])
    if views:
        attrs["hed_views"] = [{"alpha": p.alpha, "beta": p.beta} for p in views]

    var = encoders[variant_encoder]
    feats = {f"{name}_raw": np.zeros((n, enc.dim), np.float16) for name, enc in encoders.items()}
    if mac is not None:
        feats[f"{variant_encoder}_macenko"] = np.zeros((n, var.dim), np.float16)
    if views:
        feats[f"{variant_encoder}_hed"] = np.zeros((len(views), n, var.dim), np.float16)
    jpegs: list[bytes] | None = [b""] * n if opts.keep_jpeg else None

    dataset = RegionTiles(functools.partial(reader_factory, slide_path), grid, level,
                          reader.level_downsamples[level], opts.region_tiles)
    loader = DataLoader(dataset, batch_size=4, num_workers=opts.num_workers, collate_fn=collate_regions,
                        prefetch_factor=4 if opts.num_workers else None)
    batches = iter(fixed_batches(loader, opts.batch_size))
    while True:
        t = time.perf_counter()
        nxt = next(batches, None)
        timings["read_wait"] += time.perf_counter() - t
        if nxt is None:
            break
        batch, idx, n_valid = nxt
        real = idx[:n_valid].numpy()
        x = batch.to(device)
        for name, enc in encoders.items():        # .numpy() waits for the GPU, so the timings are honest
            t = time.perf_counter()
            feats[f"{name}_raw"][real] = enc(x)[:n_valid].numpy()
            timings[f"{name}_raw"] += time.perf_counter() - t
        if mac is not None:
            t = time.perf_counter()
            feats[f"{variant_encoder}_macenko"][real] = var(macenko_apply(x, mac))[:n_valid].numpy()
            timings["macenko"] += time.perf_counter() - t
        if views:
            t = time.perf_counter()
            for v, p in enumerate(views):
                feats[f"{variant_encoder}_hed"][v, real] = var(p.apply(x))[:n_valid].numpy()
            timings["hed"] += time.perf_counter() - t
        if jpegs is not None:
            t = time.perf_counter()
            for k, i in enumerate(real):
                jpegs[i] = encode_jpeg(batch[k])
            timings["jpeg"] += time.perf_counter() - t

    if opts.macenko and mac is None:              # no normalisation possible: A-mac sees raw features
        feats[f"{variant_encoder}_macenko"] = feats[f"{variant_encoder}_raw"]
    seconds = time.perf_counter() - t_start
    attrs["seconds"] = seconds
    attrs["timings"] = {k: round(v, 2) for k, v in timings.items()}
    write_slide(out_path, coords0=grid.coords0, tile_size0=grid.tile_size0, mpp0=reader.mpp0, features=feats,
                thumbnail=thumb, tissue_mask=mask, attrs=attrs, tiles_jpeg=jpegs)
    return {"slide_id": slide_id, "n_tiles": n, "seconds": round(seconds, 1),
            "tiles_per_s": round(n / seconds, 1), "macenko_error": mac_error, "timings": attrs["timings"]}
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_extract.py -v && uv run ruff check .`
Expected: 5 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/extract.py tests/test_extract.py
git commit -m "feat(extract): per-slide extraction of raw, Macenko and HED-view features" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Quality checks (tissue Dice, contact sheet, augmentation gallery)

**Files:**
- Create: `src/camelyon_mil/qc.py`, `tests/test_qc.py`

**Interfaces:**
- Consumes: `store.read_mask_and_thumbnail`, `extract.estimate_slide_macenko` (so the gallery shows the Macenko colours of the extraction itself), plus the slide, tissue, grid, tiles and stain functions.
- Produces:
  - `official_mask_key(slide_id) -> str` (`CAMELYON16/background_tissue/<id>_tissue.tif`)
  - `load_official_mask(path, shape) -> bool array of shape (rows, cols)`
  - `dice(a, b) -> float`
  - `tissue_dice(h5_path, official_mask_path) -> float`
  - `contact_sheet(h5_paths, out_png, cols=6, cell=320) -> Path`
  - `augmentation_sheet(slide_path, slide_id, out_png, n_tiles=6, seed=0) -> Path`, with the columns raw, Macenko, and HED views 0–3

- [ ] **Step 1: Write the failing tests `tests/test_qc.py`**

```python
import numpy as np
import pytest
import tifffile
from PIL import Image

from camelyon_mil import qc, store


def test_dice_basic_cases():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert qc.dice(a, a) == 1.0
    assert qc.dice(a, ~a) == 0.0
    b = np.zeros((4, 4), bool)
    b[:1] = True
    assert qc.dice(a, b) == pytest.approx(2 * 4 / (8 + 4))
    assert qc.dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0


def test_load_official_mask_picks_a_page_and_resizes(tmp_path):
    p = tmp_path / "m.tif"
    big = np.zeros((400, 600), np.uint8)
    big[:, :300] = 1
    with tifffile.TiffWriter(p) as w:
        for f in (1, 2, 4):
            w.write(big[::f, ::f], tile=(16, 16), compression="lzw")
    m = qc.load_official_mask(p, (50, 75))
    assert m.shape == (50, 75) and m.dtype == bool
    assert m[:, :35].all() and not m[:, 40:].any()


def _h5(path, mask):
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 4))},
                      thumbnail=np.full(mask.shape + (3,), 200, np.uint8), tissue_mask=mask,
                      attrs={"slide_id": path.stem})


def test_tissue_dice_compares_stored_and_official(tmp_path):
    mask = np.zeros((40, 60), bool)
    mask[:, :30] = True
    _h5(tmp_path / "normal_001.h5", mask)
    official = tmp_path / "normal_001_tissue.tif"
    tifffile.imwrite(official, mask.astype(np.uint8), tile=(16, 16))
    assert qc.tissue_dice(tmp_path / "normal_001.h5", official) == pytest.approx(1.0)


def test_contact_sheet_lays_out_cells(tmp_path):
    for i in range(3):
        _h5(tmp_path / f"s{i}.h5", np.eye(40, 60, dtype=bool))
    out = qc.contact_sheet(sorted(tmp_path.glob("*.h5")), tmp_path / "sheet.png", cols=2, cell=100)
    assert Image.open(out).size == (200, 2 * 118)


def test_official_mask_key():
    assert qc.official_mask_key("tumor_001") == "CAMELYON16/background_tissue/tumor_001_tissue.tif"


@pytest.mark.data
def test_augmentation_sheet_on_tumor_108(tumor_108, tmp_path):
    out = qc.augmentation_sheet(tumor_108, "tumor_108", tmp_path / "aug.png", n_tiles=2)
    assert Image.open(out).size == (6 * 224, 20 + 2 * 224)
```

- [ ] **Step 2: Run them; they fail**

Run: `uv run pytest tests/test_qc.py -v`
Expected: FAIL with `ImportError: cannot import name 'qc'`.

- [ ] **Step 3: Write `src/camelyon_mil/qc.py`**

```python
"""Quality checks: tissue masks against the official CAMELYON16 masks, contact sheets, stain galleries."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from .config import HED_SIGMA, N_AUG_VIEWS, TARGET_MPP, TILE_PX
from .extract import estimate_slide_macenko
from .grid import make_grid
from .slide import open_slide, pick_level
from .stain import HedPerturbation, macenko_apply, view_seed
from .store import read_mask_and_thumbnail
from .tiles import read_tile_direct
from .tissue import mask_level_image, tissue_mask

_LABEL_H = 18


def official_mask_key(slide_id: str) -> str:
    return f"CAMELYON16/background_tissue/{slide_id}_tissue.tif"


def load_official_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Official tissue mask (values > 0 = tissue), resized with nearest neighbour to `shape` (rows, cols)."""
    with tifffile.TiffFile(path) as tf:
        pages = sorted(tf.pages, key=lambda p: p.shape[0])
        page = next((p for p in pages if p.shape[0] >= shape[0]), pages[-1])
        arr = page.asarray() > 0
    img = Image.fromarray(arr.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(img) > 127


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int(np.logical_and(a, b).sum()) / s


def tissue_dice(h5_path: Path, official_mask_path: Path) -> float:
    _, mask = read_mask_and_thumbnail(h5_path)
    return dice(mask, load_official_mask(official_mask_path, mask.shape))


def _grid_sheet(cells: list[Image.Image], cols: int, cell_w: int, cell_h: int) -> Image.Image:
    rows = math.ceil(len(cells) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * cell_w, (i // cols) * cell_h))
    return sheet


def contact_sheet(h5_paths: list[Path], out_png: Path, cols: int = 6, cell: int = 320) -> Path:
    cells = []
    for p in h5_paths:
        thumb, mask = read_mask_and_thumbnail(p)
        arr = np.asarray(Image.fromarray(thumb).convert("RGB")).copy()
        edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
        arr[edge] = (255, 0, 0)
        im = Image.fromarray(arr)
        im.thumbnail((cell, cell))
        canvas = Image.new("RGB", (cell, cell + _LABEL_H), "white")
        canvas.paste(im, (0, _LABEL_H))
        ImageDraw.Draw(canvas).text((4, 2), p.stem, fill="black")
        cells.append(canvas)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _grid_sheet(cells, cols, cell, cell + _LABEL_H).save(out_png)
    return out_png


def augmentation_sheet(slide_path: Path, slide_id: str, out_png: Path, n_tiles: int = 6, seed: int = 0) -> Path:
    """Rows: random tissue tiles. Columns: raw, Macenko, HED views 0–3, exactly as extraction computes them."""
    reader = open_slide(slide_path)
    level = pick_level(reader, TARGET_MPP)
    thumb, mask_mpp = mask_level_image(reader)
    grid = make_grid(reader.level_dimensions[0], reader.mpp0, tissue_mask(thumb), mask_mpp)
    rng = np.random.default_rng(seed)

    ids = rng.choice(len(grid), n_tiles, replace=False)
    shown = torch.from_numpy(np.stack([
        read_tile_direct(reader, *grid.coords0[i], grid.tile_size0, level).transpose(2, 0, 1) for i in ids]))
    params = estimate_slide_macenko(reader, grid, level, slide_id)
    columns = [("raw", shown), ("Macenko", macenko_apply(shown, params))]
    columns += [(f"HED view {v}", HedPerturbation.draw(view_seed(slide_id, v), HED_SIGMA).apply(shown))
                for v in range(N_AUG_VIEWS)]
    sheet = Image.new("RGB", (len(columns) * TILE_PX, 20 + n_tiles * TILE_PX), "white")
    draw = ImageDraw.Draw(sheet)
    for c, (label, batch) in enumerate(columns):
        draw.text((c * TILE_PX + 4, 4), label, fill="black")
        for r in range(n_tiles):
            sheet.paste(Image.fromarray(batch[r].permute(1, 2, 0).numpy()), (c * TILE_PX, 20 + r * TILE_PX))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png
```

- [ ] **Step 4: Run the tests; they pass**

Run: `uv run pytest tests/test_qc.py -v && uv run ruff check .`
Expected: 6 passed, and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/camelyon_mil/qc.py tests/test_qc.py
git commit -m "feat(qc): tissue Dice, contact sheet and stain gallery" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 13: Batch runner with resume, and the `cm` command

**Files:**
- Create: `src/camelyon_mil/runner.py`, `tests/test_runner.py`, `tests/test_cli.py`
- Modify: `src/camelyon_mil/cli.py` (replace the whole file)

**Interfaces:**
- Consumes: `manifest.read_records`, `manifest.build_and_write`, `bucket.fetch_metadata`, `bucket.object_url`, `bucket.download_small`, `fetch.Prefetcher`, `fetch.FetchItem`, `store.is_complete`, `extract.extract_slide`, `extract.ExtractOptions`, the qc functions, and the encoders.
- Produces:
  - `SlideJob(slide_id, url, md5, local_path, out_path, options: ExtractOptions)`
  - `plan_jobs(records, paths, dataset, only=None) -> list[SlideJob]` (sorted by slide_id; `with_views` for CAMELYON16 train; `keep_jpeg` for CAMELYON16 test)
  - `pilot_ids(records) -> set[str]` (the first 8 `normal_`, first 8 `tumor_` and first 4 `test_`)
  - `RunSummary(done, skipped, failed)`
  - `run_jobs(jobs, extract_fn, failures_csv, log=print, prefetch_fn=Prefetcher, keep_ids=frozenset()) -> RunSummary`
  - CLI subcommands: `metadata`, `extract --set {c16,c17} [--pilot] [--only ID ...] [--workers N]`, `smoke`, `qc-tissue [--only ID ...]`, `qc-augment [SLIDE_ID]`

- [ ] **Step 1: Write the failing tests `tests/test_runner.py`**

```python
import csv

import numpy as np

from camelyon_mil import runner, store
from camelyon_mil.config import project_paths
from camelyon_mil.manifest import SlideRecord


def _rec(sid, dataset="c16", subset="train"):
    return SlideRecord(sid, dataset, subset, 0, sid, f"CAMELYON16/images/{sid}.tif", 1, "m", "")


def test_plan_jobs_sets_options_by_subset(tmp_path):
    paths = project_paths(tmp_path)
    recs = [_rec("tumor_001"), _rec("test_001", subset="test"),
            _rec("patient_000_node_0", "c17", "labelled")]
    c16 = runner.plan_jobs(recs, paths, "c16")
    assert [j.slide_id for j in c16] == ["test_001", "tumor_001"]
    test_job, train_job = c16
    assert train_job.options.with_views and not train_job.options.keep_jpeg
    assert test_job.options.keep_jpeg and not test_job.options.with_views
    assert train_job.out_path == paths.features / "c16" / "tumor_001.h5"
    assert train_job.url.endswith("/CAMELYON16/images/tumor_001.tif")
    (c17,) = runner.plan_jobs(recs, paths, "c17")
    assert not c17.options.with_views and not c17.options.keep_jpeg


def test_pilot_ids_mixes_the_three_kinds():
    recs = ([_rec(f"normal_{i:03d}") for i in range(20)] + [_rec(f"tumor_{i:03d}") for i in range(20)]
            + [_rec(f"test_{i:03d}", subset="test") for i in range(20)])
    ids = runner.pilot_ids(recs)
    assert len(ids) == 20 and "normal_007" in ids and "tumor_007" in ids and "test_003" in ids
    assert "normal_008" not in ids


def _complete(path):
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 2))}, thumbnail=np.zeros((2, 2, 3), np.uint8),
                      tissue_mask=np.ones((2, 2), bool), attrs={})


def test_run_jobs_skips_done_records_failures_and_cleans_up(tmp_path):
    paths = project_paths(tmp_path)
    recs = [_rec(f"tumor_{i:03d}") for i in range(5)]
    jobs = runner.plan_jobs(recs, paths, "c16")
    _complete(jobs[0].out_path)                                   # already done

    def fake_prefetch(items):
        for item in items:
            if "tumor_002" in item.url:
                yield item, OSError("download failed")
                continue
            item.dest.parent.mkdir(parents=True, exist_ok=True)
            item.dest.write_bytes(b"slide")
            yield item, item.dest

    def fake_extract(job):
        if job.slide_id == "tumor_003":
            raise ValueError("bad slide")
        _complete(job.out_path)
        return {"slide_id": job.slide_id, "n_tiles": 10, "tiles_per_s": 100.0, "seconds": 0.1}

    keep = paths.slides / "tumor_004.tif"
    summary = runner.run_jobs(jobs, fake_extract, paths.logs / "failures.csv", log=lambda *_: None,
                              prefetch_fn=fake_prefetch, keep_ids=frozenset({"tumor_004"}))
    assert (summary.done, summary.skipped, summary.failed) == (2, 1, 2)
    with open(paths.logs / "failures.csv") as f:
        rows = {r["slide_id"]: r["stage"] for r in csv.DictReader(f)}
    assert rows == {"tumor_002": "download", "tumor_003": "extract"}
    assert not (paths.slides / "tumor_001.tif").exists()          # deleted after processing
    assert not (paths.slides / "tumor_003.tif").exists()          # deleted after a failure too
    assert keep.exists()                                          # protected
```

- [ ] **Step 2: Write the failing tests `tests/test_cli.py`**

```python
import pytest

from camelyon_mil import cli


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "extract" in capsys.readouterr().out


def test_extract_requires_a_set():
    with pytest.raises(SystemExit) as e:
        cli.main(["extract"])
    assert e.value.code == 2


def test_parser_accepts_the_pilot_flag():
    args = cli.build_parser().parse_args(["extract", "--set", "c16", "--pilot", "--workers", "3"])
    assert args.set == "c16" and args.pilot and args.workers == 3
```

- [ ] **Step 3: Run them; they fail**

Run: `uv run pytest tests/test_runner.py tests/test_cli.py -v`
Expected: FAIL with `ImportError: cannot import name 'runner'`, and assertion errors in `test_cli`.

- [ ] **Step 4: Write `src/camelyon_mil/runner.py`**

```python
"""Batch extraction over the manifest: prefetch, extract, delete; resumable and failure-tolerant."""
from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .bucket import object_url
from .config import Paths
from .extract import ExtractOptions
from .fetch import FetchItem, Prefetcher
from .manifest import SlideRecord
from .store import is_complete


@dataclass(frozen=True)
class SlideJob:
    slide_id: str
    url: str
    md5: str
    local_path: Path
    out_path: Path
    options: ExtractOptions


def plan_jobs(records: list[SlideRecord], paths: Paths, dataset: str,
              only: set[str] | None = None) -> list[SlideJob]:
    jobs = []
    for r in sorted(records, key=lambda r: r.slide_id):
        if r.dataset != dataset or (only and r.slide_id not in only):
            continue
        opts = ExtractOptions(with_views=r.dataset == "c16" and r.subset == "train",
                              keep_jpeg=r.dataset == "c16" and r.subset == "test")
        jobs.append(SlideJob(r.slide_id, object_url(r.key), r.md5, paths.slides / f"{r.slide_id}.tif",
                             paths.features / r.dataset / f"{r.slide_id}.h5", opts))
    return jobs


def pilot_ids(records: list[SlideRecord]) -> set[str]:
    ids = sorted(r.slide_id for r in records if r.dataset == "c16")
    pick = []
    for prefix, k in (("normal_", 8), ("tumor_", 8), ("test_", 4)):
        pick += [i for i in ids if i.startswith(prefix)][:k]
    return set(pick)


@dataclass
class RunSummary:
    done: int = 0
    skipped: int = 0
    failed: int = 0


def _record_failure(path: Path, slide_id: str, stage: str, err: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["slide_id", "stage", "error", "time"])
        w.writerow([slide_id, stage, repr(err)[:500], datetime.now(UTC).isoformat(timespec="seconds")])


def run_jobs(jobs: list[SlideJob], extract_fn: Callable[[SlideJob], dict], failures_csv: Path,
             log: Callable[[str], None] = print,
             prefetch_fn: Callable[[Iterable[FetchItem]], Iterable] = Prefetcher,
             keep_ids: frozenset[str] = frozenset()) -> RunSummary:
    summary = RunSummary()
    pending = []
    for j in jobs:
        if is_complete(j.out_path):
            summary.skipped += 1
        else:
            pending.append(j)
    log(f"{len(pending)} to do, {summary.skipped} already complete")
    t0 = time.time()
    items = [FetchItem(j.url, j.local_path, j.md5) for j in pending]
    for k, (_, result) in enumerate(prefetch_fn(items)):
        job = pending[k]
        stage = "download"
        try:
            if isinstance(result, BaseException):
                raise result
            stage = "extract"
            stats = extract_fn(job)
            summary.done += 1
            per_slide = (time.time() - t0) / (k + 1)
            eta_h = per_slide * (len(pending) - k - 1) / 3600
            log(f"[{k + 1}/{len(pending)}] {job.slide_id}: {stats['n_tiles']} tiles, "
                f"{stats['tiles_per_s']} tiles/s, ETA {eta_h:.1f} h")
        except Exception as e:  # recorded and skipped; KeyboardInterrupt still stops the run
            summary.failed += 1
            _record_failure(failures_csv, job.slide_id, stage, e)
            log(f"[{k + 1}/{len(pending)}] {job.slide_id}: FAILED at {stage}: {e!r}")
        finally:
            if job.slide_id not in keep_ids:
                job.local_path.unlink(missing_ok=True)
    log(f"done {summary.done}, skipped {summary.skipped}, failed {summary.failed}")
    return summary
```

- [ ] **Step 5: Replace `src/camelyon_mil/cli.py`**

```python
"""The `cm` command."""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import urllib.error
from datetime import UTC, datetime

from .config import NUM_WORKERS, project_paths

KEEP = frozenset({"tumor_108"})   # the benchmark slide stays on disk


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cm", description="CAMELYON MIL pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("metadata", help="list the bucket, download the label files, build and check the manifest")
    ex = sub.add_parser("extract", help="download slides and extract features")
    ex.add_argument("--set", choices=["c16", "c17"], required=True)
    ex.add_argument("--pilot", action="store_true", help="20 CAMELYON16 slides: 8 normal, 8 tumour, 4 test")
    ex.add_argument("--only", nargs="*", default=None)
    ex.add_argument("--workers", type=int, default=NUM_WORKERS)
    sub.add_parser("smoke", help="extract data/slides/tumor_108.tif without downloading")
    qt = sub.add_parser("qc-tissue", help="Dice against the official CAMELYON16 masks, plus a contact sheet")
    qt.add_argument("--only", nargs="*", default=None)
    qa = sub.add_parser("qc-augment", help="gallery: raw, Macenko and HED views for one slide")
    qa.add_argument("slide_id", nargs="?", default="tumor_108")
    return ap


def _logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


def _encoders():
    from .encoders import PhikonV2, ResNet50Trunc
    return {"phikon": PhikonV2(), "resnet50": ResNet50Trunc()}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = project_paths()

    if args.cmd == "metadata":
        from .bucket import fetch_metadata
        from .manifest import build_and_write
        fetch_metadata(paths.meta)
        problems = build_and_write(paths)
        print("\n".join(problems) if problems else "counts OK")
        return 1 if problems else 0

    if args.cmd == "extract":
        from .extract import extract_slide
        from .manifest import read_records
        from .runner import pilot_ids, plan_jobs, run_jobs
        records = read_records(paths.manifest)
        only = pilot_ids(records) if args.pilot else (set(args.only) if args.only else None)
        jobs = plan_jobs(records, paths, args.set, only)
        encoders = _encoders()

        def run_one(job):
            return extract_slide(job.local_path, job.slide_id, job.out_path, encoders,
                                 dataclasses.replace(job.options, num_workers=args.workers),
                                 extra_attrs={"md5": job.md5})
        log = _logger(paths.logs / f"extract-{args.set}.log")
        summary = run_jobs(jobs, run_one, paths.logs / f"failures-{args.set}.csv", log=log, keep_ids=KEEP)
        return 0 if summary.failed == 0 else 1

    if args.cmd == "smoke":
        from .extract import ExtractOptions, extract_slide
        out = paths.features / "smoke" / "tumor_108.h5"
        out.unlink(missing_ok=True)
        stats = extract_slide(paths.slides / "tumor_108.tif", "tumor_108", out, _encoders(),
                              ExtractOptions(with_views=True, keep_jpeg=True),
                              extra_attrs={"md5": "115fc4481e0519fff513f34d975d4397"})
        print(json.dumps(stats, indent=1))
        return 0

    if args.cmd == "qc-tissue":
        from .bucket import download_small
        from .qc import contact_sheet, official_mask_key, tissue_dice
        from .store import is_complete
        h5s = sorted(p for p in (paths.features / "c16").glob("*.h5") if is_complete(p))
        if args.only:
            h5s = [p for p in h5s if p.stem in set(args.only)]
        rows = []
        for p in h5s:
            official = paths.qc / "official_masks" / f"{p.stem}_tissue.tif"
            try:
                if not official.exists():
                    download_small(official_mask_key(p.stem), official)
            except urllib.error.HTTPError as e:
                print(f"{p.stem}: no official mask ({e.code}), skipped")
                continue
            rows.append((p.stem, tissue_dice(p, official)))
        (paths.qc / "tissue_dice.csv").parent.mkdir(parents=True, exist_ok=True)
        with open(paths.qc / "tissue_dice.csv", "w") as f:
            f.write("slide_id,dice\n" + "".join(f"{s},{d:.4f}\n" for s, d in rows))
        sheet = contact_sheet(h5s, paths.qc / "contact_sheet_c16.png")
        if rows:
            d = [x for _, x in rows]
            print(f"{len(d)} slides: median Dice {statistics.median(d):.3f}, min {min(d):.3f} "
                  f"({min(rows, key=lambda r: r[1])[0]})")
        print(f"contact sheet: {sheet}")
        return 0

    if args.cmd == "qc-augment":
        from .qc import augmentation_sheet
        out = augmentation_sheet(paths.slides / f"{args.slide_id}.tif", args.slide_id,
                                 paths.qc / f"augment_{args.slide_id}.png")
        print(out)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Run the whole offline suite**

Run: `uv run pytest -m "not model and not network" -v && uv run ruff check .`
Expected: 70 passed, 4 deselected (the model and network tests), and ruff clean.

- [ ] **Step 7: Commit**

```bash
git add src/camelyon_mil/runner.py src/camelyon_mil/cli.py tests/test_runner.py tests/test_cli.py
git commit -m "feat(runner,cli): resumable batch extraction and the cm command" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 14: Pilot on real data, and the go/no-go for the full run

This task runs real downloads, so it needs the laptop on the router's Wi-Fi ("You're a Wifi Harry"). Via the repeater the line gives ~1 MB/s; on the router it gives ~25 MB/s.

**Files:**
- Create: `docs/pilot-report.md`

- [ ] **Step 1: Metadata and manifest**

Run: `uv run cm metadata`
Expected: `counts OK`. If it lists problems, stop and report them; never edit the expected counts.

- [ ] **Step 2: Full test suite, including the real slide, the models and the network test**

Run: `uv run pytest -v`
Expected: all pass (the first run downloads the model weights).

- [ ] **Step 3: Smoke run on `tumor_108`, which needs no download**

Run: `uv run cm smoke`
Expected: JSON with `n_tiles` around 10,600, `tiles_per_s` for everything combined (Phikon-v2 raw, ResNet-50, Macenko, 4 HED views and JPEG), and `timings` per stage. `phikon_raw` seconds give the real Phikon-v2 speed. The spec expects ~204 tiles/s from the random-weight benchmark; if it is below ~150, raise it with the owner before the pilot. `macenko_estimate` plus `macenko` minus `phikon_raw` give the Macenko overhead, and `read_wait` shows whether the readers keep up. Note all of these for the report.

- [ ] **Step 4: Augmentation gallery for the owner**

Run: `uv run cm qc-augment tumor_108 && open data/qc/augment_tumor_108.png`
Expected: a 6 × 6 grid. Macenko should look like normal H&E. The HED views should look like plausible stain variation from a different lab, not psychedelic colours. Ask the owner to look at it.

- [ ] **Step 5: Pilot extraction of 20 slides**

Run: `caffeinate -i uv run cm extract --set c16 --pilot`
Expected: 20 slides done, 0 failed (the log is in `data/logs/extract-c16.log`). Expect roughly 1–2 hours on the router's Wi-Fi.

- [ ] **Step 6: Tissue check on the pilot**

Run: `uv run cm qc-tissue && open data/qc/contact_sheet_c16.png`
Expected: a median Dice against the official masks of ≥ 0.85, and a contact sheet without obvious misses (pen marks, edges). The 0.85 is a sanity bar, not a pre-registered endpoint. Report the worst slide.

- [ ] **Step 7: Write `docs/pilot-report.md`** with the measured numbers:
- tiles per slide (mean, by normal / tumour / test)
- seconds per slide by type
- throughput of the smoke run
- extrapolated hours for all 399 CAMELYON16 slides and all 500 CAMELYON17 slides: per-slide time by type × count, with C17 scaled by its bytes per slide relative to C16
- disk use per slide and in total, against the free space (`df -h ~`; 952 GB were free on 2026-12-19)
- the stage timings of the smoke run, and the real Phikon-v2 speed against the benchmark
- Dice (median, min)
- any Macenko estimation errors
- the outcome of the HED-definition check from `docs/notes/hed-augmentation.md`
- anything surprising

Then commit:

```bash
git add docs/pilot-report.md
git commit -m "docs: pilot report for the extraction run" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 8: STOP for the owner's go/no-go.** Present the pilot report, the augmentation gallery and the contact sheet. Do not start the full run without an explicit "go". On "go":

```bash
mkdir -p data/logs && nohup caffeinate -i uv run cm extract --set c16 > data/logs/extract-c16.out 2>&1 &
```

The run resumes after any interruption: run the same command again, and complete slides are skipped. Check `data/logs/failures-c16.csv` when it ends. CAMELYON17 (`cm extract --set c17`) starts later, during Plan 3 (spec §9, evening 3), and needs its own go from the owner.

---

## Addendum: Task 15 — sparse range fetch (owner decision 2026-12-19)

After the failed pilot (the network in the neighbour's flat gives 2–6 MB/s with drops), the owner adopted spec decision 8's named fallback. `cm extract` now fetches only the bytes extraction reads, by default (`--fetch range`); `--fetch whole` keeps the MD5-checked whole downloads.
- `sparse.fetch_sparse` fetches the TIFF metadata, the tissue-mask level and every coarser level whole, and the extraction-level tiles that the region reads touch. It then completes every tile the metadata blocks cut into, so each tile is complete or entirely absent. It writes the bytes at their original offsets into a sparse local file of the full size, so OpenSlide decodes the same tiles as from the whole file. The layout code is in `tifflayout.py`.
- The planning is shared with extraction: `extract.plan_slide`, `tissue.mask_level` and `RegionTiles.level_boxes`.
- Integrity: TLS, 206 with a checked `Content-Range` and exact length per range, `If-Match` on the ETag, and every used tile JPEG-decoded (an absent tile cannot be). The published MD5 is no longer checked, so each feature file records `fetch`, `md5_verified`, `bytes_fetched`, `fetch_fraction` and `etag`.
- tumor_108, with the Otsu tissue mask: 14.2 % of the file (305 MB in 279 requests, 12 of them completing cut tiles). All 333 regions are bit-identical to the whole file, and the mask and Macenko estimate are identical. With CLAM's mask (Task 16): 19.1 % (410 MB in 175 requests), again 12 cut tiles completed.
- `cm extract` holds a lock per set (`data/logs/extract-<set>.lock`, with its PID): a second run of the same set exits with code 2, because two runs would fetch into the same `.part` files.
- The runner fetches kept slides (tumor_108) whole and passes each job's `region_tiles` and `allow_upsampling` to the fetch.
- A layout the fetch does not handle (tifffile or OpenSlide cannot read or plan it, another vendor, an unmappable level) falls back to the whole file, MD5-checked.
- Details, the integrity argument and the measurements: `docs/notes/range-reads.md`.

---

## Addendum: Task 16 — tissue mask = CLAM's saturation threshold, plus a tumour-coverage QC (pilot finding 2026-12-20)

Adopted by the owner on 2026-12-20; the pilot was re-extracted and confirmed (47 of 47 lesions touched by kept
tiles); the full CAMELYON16 run found 2,171 lesions and 0 missed, 3 of them wholly inside an exclusion (the
challenge's reference masks disagree on these; counted as tumour) and touched by kept tiles (`docs/pilot-report.md`).
Details and numbers: `docs/notes/tissue-mask.md`.
- **Why.** The pilot's mask (saturation above max(Otsu, 0.05)) gave a median Dice of 0.576: precision ~1.0, recall
  0.41. On tumor_004, 6 of 7 annotated lesions (pale infiltrating tumour, below the Otsu threshold of 0.139 that
  the dark node sets) lay outside every kept tile; 51 % of its tumour area was in tiles.
- **The mask** (`tissue.tissue_mask`): CLAM's threshold step with its defaults (Lu et al. 2021, `sthresh=8`,
  `mthresh=7`): the HSV saturation median-filtered over 7 px, above 8/255, then holes filled and specks under 64 px
  removed as before. `config.SAT_THRESHOLD`, `config.MEDIAN_PX`, `config.MIN_OBJECT_PX`, and the name built from
  every parameter, `config.MASK_METHOD = "clam_sat8_med7_min64_fill_16um"`. On the pilot thumbnails
  (`docs/notes/mask_variants.py`): 0 of 47 lesions missed, 1.63× the tiles; tumor_108 27,839 tiles (was 10,557).
- **No mixing.** `extract_slide` writes `mask_method` and `mask_fraction` (the runner warns above 0.6). `run_jobs`
  counts a file as done only if it records the current method (`runner.is_done`); before fetching, it moves each
  file of its jobs made otherwise (the 20 pilot files record none) to `features/superseded/<set>/`, then extracts
  the slide again. `cm qc-tissue` and `cm qc-tumour` skip files made otherwise, with a warning (`--any-mask`
  includes them). A sparse copy's sidecar records the mask it was planned with.
- **Task 14 Step 6's criterion is replaced.** Median Dice ≥ 0.85 was miscalibrated: the official masks count very
  pale fat, and no saturation threshold reaches 0.85. The criterion is now: every annotated lesion of the
  CAMELYON16 train tumour slides is touched by a kept tile (`cm qc-tumour`, 0 missed). Dice, precision and recall
  (`cm qc-tissue`) are reported descriptively.
- **`cm qc-tumour`** reads only `tumor_NNN` annotations (`qc.annotation_key`, `qc.read_annotation` refuse any
  other ID): the test annotations would reveal the test labels. Table: `data/qc/tumour_coverage.csv`.
- The change was made before any model training and before the SAP, on QC data only.
