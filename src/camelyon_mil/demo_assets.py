"""`cm demo-assets`: release/space/, a folder ready to become a Hugging Face Space (built locally, never uploaded).

The Space is static: demo/index.html browses the test slides in the browser and reads assets/index.csv,
assets/hypotheses.json and model-m/config.json. The folder also holds the Gradio app (demo/app.py, demo/core.py and
the requirements), which runs locally and adds the scoring of an uploaded region. It holds the Space card,
model-m/ (a copy of the release folder `cm package` built) and assets/: index.csv, summary.json (the slide count and
the technical failures left out), hypotheses.json (H1 and H2 as runs/results/results.json reports them) and,
per scored CAMELYON16 test slide, the thumbnail, the contribution map and the gallery of runs/explain/, each at most
1024 px on the long side. The maps and galleries go as JPEG (quality 90) to keep the Space small; their PNG originals
stay in runs/explain/. A test slide without a prediction is a technical failure only if the predictions record it as
one (explain.technical_failures); it is left out and counted. Order of work: the stamp-2 gate, then the check that the
evaluation has run (runs/results/results.json), and only then the test labels, for the true class of each slide. The
assets hold CAMELYON16 test slides only (their ids match test_NNN); a training slide id never enters the index."""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import evaluate, package, store
from .config import Paths
from .explain import TEST_SET, explain_dir, technical_failures
from .features import feature_files

DEMO_DIR = Path(__file__).resolve().parents[2] / "demo"
SPACE_FILES = ("index.html", "app.py", "core.py", "requirements.txt", "README.md")
INDEX_COLUMNS = ["slide_id", "centre", "class", "prob", "triage", "thumbnail", "map", "gallery"]
THUMB_MAX_PX = 1024
JPEG_QUALITY = 90
JPEG_CLEARLY_SMALLER = 0.5        # a JPEG thumbnail is used only if it is under half the size of the PNG
SUMMARY = "summary.json"
HYPOTHESES = "hypotheses.json"
HYPOTHESIS_KEYS = ("hypothesis", "label", "anchor", "status", "met", "n", "n_pos", "n_neg", "n_patients", "centres",
                   "rule")
_TEST_ID = re.compile(r"test_\d{3}")


def space_dir(paths: Paths) -> Path:
    return paths.root / "release" / "space"


def _fit(img: Image.Image) -> Image.Image:
    """RGB, at most THUMB_MAX_PX on the long side (never enlarged), the aspect kept."""
    img = img.convert("RGB")
    if max(img.size) > THUMB_MAX_PX:
        k = THUMB_MAX_PX / max(img.size)
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.Resampling.LANCZOS)
    return img


def write_jpeg(src: Path, stem: Path) -> Path:
    """An image of runs/explain/ (a map or a gallery) as <stem>.jpg, quality JPEG_QUALITY, at most THUMB_MAX_PX on the
    long side. Returns the file."""
    with Image.open(src) as im:
        img = _fit(im)
    out = stem.with_suffix(".jpg")
    img.save(out, "JPEG", quality=JPEG_QUALITY)
    return out


def write_thumbnail(img: Image.Image, stem: Path) -> Path:
    """The thumbnail at most THUMB_MAX_PX on its long side (never enlarged), as <stem>.png, or as <stem>.jpg (quality
    90) when that is clearly smaller. Returns the file."""
    img = _fit(img)
    png, jpg = io.BytesIO(), io.BytesIO()
    img.save(png, "PNG", optimize=True)
    img.save(jpg, "JPEG", quality=JPEG_QUALITY)
    use_jpg = jpg.tell() < JPEG_CLEARLY_SMALLER * png.tell()
    out = stem.with_suffix(".jpg" if use_jpg else ".png")
    out.write_bytes((jpg if use_jpg else png).getvalue())
    return out


def _predictions(paths: Paths) -> dict[str, float]:
    """slide_id -> probability of model M, CAMELYON16 test, unadapted (the stage the thresholds were set for)."""
    with open(paths.runs / "predictions" / "M.csv", newline="") as f:
        return {r["slide_id"]: float(r["prob"]) for r in sorted(csv.DictReader(f), key=lambda r: r["slide_id"])
                if r["set"] == TEST_SET and r["stage"] == "unadapted"}


def hypotheses(results: dict) -> dict:
    """H1 and H2 for the page, as results.json reports them: the decision fields and the AUC estimate (point, lo,
    hi). A key results.json lacks is left out, never filled in."""
    out = {}
    for h in ("h1", "h2"):
        if h in results:
            src = results[h]
            out[h] = {k: src[k] for k in HYPOTHESIS_KEYS if k in src}
            if isinstance(src.get("auc"), dict):
                out[h]["auc"] = {k: src["auc"][k] for k in ("point", "lo", "hi") if k in src["auc"]}
    return out


def build(paths: Paths, release: Path, tmp: Path) -> dict:
    """Fill tmp (an empty folder); returns the summary written to assets/summary.json: {"slides", "technical_failures"
    (the test slides left out, sorted)}. The gate has passed."""
    prob = _predictions(paths)
    if bad := [s for s in prob if not _TEST_ID.fullmatch(s)]:
        raise ValueError(f"predictions for {len(bad)} slide(s) that are not CAMELYON16 test slides; the demo shows "
                         "test slides only")
    labels = evaluate.read_c16_test_labels(paths)
    failed = technical_failures(paths, labels, prob)
    files = feature_files(paths, "c16", prob)
    base = explain_dir(paths)
    missing = [str(p.relative_to(paths.root)) for sid in prob for p in
               (base / "maps" / f"{sid}.png", base / "galleries" / f"{sid}.png") if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"run `cm explain-maps` first; missing {len(missing)} file(s), e.g. {missing[0]}")
    threshold = float(json.loads((release / "config.json").read_text())["thresholds"]["triage"])
    for name in SPACE_FILES:
        shutil.copyfile(DEMO_DIR / name, tmp / name)
    shutil.copytree(release, tmp / "model-m")
    assets = tmp / "assets"
    for d in ("thumbnails", "maps", "galleries"):
        (assets / d).mkdir(parents=True)
    rows = []
    for sid, p in prob.items():
        thumb, _ = store.read_mask_and_thumbnail(files[sid])
        t = write_thumbnail(Image.fromarray(np.asarray(thumb)), assets / "thumbnails" / sid)
        m = write_jpeg(base / "maps" / f"{sid}.png", assets / "maps" / sid)
        g = write_jpeg(base / "galleries" / f"{sid}.png", assets / "galleries" / sid)
        _, cls, centre = labels[sid]
        rows.append([sid, centre, cls, repr(p), "flagged" if p >= threshold else "not flagged",
                     f"thumbnails/{t.name}", f"maps/{m.name}", f"galleries/{g.name}"])
    with open(assets / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(INDEX_COLUMNS)
        w.writerows(rows)
    summary = {"slides": len(rows), "technical_failures": failed}
    (assets / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n")
    results = json.loads((paths.runs / "results" / "results.json").read_text())
    (assets / HYPOTHESES).write_text(json.dumps(hypotheses(results), indent=2) + "\n")
    return summary


def run(paths: Paths, out: Path | None = None, release: Path | None = None) -> Path:
    """The gate, the evaluation check, then the folder, built beside `out` and moved into place only when complete,
    so a failure leaves an existing folder intact. Returns the folder."""
    evaluate.check_stamp2(paths)
    if not (paths.runs / "results" / "results.json").is_file():
        raise evaluate.EvaluationError("the evaluation has not run: runs/results/results.json is missing; run "
                                       "`cm evaluate` first")
    release = release or package.release_dir(paths)
    if not (release / "config.json").is_file():
        raise FileNotFoundError(f"{release}: no release; run `cm package` first")
    out = out or space_dir(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        build(paths, release, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = out.with_name(f".{out.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    return out
