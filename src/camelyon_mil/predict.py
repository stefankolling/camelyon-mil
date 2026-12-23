"""The frozen predictions (SAP §6.6, §5.6): every scored slide of every set and stage, written once, before any label
is opened. The file holds no label; the commands print counts only.

Rows: c16-test unadapted; c17-held and c17-adapt at the stages unadapted, recalibrated and fine-tuned. A slide
without a feature file is a technical failure (§5.6) only if the extraction recorded it as failed
(data/logs/failures-<set>.csv, at the download or the extract stage): it gets no row and is counted by stage. A
missing slide without that record is refused. An excluded patient's slides get no row. Arm A-mac scores a slide
whose Macenko estimate failed on its raw features (deviations entry 6), counted per set. Everything is computed on
the CPU (mil.slide_logits; deviations entry 9). Feature files are read one slide at a time.

Beside runs/predictions/<arm>.csv, runs/predictions/<arm>.json records per set the slides expected, scored and
failed (by stage) and the Macenko fallbacks: counts only."""
from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import torch

from . import features, manifest, mil
from .adapt import read_split
from .config import Paths

HEADER = ["slide_id", "set", "stage", "logit", "prob", "fold_logits"]
ROLE_SET = {"held-out": "c17-held", "adaptation": "c17-adapt"}
SET_DATASET = {"c16-test": "c16", "c17-held": "c17", "c17-adapt": "c17"}


def wanted_slides(paths: Paths) -> dict[str, list[str]]:
    """set → the sorted slide ids predict scores: the CAMELYON16 test slides, and the CAMELYON17 slides of the
    held-out and adaptation patients (docs/data/c17_split.csv; an excluded patient's slides are not scored)."""
    split = read_split(paths)
    records = manifest.read_records(paths.manifest)
    wanted: dict[str, list[str]] = {"c16-test": sorted(r.slide_id for r in records
                                                       if r.dataset == "c16" and r.subset == "test")}
    for r in records:
        if r.dataset != "c17":
            continue
        if r.patient_id not in split:
            raise ValueError(f"CAMELYON17 patient {r.patient_id} is not in the split")
        if (s := ROLE_SET.get(split[r.patient_id][1])) is not None:
            wanted.setdefault(s, []).append(r.slide_id)
    return {s: sorted(ids) for s, ids in sorted(wanted.items())}


def companion_path(paths: Paths, arm: str) -> Path:
    return paths.runs / "predictions" / f"{arm}.json"


def _write_atomic(path: Path, write: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        write(f)
    tmp.replace(path)


def predict_arm(paths: Paths, arm: mil.Arm, log: Callable[[str], None] = print) -> Path:
    """Write runs/predictions/<arm>.csv: slide_id,set,stage,logit,prob,fold_logits, sorted by set, stage, slide_id,
    and its companion runs/predictions/<arm>.json. logit and prob are repr(float) at full float64 precision;
    fold_logits is the 5 fold logits joined by ";". The recalibrated stage is sigmoid(a + b logit) with
    runs/<arm>/recal.json, the fine-tuned stage uses the ft_fold*.pt ensemble and ft_recal.json. On the CPU, whatever
    device the machine has. Raises FeatureSetError, before anything is scored, if a slide to be scored has no feature
    file and is not a recorded failure (features.scored_files). Returns the CSV's path."""
    run = paths.runs / arm.name
    for name in ("recal.json", "ft_recal.json"):
        if not (run / name).exists():
            raise FileNotFoundError(f"{run / name} is missing; run `cm adapt` first")
    wanted = wanted_slides(paths)
    scored = {s: features.scored_files(paths, SET_DATASET[s], ids, s) for s, ids in wanted.items()}
    models = mil.load_fold_models(paths, arm.name)
    ft_models = mil.load_fold_models(paths, arm.name, prefix="ft_fold")
    if not models or not ft_models:
        raise FileNotFoundError(f"{run}: fold*.pt and ft_fold*.pt are needed; run `cm train` and `cm adapt` first")
    recal = json.loads((run / "recal.json").read_text())
    ft_recal = json.loads((run / "ft_recal.json").read_text())
    rows: list[list[str]] = []
    summary: dict[str, dict] = {}

    def add(sid, s, stage, logit, a_b, folds):
        prob = mil.prob_from_logit(logit if a_b is None else a_b[0] + a_b[1] * logit)
        rows.append([sid, s, stage, repr(float(logit)), repr(prob), ";".join(repr(float(x)) for x in folds)])

    for s, (files, failed) in scored.items():
        fallback = 0
        for sid, path in files.items():
            x, fb = mil.infer_features(arm, path)
            fallback += fb
            h = torch.from_numpy(x)
            logit, folds = mil.slide_logits(models, h)
            add(sid, s, "unadapted", logit, None, folds)
            if s != "c16-test":
                add(sid, s, "recalibrated", logit, (recal["a"], recal["b"]), folds)
                ft_logit, ft_folds = mil.slide_logits(ft_models, h)
                add(sid, s, "fine-tuned", ft_logit, (ft_recal["a"], ft_recal["b"]), ft_folds)
            del h, x
        summary[s] = {"slides": len(wanted[s]), "scored": len(files), "failed": len(failed),
                      "failed_by_stage": features.stage_counts(failed), "macenko_fallback": fallback}
        by_stage = ", ".join(f"{st} {n}" for st, n in summary[s]["failed_by_stage"].items())
        log(f"{arm.name} {s}: {len(files)} slides scored, {len(failed)} technical failure"
            f"{'' if len(failed) == 1 else 's'} recorded by the extraction ({by_stage})"
            + (f", {fallback} scored on raw features after a failed Macenko estimate" if fallback else ""))
    rows.sort(key=lambda r: (r[1], r[2], r[0]))
    out = paths.runs / "predictions" / f"{arm.name}.csv"

    def write_csv(f):
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)

    _write_atomic(out, write_csv)
    companion = {"arm": arm.name, "device": "cpu", "torch": torch.__version__, "sets": summary}
    _write_atomic(companion_path(paths, arm.name), lambda f: f.write(json.dumps(companion, indent=2)))
    return out
