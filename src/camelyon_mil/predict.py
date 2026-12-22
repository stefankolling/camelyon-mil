"""The frozen predictions (SAP §6.6, §5.6): every scored slide of every set and stage, written once, before any label
is opened. The file holds no label; the commands print counts only.

Rows: c16-test unadapted; c17-held and c17-adapt at the stages unadapted, recalibrated and fine-tuned. A slide
without a feature file is a technical failure (§5.6): no row, and the count is logged. An excluded patient's slides
get no row. Feature files are read one slide at a time."""
from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import torch

from . import manifest, mil, store
from .adapt import read_split
from .config import Paths
from .features import feature_files

HEADER = ["slide_id", "set", "stage", "logit", "prob", "fold_logits"]
ROLE_SET = {"held-out": "c17-held", "adaptation": "c17-adapt"}


def _fold_logits(models, h: torch.Tensor) -> list[float]:
    with torch.no_grad():
        return [float(m.eval()(h)[0]) for m in models]


def predict_arm(paths: Paths, arm: mil.Arm, device, log: Callable[[str], None] = print) -> Path:
    """Write runs/predictions/<arm>.csv: slide_id,set,stage,logit,prob,fold_logits, sorted by set, stage, slide_id.
    logit and prob are repr(float) at full float64 precision; fold_logits is the 5 fold logits joined by ";". The
    recalibrated stage is sigmoid(a + b logit) with runs/<arm>/recal.json, the fine-tuned stage uses the ft_fold*.pt
    ensemble and ft_recal.json. Returns the path."""
    run = paths.runs / arm.name
    models = mil.load_fold_models(paths, arm.name)
    ft_models = mil.load_fold_models(paths, arm.name, prefix="ft_fold")
    if not models or not ft_models:
        raise FileNotFoundError(f"{run}: fold*.pt and ft_fold*.pt are needed; run `cm train` and `cm adapt` first")
    for name in ("recal.json", "ft_recal.json"):
        if not (run / name).exists():
            raise FileNotFoundError(f"{run / name} is missing; run `cm adapt` first")
    recal = json.loads((run / "recal.json").read_text())
    ft_recal = json.loads((run / "ft_recal.json").read_text())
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
    files = {"c16": feature_files(paths, "c16"), "c17": feature_files(paths, "c17")}
    rows: list[list[str]] = []

    def add(sid, s, stage, logit, a_b, folds):
        prob = mil.prob_from_logit(logit if a_b is None else a_b[0] + a_b[1] * logit)
        rows.append([sid, s, stage, repr(float(logit)), repr(prob), ";".join(repr(float(x)) for x in folds)])

    for s, ids in sorted(wanted.items()):
        dataset = "c16" if s == "c16-test" else "c17"
        failures = 0
        for sid in sorted(ids):
            if sid not in files[dataset]:
                failures += 1
                continue
            h = torch.from_numpy(store.read_features(files[dataset][sid], arm.infer_feature)).float()
            folds = _fold_logits(models, h)
            logit = float(mil.ensemble_logit(models, h))
            add(sid, s, "unadapted", logit, None, folds)
            if dataset == "c17":
                add(sid, s, "recalibrated", logit, (recal["a"], recal["b"]), folds)
                ft_folds = _fold_logits(ft_models, h)
                add(sid, s, "fine-tuned", float(mil.ensemble_logit(ft_models, h)), (ft_recal["a"], ft_recal["b"]),
                    ft_folds)
            del h
        log(f"{arm.name} {s}: {len(ids) - failures} slides scored, {failures} technical failure"
            f"{'' if failures == 1 else 's'} (no feature file)")
    rows.sort(key=lambda r: (r[1], r[2], r[0]))
    out = paths.runs / "predictions" / f"{arm.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    tmp.replace(out)
    return out
