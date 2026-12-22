"""Adaptation to CAMELYON17 (SAP §6.6, §7.4 (2)): pooled and per-hospital recalibration, and fine-tuning.

The adaptation set is the 125 slides of the 25 adaptation patients (docs/data/c17_split.csv). Everything here fits
on those slides alone; nothing reads a held-out slide or its label. A slide is positive when its stage is micro or
macro (ITC and negative are 0)."""
from __future__ import annotations

import copy
import csv
import json
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import gitinfo, mil, stats
from .config import FT_EPOCHS, FT_LR, MASTER_SEED, WEIGHT_DECAY, Paths
from .split import ADAPT_LABELS, SPLIT_CSV

SLIDES_PER_PATIENT = 5
POSITIVE_SLIDE_STAGES = {"micro": 1, "macro": 1, "negative": 0, "itc": 0}


def read_split(paths: Paths) -> dict[str, tuple[int, str]]:
    """patient_id → (centre, role) from docs/data/c17_split.csv; role is adaptation, held-out or excluded."""
    with open(paths.docs_data / SPLIT_CSV, newline="") as f:
        return {r["patient_id"]: (int(r["center"]), r["role"]) for r in csv.DictReader(f)}


def read_adaptation_labels(paths: Paths) -> list[dict]:
    """The adaptation slides {slide_id, patient_id, center, y}, in file order (SAP §6.6). Raises ValueError if a row's
    patient is not in the split or is not an adaptation patient, if a stage is unknown, or if an adaptation patient
    does not have exactly 5 slides in the file."""
    split = read_split(paths)
    with open(paths.meta / ADAPT_LABELS, newline="") as f:
        raw = list(csv.DictReader(f))
    rows, per_patient = [], dict.fromkeys((p for p, (_, role) in split.items() if role == "adaptation"), 0)
    for r in raw:
        p = r["patient_id"]
        if p not in split:
            raise ValueError(f"{ADAPT_LABELS}: patient {p} is not in the split")
        if split[p][1] != "adaptation":
            raise ValueError(f"{ADAPT_LABELS}: patient {p} is not an adaptation patient")
        if r["stage"] not in POSITIVE_SLIDE_STAGES:
            raise ValueError(f"{ADAPT_LABELS}: unknown slide stage {r['stage']!r}")
        per_patient[p] += 1
        rows.append({"slide_id": r["slide_id"], "patient_id": p, "center": int(r["center"]),
                     "y": POSITIVE_SLIDE_STAGES[r["stage"]]})
    if bad := sorted(p for p, n in per_patient.items() if n != SLIDES_PER_PATIENT):
        raise ValueError(f"{ADAPT_LABELS}: adaptation patients without {SLIDES_PER_PATIENT} slides: {bad}")
    return rows


def _probs(a: float, b: float, logits) -> np.ndarray:
    return np.array([mil.prob_from_logit(a + b * float(z)) for z in logits])


def recalibrate(logits, y) -> dict:
    """SAP §6.6 step 2: logistic recalibration of the ensemble logit on the adaptation slides, P(y=1) = sigmoid(a + b
    logit), and the triage and flagging thresholds re-derived on those recalibrated probabilities. A pooled fit that
    is separated or does not converge uses Firth's penalised fit instead (docs/data/deviations.csv, entry 1) and
    records "method": "firth" ("ml" otherwise); ValueError only if Firth's fit fails too."""
    logits, y = np.asarray(logits, float), np.asarray(y, int)
    fit, method = stats.fit_logistic(logits, y), "ml"
    if fit.separated or not fit.converged:
        fit, method = stats.fit_firth(logits, y), "firth"
        if not fit.converged:
            raise ValueError("the pooled recalibration is separated or not converged, and Firth's fit failed too; "
                             "stop and report (SAP §4.4)")
    p = _probs(fit.intercept, fit.slope, logits)
    return {"a": fit.intercept, "b": fit.slope, "method": method, "triage": stats.triage_threshold(y, p),
            "flagging": stats.flagging_threshold(y, p), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}


def recalibrate_per_hospital(logits, y, centres, pooled: dict) -> dict[int, dict]:
    """SAP §7.4 (2): one (a, b) per centre from its own adaptation slides; where the fit is separated or does not
    converge the pooled a, b are used and `fallback` is true. The thresholds stay the pooled ones."""
    logits, y, centres = np.asarray(logits, float), np.asarray(y, int), np.asarray(centres, int)
    out = {}
    for c in sorted(set(centres.tolist())):
        m = centres == c
        fit = stats.fit_logistic(logits[m], y[m])
        if fit.separated or not fit.converged:
            out[c] = {"a": pooled["a"], "b": pooled["b"], "fallback": True}
        else:
            out[c] = {"a": fit.intercept, "b": fit.slope, "fallback": False}
    return out


def fine_tune(models, arm: mil.Arm, bags: mil.Bags, ids: list[str], labels: dict[str, int], device,
              epochs: int = FT_EPOCHS, lr: float = FT_LR) -> list[mil.ABMIL]:
    """SAP §6.6 step 3: each fold model is copied and trained separately for exactly `epochs` epochs on the adaptation
    slides: Adam (lr, WEIGHT_DECAY), one slide per step, train mode, inference features, no augmentation, no early
    stopping. Fold k's slide order of an epoch is default_rng([MASTER_SEED, 100 + k, epoch]); the torch seed is
    MASTER_SEED * 1000 + 100 + k, set before the copy. Returns the tuned copies (CPU, eval mode); the inputs are
    unchanged."""
    out = []
    for k, model in enumerate(models):
        torch.manual_seed(MASTER_SEED * 1000 + 100 + k)
        m = copy.deepcopy(model).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        for epoch in range(epochs):
            rng = np.random.default_rng([MASTER_SEED, 100 + k, epoch])
            m.train()
            for j in rng.permutation(len(ids)):
                sid = ids[j]
                logit, _ = m(mil._to(bags.infer(arm, sid), device))
                loss = F.binary_cross_entropy_with_logits(logit, mil._label(labels[sid], device))
                opt.zero_grad()
                loss.backward()
                opt.step()
        out.append(m.to("cpu").eval())
    return out


def _ensemble_logits(models, arm: mil.Arm, bags: mil.Bags, ids: list[str]) -> np.ndarray:
    return np.array([float(mil.ensemble_logit(models, bags.infer(arm, sid))) for sid in ids])


def _write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2))


def adapt_arm(paths: Paths, arm: mil.Arm, bags: mil.Bags, device, log: Callable[[str], None] = print,
              epochs: int = FT_EPOCHS, lr: float = FT_LR) -> dict:
    """Adapt one arm on the 125 adaptation slides (`bags` holds their inference feature): writes
    runs/<arm>/recal.json (pooled recalibration of the unadapted ensemble), ft_fold{k}.pt (fold{k}.pt's format plus
    "fine_tuned": true), ft_recal.json (pooled recalibration of the fine-tuned ensemble) and recal_per_hospital.json
    ({"recalibrated": {centre: …}, "fine_tuned": {centre: …}}). Returns the two pooled results."""
    rows = read_adaptation_labels(paths)
    ids = [r["slide_id"] for r in rows]
    labels = {r["slide_id"]: r["y"] for r in rows}
    y = np.array([r["y"] for r in rows])
    centres = np.array([r["center"] for r in rows])
    out = paths.runs / arm.name
    models = mil.load_fold_models(paths, arm.name)
    if not models:
        raise FileNotFoundError(f"{out}: no fold*.pt; run `cm train` first")
    z = _ensemble_logits(models, arm, bags, ids)
    recal = recalibrate(z, y)
    tuned = fine_tune(models, arm, bags, ids, labels, device, epochs, lr)
    z_ft = _ensemble_logits(tuned, arm, bags, ids)
    ft_recal = recalibrate(z_ft, y)
    per_hospital = {"recalibrated": recalibrate_per_hospital(z, y, centres, recal),
                    "fine_tuned": recalibrate_per_hospital(z_ft, y, centres, ft_recal)}
    commit = gitinfo.git_head(paths.root)
    for stale in out.glob("ft_fold[0-9]*.pt"):      # a rerun with --force must not leave a fold of an older run
        stale.unlink()
    for k, m in enumerate(tuned):
        torch.save({"state_dict": {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}, "arm": arm.name,
                    "fold": k, "best_epoch": None, "epochs_run": epochs, "code_commit": commit,
                    "torch": torch.__version__, "seed": MASTER_SEED, "fine_tuned": True}, out / f"ft_fold{k}.pt")
    _write_json(out / "recal.json", recal)
    _write_json(out / "ft_recal.json", ft_recal)
    _write_json(out / "recal_per_hospital.json",
                {s: {str(c): v for c, v in d.items()} for s, d in per_hospital.items()})
    log(f"{arm.name}: adapted on {len(ids)} slides ({recal['n_pos']} positive, {recal['n_neg']} negative); "
        f"recalibration a {recal['a']:.3f}, b {recal['b']:.3f}, triage {recal['triage']:.4f}, "
        f"flagging {recal['flagging']:.4f}; fine-tuned a {ft_recal['a']:.3f}, b {ft_recal['b']:.3f}")
    return {"recalibrated": recal, "fine_tuned": ft_recal}
