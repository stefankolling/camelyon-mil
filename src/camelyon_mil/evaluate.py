"""The evaluation (SAP §3.6, §4, §7): the stamp-2 gate, the test labels and every analysis of the SAP, in one run.

The one reader of the sealed test labels; it opens them only after check_stamp2 passes (SAP §1, Stamps). The gate
checks that stamps/stamp2/ holds a manifest and its OpenTimestamps proof, that every file it lists still has its
hash, that it lists exactly the frozen files (frozen_files), that every arm has all of them, and that the evaluation
code (EVAL_CODE: every package module the evaluation runs) is the code of the stamp's commit: in the working tree, in
the modules actually running, byte for byte, and with no untracked module beside them. The analyses read the frozen
predictions and thresholds of runs/, never a model. Before stamp 2, check_frozen (`cm frozen-files`) proves that the
frozen files come from one chain: the thresholds from oof.csv, the recalibrations from the c17-adapt predictions,
and a spot re-score from the models (check_chain); it reads no test label.

Scores: the AUC ranks each stage's linear predictor, whose sigmoid is the probability in the predictions file (the
logit unadapted; a + b·logit recalibrated, with recal.json or ft_recal.json). That is the probability's ranking,
without float64's ties at 1.0. A threshold applies to the probability (p >= t is positive, §6.5), and so do the Brier
score and the calibration curve; the calibration intercept and slope are fitted on the linear predictor itself
(deviations entry 8). A patient's score is the highest of their scored nodes (§7.1).

Resampling (§4.1): one set of draws per analysis set, reused by every arm, stage and statistic, so every difference
is paired. C16-test: stratified by class, slides in slide_id order. C17-held: whole patients within each hospital,
over the scored slides in slide_id order; patient-level statistics draw the same patients (cluster_indices on the
patient arrays, same seed and strata). A subset (C17-H2, one hospital, one C16-test centre, micro or macro only)
keeps each draw's slides of that subset; a draw in which a statistic is undefined is left out and counted. The AUCs,
rates and calibration fits of all draws come at once from each draw's counts (equal to stats.auc, stats.sens_spec and
stats.calibration on the resampled arrays: tests/test_evaluate.py); the lowess curve calls stats on each restricted
draw; the hypotheses (H1, H2 and their sensitivity analyses) call stats.bootstrap itself."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import shutil
import subprocess
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from . import adapt, features, gitinfo, mil, predict, stamp, stats
from .adapt import read_split
from .config import (
    BOOT_SEED,
    FLAG_SPECIFICITY,
    H1_ANCHOR,
    H2_ALT_CENTRES,
    H2_ANCHOR,
    H2_CENTRES,
    LOWESS_FRAC,
    N_BOOT,
    N_FOLDS,
    TEST_116,
    TRIAGE_SENSITIVITY,
    UNDEFINED_FLAG_FRACTION,
    Paths,
)
from .manifest import C17_LABELS
from .predict import HEADER as PREDICTION_HEADER
from .split import ADAPT_LABELS, C17_SLIDE, NEGATIVE_STAGES, POSITIVE_STAGES, SLIDE_STAGES, patient_positive

STAMP2 = "stamp2"
SRC = "src/camelyon_mil"
# Every package module the evaluation runs: evaluate.py and its package imports, transitively (tests/test_evaluate.py
# checks it with ast); cli.py, __init__.py and Plan 4's explain and report stay out on purpose.
EVAL_MODULES = ("adapt", "config", "evaluate", "features", "gitinfo", "manifest", "mil", "predict", "split", "stamp",
                "stats", "store")
EVAL_CODE = tuple(f"{SRC}/{m}.py" for m in EVAL_MODULES)
ARM_FILES = ("thresholds.json", "recal.json", "ft_recal.json", "recal_per_hospital.json", "oof.csv")
C16_TEST_LABELS = "c16_test_labels.csv"
DEVIATIONS_CSV = "deviations.csv"
STARTED = "STARTED"                                            # runs/results/STARTED: a run got as far as the labels
MAIN = "M"                                                     # §6.1: the model of H1 and H2
STAGES = ("unadapted", "recalibrated", "fine-tuned")
SETS = ("c16-test", "c17-held", "c17-adapt")                   # c17-adapt is adaptation data, never evaluated
C16_CLASSES = {"negative": 0, "micro": 1, "macro": 1}
SLIDE_POSITIVE = frozenset({"micro", "macro"})                 # §7.1: ITC is negative
SLIDE_POSITIVE_ITC = frozenset({"itc", "micro", "macro"})      # §7.4 (1)
PER_HOSPITAL_KEY = {"recalibrated": "recalibrated", "fine-tuned": "fine_tuned"}   # recal_per_hospital.json
ARM_PAIRS = (("M", "A-raw"), ("A-mac", "A-raw"), ("A-mac", "M"), ("M", "B-mean"), ("A-raw", "B-r50"))   # §7.3 (6)
ADAPT_PAIRS = (("recalibrated", "unadapted"), ("fine-tuned", "unadapted"), ("fine-tuned", "recalibrated"))
ADAPT_STATS = ("auc", "sens_triage", "spec_triage", "intercept", "slope", "brier")            # §7.3 (5)
GRID = np.linspace(0.0, 1.0, 101)                              # the calibration curve's grid
TABLE_HEADER = ["analysis", "arm", "stage", "set", "level", "statistic", "point", "lo", "hi", "n_undefined",
                "flagged", "n", "n_pos", "n_neg"]


class EvaluationError(RuntimeError):
    """The evaluation refuses to run: the gate failed, or the frozen files or the labels are not as expected."""


# --- the frozen files and the gate --------------------------------------------------------------------------------

def frozen_files(paths: Paths) -> list[str]:
    """What stamp 2 freezes, repo-relative and sorted: runs/<arm>/{fold*.pt, ft_fold*.pt, thresholds.json, recal.json,
    ft_recal.json, recal_per_hospital.json, oof.csv} of every arm, as far as they exist, and runs/predictions/*.csv
    with their companions runs/predictions/*.json. uv.lock is not listed: the manifest's git commit fixes every
    tracked file."""
    files: list[Path] = []
    for arm in mil.ARMS:
        d = paths.runs / arm
        files += [*d.glob("fold*.pt"), *d.glob("ft_fold*.pt"), *(d / n for n in ARM_FILES if (d / n).is_file())]
    files += [*(paths.runs / "predictions").glob("*.csv"), *(paths.runs / "predictions").glob("*.json")]
    return sorted(p.relative_to(paths.root).as_posix() for p in files)


def missing_frozen(paths: Paths) -> list[str]:
    """What an arm lacks: fold0..4.pt, ft_fold0..4.pt, ARM_FILES and runs/predictions/<arm>.csv and .json; a fold
    file outside those N_FOLDS is reported too."""
    problems = []
    for arm in mil.ARMS:
        d = paths.runs / arm
        folds = [f"{pre}{k}.pt" for pre in ("fold", "ft_fold") for k in range(N_FOLDS)]
        problems += [f"runs/{arm}/{n}: missing" for n in [*folds, *ARM_FILES] if not (d / n).is_file()]
        problems += [f"runs/{arm}/{p.name}: not one of the {N_FOLDS} folds"
                     for p in sorted([*d.glob("fold*.pt"), *d.glob("ft_fold*.pt")]) if p.name not in folds]
        problems += [f"runs/predictions/{arm}.{ext}: missing" for ext in ("csv", "json")
                     if not (paths.runs / "predictions" / f"{arm}.{ext}").is_file()]
    return problems


def check_frozen(paths: Paths) -> list[str]:
    """Before stamp 2 (`cm frozen-files`): missing_frozen, then the predictions and thresholds as the evaluation
    reads them (load_frozen), then that the frozen files come from one chain (check_chain). Opens no test label. The
    messages name arms, files and rules, never a score."""
    if problems := missing_frozen(paths):
        return problems
    try:
        arms = load_frozen(paths)
    except EvaluationError as e:
        return [str(e)]
    return check_chain(paths, arms)


_GATED: set[str] = set()       # roots whose gate passed in this process: the label readers require it


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def _diffstat(root: Path, commit: str, *pathspec: str) -> str:
    return _git(root, "diff", "--no-ext-diff", "--no-textconv", "--stat", commit, "--", *pathspec).stdout.strip()


def _untracked(root: Path, *pathspec: str) -> list[str]:
    """Untracked files under pathspec (git status --porcelain -z --untracked-files=all; ignored files are not shown)."""
    out = _git(root, "status", "--porcelain", "-z", "--untracked-files=all", "--", *pathspec).stdout
    return sorted(e[3:] for e in out.split("\0") if e.startswith("?? "))


def running_file(rel: str) -> Path:
    """The file the running module of EVAL_CODE entry rel was loaded from (its __file__)."""
    return Path(importlib.import_module(f"camelyon_mil.{Path(rel).stem}").__file__)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


def _code_changes(root: Path, commit: str) -> tuple[list[str], str]:
    """How the evaluation code differs from the stamp's commit, as (names, record), by three checks: the root's
    working tree (git diff <commit> -- EVAL_CODE), the code actually running (each EVAL_CODE module's __file__, byte
    for byte, against its blob in the commit) and untracked *.py under src/camelyon_mil."""
    diff = _git(root, "diff", "--no-ext-diff", "--no-textconv", "--quiet", commit, "--", *EVAL_CODE)
    if diff.returncode not in (0, 1):
        raise EvaluationError(f"git diff against the stamp's commit {commit[:12]} failed: "
                              + " ".join(diff.stderr.split()))
    names: list[str] = []
    record: list[str] = []
    if diff.returncode == 1:
        names += _git(root, "diff", "--no-ext-diff", "--name-only", commit, "--", *EVAL_CODE).stdout.split()
        record.append(_diffstat(root, commit, *EVAL_CODE))
    for rel in EVAL_CODE:
        blob = subprocess.run(["git", "-C", str(root), "cat-file", "blob", f"{commit}:{rel}"], capture_output=True)
        if blob.returncode:
            raise EvaluationError(f"{rel} is not in the stamp's commit {commit[:12]}")
        path = running_file(rel)
        running = path.read_bytes()
        if running != blob.stdout:
            where = path.resolve()
            shown = where.relative_to(root.resolve()).as_posix() if where.is_relative_to(root.resolve()) else str(where)
            names.append(f"{rel} (the running module)")
            record.append(f"{rel}: the running module {shown} differs from the stamp's commit (sha256 "
                          f"{_sha(blob.stdout)} in the commit, {_sha(running)} running)")
    for rel in _untracked(root, SRC):
        if rel.endswith(".py"):
            names.append(f"{rel} (untracked)")
            record.append(f"{rel}: an untracked module")
    return names, "\n".join(record)


def check_stamp2(paths: Paths, allow_code_change: str | None = None) -> dict:
    """The stamp-2 gate (SAP §1, Stamps). Raises EvaluationError unless stamps/stamp2/MANIFEST.txt and its .ots
    exist, stamp.verify is clean, the manifest lists exactly frozen_files(paths), every arm has its files, and
    EVAL_CODE is in the manifest's git commit and unchanged since: in the working tree (git diff <commit> --
    EVAL_CODE), in the modules actually running (byte for byte) and with no untracked *.py under src/camelyon_mil.
    With allow_code_change="<reason>" a change is allowed and recorded. Returns {"stamp_commit", "stamp_created",
    "code_changed", "reason", "changes", "diffstat"}."""
    if allow_code_change is not None and not allow_code_change.strip():
        raise EvaluationError("--allow-code-change needs a reason")
    root = paths.root
    d = root / stamp.STAMPS / STAMP2
    manifest = d / "MANIFEST.txt"
    if not manifest.is_file():
        raise EvaluationError(f"no stamp 2: {stamp.STAMPS}/{STAMP2}/MANIFEST.txt is missing; run `cm stamp {STAMP2} "
                              "$(cm frozen-files)` first")
    if not manifest.with_name("MANIFEST.txt.ots").is_file():
        raise EvaluationError(f"{stamp.STAMPS}/{STAMP2}/MANIFEST.txt.ots is missing: stamp 2 has no OpenTimestamps "
                              "proof")
    if problems := stamp.verify(root, STAMP2):
        raise EvaluationError("stamp 2 does not match its files: " + "; ".join(problems))
    header, entries = stamp.parse_manifest(manifest.read_text())
    listed, frozen = sorted(rel for _, rel in entries), frozen_files(paths)
    if listed != frozen:
        parts = [f"not stamped: {r}" for r in sorted(set(frozen) - set(listed))]
        parts += [f"stamped but not a frozen file: {r}" for r in sorted(set(listed) - set(frozen))]
        raise EvaluationError("stamp 2 does not list exactly the frozen files: " + "; ".join(parts))
    if problems := missing_frozen(paths):
        raise EvaluationError("the frozen files are incomplete: " + "; ".join(problems))
    commit = header.get("git commit", "")
    if not commit:
        raise EvaluationError("stamp 2's manifest names no git commit")
    for rel in EVAL_CODE:
        if _git(root, "cat-file", "-e", f"{commit}:{rel}").returncode:
            raise EvaluationError(f"{rel} is not in the stamp's commit {commit[:12]}")
    names, record = _code_changes(root, commit)
    if names and allow_code_change is None:
        raise EvaluationError(f"the evaluation code changed since stamp 2's commit {commit[:12]} ({', '.join(names)});"
                              " restore it, or pass --allow-code-change REASON to record the change")
    _GATED.add(str(root.resolve()))
    return {"stamp_commit": commit, "stamp_created": header.get("created"), "code_changed": bool(names),
            "reason": allow_code_change, "changes": names, "diffstat": record}


def _require_gate(paths: Paths) -> None:
    if str(paths.root.resolve()) not in _GATED:
        raise EvaluationError("the test labels are opened only after check_stamp2 passes (SAP §1, Stamps)")


# --- the labels, behind the gate ----------------------------------------------------------------------------------

def read_c16_test_labels(paths: Paths) -> dict[str, tuple[int, str, int]]:
    """slide_id → (y, class, centre) of the 129 CAMELYON16 test slides; class is negative, micro or macro, y is 1 for
    micro and macro. Only after check_stamp2 has passed for this root."""
    _require_gate(paths)
    out: dict[str, tuple[int, str, int]] = {}
    with open(paths.sealed / C16_TEST_LABELS, newline="") as f:
        for r in csv.DictReader(f):
            if r["class"] not in C16_CLASSES:
                raise EvaluationError(f"{C16_TEST_LABELS}: a class outside {sorted(C16_CLASSES)}")
            if r["slide_id"] in out:
                raise EvaluationError(f"{C16_TEST_LABELS}: a slide is listed twice")
            out[r["slide_id"]] = (C16_CLASSES[r["class"]], r["class"], int(r["center"]))
    return out


def read_c17_labels(paths: Paths) -> tuple[dict[str, str], dict[str, str]]:
    """(slide stage by slide_id, patient stage by patient_id) of every CAMELYON17 slide and patient: negative, itc,
    micro or macro; pN0, pN0(i+), pN1mi, pN1, pN2 or pN3. Only after check_stamp2 has passed for this root."""
    _require_gate(paths)
    slides: dict[str, str] = {}
    patients: dict[str, str] = {}
    with open(paths.sealed / C17_LABELS, newline="") as f:
        for r in csv.DictReader(f):
            level, key, st = r["level"], r["slide_id"], r["stage"]
            if level == "slide" and st in SLIDE_STAGES:
                target = slides
            elif level == "patient" and st in POSITIVE_STAGES | NEGATIVE_STAGES:
                target = patients
            else:
                raise EvaluationError(f"{C17_LABELS}: a row with an unknown level or stage")
            if key in target:
                raise EvaluationError(f"{C17_LABELS}: a {level} is listed twice")
            target[key] = st
    return slides, patients


# --- the frozen predictions and thresholds ------------------------------------------------------------------------

@dataclass
class ArmFiles:
    """One arm's frozen thresholds, recalibrations and predictions, as the evaluation reads them."""
    name: str
    thresholds: dict[str, tuple[float, float]]           # stage → (triage, flagging)
    methods: dict[str, str]                              # recalibrated / fine-tuned → "ml" | "firth"
    recal: dict[str, dict]                               # recalibrated / fine-tuned → recal.json / ft_recal.json
    per_hospital: dict[str, dict[int, dict]]             # recalibrated / fine-tuned → centre → {a, b, fallback}
    pred: dict[tuple[str, str], dict[str, tuple[float, float, float]]]   # (set, stage) → slide → (logit, eta, prob)
    fold_logits: dict[tuple[str, str], dict[str, str]]   # (set, stage) → slide → the fold_logits cell
    sets: dict[str, dict]                                # runs/predictions/<arm>.json: set → counts


def _read_json(path: Path, keys: Sequence[str], root: Path) -> dict:
    rel = path.relative_to(root).as_posix()
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise EvaluationError(f"{rel}: unreadable ({type(e).__name__})") from None
    if missing := [k for k in keys if k not in d]:
        raise EvaluationError(f"{rel}: no {', '.join(missing)}")
    return d


def _finite(x, what: str) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise EvaluationError(f"{what} is not finite")
    return v


def _load_arm(paths: Paths, arm: str) -> ArmFiles:
    d, root = paths.runs / arm, paths.root
    th = _read_json(d / "thresholds.json", ("triage", "flagging"), root)
    rc = {"recalibrated": _read_json(d / "recal.json", ("a", "b", "method", "triage", "flagging"), root),
          "fine-tuned": _read_json(d / "ft_recal.json", ("a", "b", "method", "triage", "flagging"), root)}
    ph_raw = _read_json(d / "recal_per_hospital.json", tuple(PER_HOSPITAL_KEY.values()), root)
    thresholds = {"unadapted": (_finite(th["triage"], f"runs/{arm}/thresholds.json triage"),
                                _finite(th["flagging"], f"runs/{arm}/thresholds.json flagging"))}
    for stage, r in rc.items():
        thresholds[stage] = (_finite(r["triage"], f"{arm} {stage} triage"),
                             _finite(r["flagging"], f"{arm} {stage} flagging"))
        for k in ("a", "b"):
            r[k] = _finite(r[k], f"{arm} {stage} {k}")
    per_hospital = {}
    for stage, key in PER_HOSPITAL_KEY.items():
        try:
            per_hospital[stage] = {int(c): {"a": float(v["a"]), "b": float(v["b"]), "fallback": bool(v["fallback"])}
                                   for c, v in ph_raw[key].items()}
        except (KeyError, TypeError, ValueError):
            raise EvaluationError(f"runs/{arm}/recal_per_hospital.json: {key} is not centre → {{a, b, fallback}}") \
                from None
    rel = f"runs/predictions/{arm}.csv"
    pred: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = {}
    fold_logits: dict[tuple[str, str], dict[str, str]] = {}
    with open(paths.runs / "predictions" / f"{arm}.csv", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != PREDICTION_HEADER:
            raise EvaluationError(f"{rel}: the columns are not {','.join(PREDICTION_HEADER)}")
        for r in reader:
            s, stage = r["set"], r["stage"]
            if s not in SETS or stage not in STAGES or (s == "c16-test" and stage != "unadapted"):
                raise EvaluationError(f"{rel}: a row of an unknown set or stage")
            try:
                logit, prob = float(r["logit"]), float(r["prob"])
            except ValueError:
                raise EvaluationError(f"{rel}: a logit or probability is not a number") from None
            if not (math.isfinite(logit) and 0.0 <= prob <= 1.0):
                raise EvaluationError(f"{rel}: a logit is not finite or a probability is outside [0, 1]")
            eta = logit if stage == "unadapted" else rc[stage]["a"] + rc[stage]["b"] * logit
            if abs(float(expit(eta)) - prob) > 1e-12:
                raise EvaluationError(f"{rel}: a {stage} probability is not the sigmoid of its "
                                      + ("logit" if stage == "unadapted" else "recalibrated logit, a + b logit"))
            slot = pred.setdefault((s, stage), {})
            if r["slide_id"] in slot:
                raise EvaluationError(f"{rel}: a slide is listed twice in one set and stage")
            slot[r["slide_id"]] = (logit, eta, prob)
            fold_logits.setdefault((s, stage), {})[r["slide_id"]] = r["fold_logits"]
    for s in ("c17-held", "c17-adapt"):
        if len({frozenset(pred.get((s, st), {})) for st in STAGES}) > 1:
            raise EvaluationError(f"{rel}: the {s} stages do not cover the same slides")
        un, rc_ = pred.get((s, "unadapted"), {}), pred.get((s, "recalibrated"), {})
        if any(rc_[sid][0] != un[sid][0] or fold_logits[(s, "recalibrated")][sid] != fold_logits[(s, "unadapted")][sid]
               for sid in un):
            raise EvaluationError(f"{rel}: a {s} recalibrated row's logit is not its unadapted logit")
    sets = _read_companion(paths, arm, pred)
    methods = {stage: str(r["method"]) for stage, r in rc.items()}
    return ArmFiles(arm, thresholds, methods, rc, per_hospital, pred, fold_logits, sets)


def _read_companion(paths: Paths, arm: str, pred) -> dict[str, dict]:
    """runs/predictions/<arm>.json's per-set counts, checked against the predictions: per set, the slides scored are
    the rows, the slides expected are those plus the recorded technical failures (by stage), and only an arm scored
    on Macenko features has a Macenko fallback."""
    rel = f"runs/predictions/{arm}.json"
    d = _read_json(paths.runs / "predictions" / f"{arm}.json", ("arm", "sets"), paths.root)
    if d["arm"] != arm or not isinstance(d["sets"], dict):
        raise EvaluationError(f"{rel}: not the companion of runs/predictions/{arm}.csv")
    sets = d["sets"]
    if unknown := set(sets) - set(SETS):
        raise EvaluationError(f"{rel}: unknown set(s) {sorted(unknown)}")
    for s in SETS:
        n_rows = len(pred.get((s, "unadapted"), {}))
        if s not in sets:
            if n_rows:
                raise EvaluationError(f"{rel}: no counts for {s}")
            continue
        c = sets[s]
        try:
            slides, scored, failed, fallback = (int(c[k]) for k in ("slides", "scored", "failed", "macenko_fallback"))
            by_stage = {st: int(c["failed_by_stage"][st]) for st in features.FAILURE_STAGES}
        except (KeyError, TypeError, ValueError):
            raise EvaluationError(f"{rel}: {s} lacks slides, scored, failed, failed_by_stage or macenko_fallback") \
                from None
        if scored != n_rows or slides != scored + failed or failed != sum(by_stage.values()) or set(
                c["failed_by_stage"]) != set(features.FAILURE_STAGES):
            raise EvaluationError(f"{rel}: the {s} counts are not the rows of runs/predictions/{arm}.csv and the "
                                  "recorded failures")
        if fallback < 0 or fallback > scored or (fallback and mil.ARMS[arm].infer_feature != mil.MACENKO_FEATURE):
            raise EvaluationError(f"{rel}: a Macenko fallback count that is impossible for arm {arm}")
    return sets


def load_frozen(paths: Paths) -> dict[str, ArmFiles]:
    """Every arm's frozen files (ArmFiles), checked: each probability is the sigmoid of its stage's linear
    predictor, and all arms scored the same slides in each set (one set of draws serves them all)."""
    arms = {a: _load_arm(paths, a) for a in mil.ARMS}
    for s in SETS:
        if len({frozenset(f.pred.get((s, "unadapted"), {})) for f in arms.values()}) > 1:
            raise EvaluationError(f"the arms' predictions do not cover the same {s} slides")
        if len({json.dumps({k: f.sets.get(s, {}).get(k) for k in ("slides", "failed_by_stage")}, sort_keys=True)
                for f in arms.values()}) > 1:
            raise EvaluationError(f"the arms' runs/predictions/*.json do not record the same {s} failures")
    return arms


# --- the frozen chain (check_frozen, before stamp 2) ---------------------------------------------------------------

def _rel(paths: Paths, path: Path) -> str:
    return path.relative_to(paths.root).as_posix()


def _check_thresholds(paths: Paths, arm: str, labels: dict[str, int]) -> None:
    """(a) thresholds.json is what train_arm derives from oof.csv and the CAMELYON16 training labels (§6.5): triage,
    flagging, the class counts and each fold's sensitivity and specificity, exactly."""
    d = paths.runs / arm
    rel_oof, rel_th = _rel(paths, d / "oof.csv"), _rel(paths, d / "thresholds.json")
    try:
        with open(d / "oof.csv", newline="") as f:
            oof = [(r["slide_id"], int(r["fold"]), float(r["logit"]), float(r["prob"])) for r in csv.DictReader(f)]
    except (OSError, KeyError, ValueError):
        raise EvaluationError(f"{rel_oof}: unreadable") from None
    ids = [r[0] for r in oof]
    if len(set(ids)) != len(ids) or set(ids) != set(labels):
        raise EvaluationError(f"{rel_oof}: not every CAMELYON16 training slide exactly once")
    if any(prob != mil.prob_from_logit(logit) for _, _, logit, prob in oof):
        raise EvaluationError(f"{rel_oof}: a probability is not the sigmoid of its logit")
    y = np.array([labels[r[0]] for r in oof])
    fold_of = np.array([r[1] for r in oof])
    p = np.array([r[3] for r in oof])
    triage = stats.triage_threshold(y, p)
    want = {"triage": triage, "flagging": stats.flagging_threshold(y, p), "n_pos": int((y == 1).sum()),
            "n_neg": int((y == 0).sum()),
            "per_fold": [{"fold": k, **dict(zip(("sensitivity", "specificity"),
                                                stats.sens_spec(y[fold_of == k], p[fold_of == k], triage),
                                                strict=True))} for k in range(N_FOLDS)]}
    th = _read_json(d / "thresholds.json", tuple(want), paths.root)
    if th.get("arm", arm) != arm:
        raise EvaluationError(f"{rel_th}: the thresholds of another arm")
    for key, value in want.items():
        if json.dumps(th[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise EvaluationError(f"{rel_th}: {key} is not what {rel_oof} and the CAMELYON16 training labels give "
                                  "(SAP §6.5)")


def _check_recalibration(paths: Paths, f: ArmFiles, rows: list[dict]) -> None:
    """(b) recal.json, ft_recal.json and recal_per_hospital.json are adapt's fits on the c17-adapt logits of the
    predictions (unadapted; fine-tuned) and the adaptation labels, on the same slides in the same order: a and b
    within 1e-9, the method, thresholds and counts exactly, the per-hospital fits within 1e-9."""
    d, arm = paths.runs / f.name, f.name
    scored = f.pred.get(("c17-adapt", "unadapted"), {})
    if stray := set(scored) - {r["slide_id"] for r in rows}:
        raise EvaluationError(f"runs/predictions/{arm}.csv: {len(stray)} c17-adapt row(s) of a slide that is not an "
                              "adaptation slide")
    used = [r for r in rows if r["slide_id"] in scored]
    y = np.array([r["y"] for r in used])
    centres = np.array([r["center"] for r in used])
    every = {r["center"] for r in rows}
    companion = f.sets.get("c17-adapt", {})
    for stage, name, ph_key in (("recalibrated", "recal.json", "recalibrated"),
                                ("fine-tuned", "ft_recal.json", "fine_tuned")):
        rel = _rel(paths, d / name)
        source = "unadapted" if stage == "recalibrated" else "fine-tuned"
        z = np.array([f.pred[("c17-adapt", source)][r["slide_id"]][0] for r in used])
        try:
            fit = adapt.recalibrate(z, y)
        except ValueError:
            raise EvaluationError(f"{rel}: refitting it on the predictions' c17-adapt logits fails") from None
        rec = f.recal[stage]
        if any(abs(fit[k] - rec[k]) > 1e-9 for k in ("a", "b")):
            raise EvaluationError(f"{rel}: a or b is not the fit to the c17-adapt logits of "
                                  f"runs/predictions/{arm}.csv and the adaptation labels (SAP §6.6)")
        if any(fit[k] != rec.get(k) for k in ("method", "triage", "flagging", "n_pos", "n_neg")):
            raise EvaluationError(f"{rel}: its method, thresholds or class counts are not those of the refit on the "
                                  f"c17-adapt logits of runs/predictions/{arm}.csv (SAP §6.6)")
        counts = {"n_used": len(used), "n_failed": len(rows) - len(used),
                  "failed_by_stage": companion.get("failed_by_stage"),
                  "macenko_fallback": companion.get("macenko_fallback")}
        if any(rec.get(k) != v for k, v in counts.items()) or companion.get("failed") != counts["n_failed"]:
            raise EvaluationError(f"{rel}: n_used, n_failed, failed_by_stage or macenko_fallback is not what "
                                  f"runs/predictions/{arm}.csv and .json record for c17-adapt (deviations 6, 7)")
        want = adapt.recalibrate_per_hospital(z, y, centres, fit, every)
        got = f.per_hospital[stage]
        if set(got) != set(want) or any(got[c]["fallback"] != want[c]["fallback"]
                                        or abs(got[c][k] - want[c][k]) > 1e-9 for c in want for k in ("a", "b")):
            raise EvaluationError(f"runs/{arm}/recal_per_hospital.json: {ph_key} is not the per-hospital refit on the "
                                  f"c17-adapt logits of runs/predictions/{arm}.csv (SAP §7.4, 2)")


def _check_rescore(paths: Paths, f: ArmFiles, files: dict[str, dict[str, Path]]) -> None:
    """(c) The first slide (by slide id) of each set, re-scored from the frozen models on the CPU (mil.slide_logits,
    the Macenko fallback respected), gives its rows of the predictions within 1e-9: fold*.pt the unadapted and
    recalibrated rows, ft_fold*.pt the fine-tuned ones."""
    arm, rel = f.name, f"runs/predictions/{f.name}.csv"
    try:
        ens = {"unadapted": mil.load_fold_models(paths, arm), "fine-tuned": mil.load_fold_models(paths, arm, "ft_fold")}
    except Exception as e:                          # any unreadable checkpoint breaks the chain
        raise EvaluationError(f"runs/{arm}/fold*.pt or ft_fold*.pt: unreadable ({type(e).__name__})") from None
    for s in SETS:
        ids = sorted(f.pred.get((s, "unadapted"), {}))
        if not ids:
            continue
        sid = ids[0]
        path = files[predict.SET_DATASET[s]].get(sid)
        if path is None:
            raise EvaluationError(f"{rel}: the first {s} slide has no feature file to re-score")
        x, _ = mil.infer_features(mil.ARMS[arm], path)
        for stage, models in ens.items():
            if stage == "fine-tuned" and s == "c16-test":
                continue
            logit, folds = mil.slide_logits(models, torch.from_numpy(x))
            row_logit = f.pred[(s, stage)][sid][0]
            try:
                row_folds = [float(v) for v in f.fold_logits[(s, stage)][sid].split(";")]
            except ValueError:
                row_folds = []
            if len(row_folds) != len(folds) or abs(logit - row_logit) > 1e-9 or any(
                    abs(a - b) > 1e-9 for a, b in zip(folds, row_folds, strict=True)):
                prefix = "fold" if stage == "unadapted" else "ft_fold"
                raise EvaluationError(f"runs/{arm}/{prefix}*.pt: re-scoring the first {s} slide on the CPU does not "
                                      f"give its {stage} row of {rel}")


def check_chain(paths: Paths, arms: dict[str, ArmFiles]) -> list[str]:
    """That the frozen files come from one chain (`cm frozen-files`, before stamp 2): per arm, (a) the thresholds
    from oof.csv, (b) the recalibrations from the c17-adapt predictions, (c) a spot re-score of each set's first slide
    from the frozen models (_check_thresholds, _check_recalibration, _check_rescore). The only labels read are the
    CAMELYON16 training labels (data/meta/manifest.csv) and the adaptation labels (data/meta), which train and adapt
    read; never a file of data/sealed/. Returns the problems, one per arm and check, naming the arm and the file,
    never a score."""
    for f in (paths.manifest, paths.meta / ADAPT_LABELS):
        if f.resolve().is_relative_to(paths.sealed.resolve()):
            return [f"{_rel(paths, f)} resolves into data/sealed/: the chain check reads no sealed file"]
    try:
        labels = mil.c16_train_labels(paths)
        rows = adapt.read_adaptation_labels(paths)
        files = {ds: features.feature_files(paths, ds) for ds in sorted(set(predict.SET_DATASET.values()))}
    except (OSError, ValueError, features.FeatureSetError) as e:
        return ["the frozen chain cannot be checked: " + " ".join(str(e).split())]
    problems = []
    for f in arms.values():
        for check, args in ((_check_thresholds, (paths, f.name, labels)), (_check_recalibration, (paths, f, rows)),
                            (_check_rescore, (paths, f, files))):
            try:
                check(*args)
            except (EvaluationError, features.FeatureSetError) as e:
                problems.append(str(e))
    return problems


# --- the statistics over draws ------------------------------------------------------------------------------------

def _counts(index_sets: Sequence[np.ndarray], n: int) -> np.ndarray:
    """(n_draws, n): how often each item is in each draw."""
    out = np.zeros((len(index_sets), n))
    for r, idx in enumerate(index_sets):
        out[r] = np.bincount(idx, minlength=n)
    return out


def _auc_draws(counts: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The AUC of every draw from its counts w: sum over positives i and negatives j of w_i w_j ([s_i > s_j] +
    [s_i = s_j] / 2), over (sum w_pos)(sum w_neg). It equals stats.auc on the resampled arrays; nan where a class is
    absent."""
    pos, neg = y == 1, y == 0
    sp, sn = s[pos], s[neg]
    pairs = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
    wp, wn = counts[:, pos], counts[:, neg]
    num = np.einsum("rj,rj->r", wp @ pairs, wn)
    den = wp.sum(1) * wn.sum(1)
    out = np.full(len(counts), math.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _rate_draws(counts: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """The share of hits in every draw (counts over the items that may hit); nan for an empty draw."""
    den = counts.sum(1)
    out = np.full(len(counts), math.nan)
    np.divide(counts @ hit.astype(float), den, out=out, where=den > 0)
    return out


def _summary(point: float, draws) -> dict:
    """stats.bootstrap's summary of given draws: the percentile interval of the defined draws, the number left out,
    and the flag (more than UNDEFINED_FLAG_FRACTION left out)."""
    draws = np.asarray(draws, dtype=float)
    defined = draws[~np.isnan(draws)]
    lo, hi = stats.percentile_ci(defined) if len(defined) else (math.nan, math.nan)
    n_undefined = int(len(draws) - len(defined))
    return {"point": float(point), "lo": lo, "hi": hi, "n_undefined": n_undefined,
            "flagged": bool(len(draws) and n_undefined / len(draws) > UNDEFINED_FLAG_FRACTION)}


def _boot(b: stats.BootResult) -> dict:
    return {"point": b.point, "lo": b.lo, "hi": b.hi, "n_undefined": b.n_undefined, "flagged": b.flagged}


def _restrict(index_sets: Sequence[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
    """Each draw kept to the items in mask, renumbered as positions within the subset (for stats.bootstrap on the
    subset's arrays)."""
    pos = np.full(len(mask), -1)
    pos[mask] = np.arange(int(mask.sum()))
    return [pos[idx[mask[idx]]] for idx in index_sets]


def _logistic_draws(counts: np.ndarray, x: np.ndarray, y: np.ndarray, slope: bool) -> tuple[np.ndarray, np.ndarray]:
    """stats.fit_logistic(x, y, slope=slope) on every draw at once, each draw as frequency weights (its counts): the
    same rules (nan if a class is absent; with a slope, nan if the draw's slides are separated; Newton-Raphson from 0,
    at most 100 steps, converged when a step's max-abs < 1e-10; a singular or non-finite step gives nan). Returns
    (intercepts, slopes); slopes are 1 for the offset model."""
    n_draws = len(counts)
    a = np.zeros(n_draws)
    b = np.zeros(n_draws) if slope else np.ones(n_draws)
    w_pos, w_neg = counts[:, y == 1], counts[:, y == 0]
    active = (w_pos.sum(1) > 0) & (w_neg.sum(1) > 0)
    if slope:
        xp, xn = x[y == 1], x[y == 0]
        neg_max = np.where(w_neg > 0, xn, -np.inf).max(1, initial=-np.inf)
        neg_min = np.where(w_neg > 0, xn, np.inf).min(1, initial=np.inf)
        pos_max = np.where(w_pos > 0, xp, -np.inf).max(1, initial=-np.inf)
        pos_min = np.where(w_pos > 0, xp, np.inf).min(1, initial=np.inf)
        active &= ~((neg_max <= pos_min) | (neg_min >= pos_max))
    converged = np.zeros(n_draws, bool)
    with np.errstate(all="ignore"):
        for _ in range(100):
            rows = np.flatnonzero(active)
            if not len(rows):
                break
            w = counts[rows]
            mu = 1 / (1 + np.exp(-(a[rows, None] + (b[rows, None] * x if slope else x))))
            r, h = w * (y - mu), w * (mu * (1 - mu))
            g0, h00 = r.sum(1), h.sum(1)
            if slope:
                g1, h01, h11 = r @ x, h @ x, h @ (x * x)
                det = h00 * h11 - h01 * h01
                s0, s1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
                bad = (det == 0) | ~np.isfinite(s0) | ~np.isfinite(s1)
            else:
                s0, s1 = g0 / h00, np.zeros(len(rows))
                bad = (h00 == 0) | ~np.isfinite(s0)
            active[rows[bad]] = False
            ok = rows[~bad]
            a[ok] += s0[~bad]
            if slope:
                b[ok] += s1[~bad]
            done = np.maximum(np.abs(s0[~bad]), np.abs(s1[~bad])) < 1e-10
            converged[ok[done]] = True
            active[ok[done]] = False
    a[~converged] = math.nan
    b[~converged] = math.nan
    return a, b


def _calibration_from_counts(counts: np.ndarray, y: np.ndarray, lp: np.ndarray, p: np.ndarray,
                             block: int = 2000) -> dict:
    """stats.calibration(y, lp, p) of every draw, from its counts: the intercept with the slope fixed at 1 and the
    slope fitted on the linear predictor lp (deviations entry 8), the Brier score of p; in blocks of draws to bound
    the memory."""
    lp = np.asarray(lp, dtype=float)
    out = {k: np.full(len(counts), math.nan) for k in ("intercept", "slope", "brier")}
    for i in range(0, len(counts), block):
        w = counts[i:i + block]
        out["intercept"][i:i + block] = _logistic_draws(w, lp, y, slope=False)[0]
        out["slope"][i:i + block] = _logistic_draws(w, lp, y, slope=True)[1]
        tot = w.sum(1)
        brier = np.full(len(w), math.nan)
        np.divide(w @ (p - y) ** 2, tot, out=brier, where=tot > 0)
        out["brier"][i:i + block] = brier
    return out


def _curve_draws(sels: Sequence[np.ndarray], y: np.ndarray, p: np.ndarray, n_curve: int) -> np.ndarray:
    """stats.lowess_curve on the first n_curve restricted draws: (n_curve, len(GRID)), nan outside each draw's range."""
    curves = np.full((n_curve, len(GRID)), math.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for r, s in enumerate(sels[:n_curve]):
            ps = p[s]
            if len(s) and ps.min() < ps.max():
                curves[r] = stats.lowess_curve(y[s], ps, GRID)
    return curves


def _roc(y: np.ndarray, s: np.ndarray, p: np.ndarray) -> list[tuple[float, float, float]]:
    """(fpr, tpr, threshold) of the ROC: one point per distinct score, from (0, 0) at threshold inf; the threshold is
    the probability at that score."""
    order = np.argsort(-s, kind="mergesort")
    ss, ys, ps = s[order], y[order], p[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tp = np.cumsum(ys)[last]
    fp = last + 1 - tp
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return [(0.0, 0.0, math.inf), *zip((fp / n_neg).tolist(), (tp / n_pos).tolist(), ps[last].tolist(), strict=True)]


def _saturated(eta: np.ndarray, p: np.ndarray) -> dict:
    """Slides whose probability is exactly 1.0 or 0.0 in float64: how many, and how many of them lie in such a group
    whose linear predictors differ (ties in the probability that the AUC on the linear predictor breaks)."""
    out = {"n": len(p), "prob_1": int((p == 1.0).sum()), "prob_0": int((p == 0.0).sum()), "ties_broken": 0}
    for v in (0.0, 1.0):
        k = p == v
        if len(np.unique(eta[k])) > 1:
            out["ties_broken"] += int(k.sum())
    return out


def _patient_max(values: np.ndarray, pidx: np.ndarray, n_patients: int) -> np.ndarray:
    out = np.full(n_patients, -np.inf)
    np.maximum.at(out, pidx, values)
    return out


# --- the analysis sets --------------------------------------------------------------------------------------------

@dataclass
class _Domain:
    """An analysis set's items (slides or patients) in sorted order, its draws and their counts."""
    ids: list[str]
    index_sets: Sequence[np.ndarray]
    counts: np.ndarray
    subsets: dict[str, np.ndarray] = field(default_factory=dict)        # set name → bool mask
    _sels: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def sels(self, name: str) -> list[np.ndarray]:
        """The draws kept to subset `name`, as indices into the domain."""
        if name not in self._sels:
            m = self.subsets[name]
            self._sels[name] = [idx[m[idx]] for idx in self.index_sets]
        return self._sels[name]


def _centre_sets(prefix: str, centres: np.ndarray) -> dict[str, np.ndarray]:
    return {f"{prefix}-centre{c}": centres == c for c in sorted(set(centres.tolist()))}


def _centres_name(centres: Sequence[int]) -> str:
    return "c17-held-centres" + "".join(str(c) for c in centres)


class _Out:
    """The results as a tree (analysis → arm → stage → set → statistic) and as flat table rows; keeps each
    statistic's draws for the paired differences."""

    def __init__(self):
        self.tree: dict = {}
        self.rows: dict[str, list[list]] = {}
        self.draws: dict[tuple, tuple[float, np.ndarray]] = {}

    def entry(self, analysis, arm, stage, set_, **info) -> dict:
        e = self.tree.setdefault(analysis, {}).setdefault(arm, {}).setdefault(stage, {}).setdefault(set_, {})
        e.update(info)
        return e

    def put(self, analysis, arm, stage, set_, level, stat, summary: dict, draws=None, table=None) -> None:
        e = self.entry(analysis, arm, stage, set_)
        e[stat] = summary
        if draws is not None:
            self.draws[(analysis, arm, stage, set_, stat)] = (summary["point"], np.asarray(draws, float))
        self.rows.setdefault(table or analysis, []).append(
            [analysis, arm, stage, set_, level, stat, summary["point"], summary["lo"], summary["hi"],
             summary["n_undefined"], summary["flagged"], e.get("n"), e.get("n_pos"), e.get("n_neg")])

    def put_draws(self, analysis, arm, stage, set_, level, stat, point, draws, table=None) -> None:
        self.put(analysis, arm, stage, set_, level, stat, _summary(point, draws), draws, table)


@dataclass
class _Data:
    c16: _Domain
    y16: np.ndarray
    cls16: np.ndarray
    centre16: np.ndarray
    c17: _Domain
    y17: np.ndarray
    y17_itc: np.ndarray
    stage17: np.ndarray
    centre17: np.ndarray
    patient17: np.ndarray
    pat: _Domain
    pidx17: np.ndarray
    ypat: np.ndarray
    ypat_itc: np.ndarray
    pcentre: np.ndarray
    scores16: dict[str, tuple[np.ndarray, np.ndarray]]                  # arm → (eta, prob)
    scores17: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]]   # (arm, stage) → (logit, eta, prob)


def _slide_stats(out: _Out, analysis: str, arm: str, stage: str, set_name: str, dom: _Domain, y, eta, p,
                 thr: tuple[float, float], size_cls=None, n_curve: int = 0, curve_rows=None, roc_rows=None) -> None:
    """§7.3 (1), (2), (4), (7) on one set: AUC, sensitivity and specificity at triage and flagging, calibration
    (intercept, slope, Brier) and, with size_cls, the sensitivity at triage among micro and among macro."""
    m = dom.subsets[set_name]
    w, yc, ec, pc = dom.counts[:, m], y[m], eta[m], p[m]
    pos, neg = yc == 1, yc == 0
    info = {"n": int(m.sum()), "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
    if size_cls is not None:
        info |= {f"n_{c}": int((size_cls[m] == c).sum()) for c in ("micro", "macro")}
    out.entry(analysis, arm, stage, set_name, **info)

    def put(stat, point, draws):
        out.put_draws(analysis, arm, stage, set_name, "slide", stat, point, draws)

    put("auc", stats.auc(yc, ec), _auc_draws(w, yc, ec))
    for name, t in zip(("triage", "flagging"), thr, strict=True):
        sens, spec = stats.sens_spec(yc, pc, t)
        put(f"sens_{name}", sens, _rate_draws(w[:, pos], pc[pos] >= t))
        put(f"spec_{name}", spec, _rate_draws(w[:, neg], pc[neg] < t))
    if size_cls is not None:
        for c in ("micro", "macro"):
            k = size_cls[m] == c
            put(f"sens_triage_{c}", stats.sens_spec(yc[k], pc[k], thr[0])[0], _rate_draws(w[:, k], pc[k] >= thr[0]))
    cal = _calibration_from_counts(w, yc, ec, pc)
    point = stats.calibration(yc, ec, pc)
    for k in ("intercept", "slope", "brier"):
        put(k, point[k], cal[k])
    if curve_rows is not None:
        curves = _curve_draws(dom.sels(set_name), y, p, n_curve)
        observed = stats.lowess_curve(yc, pc, GRID)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(curves, [2.5, 97.5], axis=0) if n_curve else (GRID * math.nan,) * 2
        undefined = np.isnan(curves).sum(0)
        for g, o, a, b, u in zip(GRID, observed, lo, hi, undefined, strict=True):
            curve_rows.append([arm, stage, set_name, float(g), float(o), float(a), float(b), int(u),
                               bool(n_curve and u / n_curve > UNDEFINED_FLAG_FRACTION), n_curve])
    if roc_rows is not None and pos.any() and neg.any():
        roc_rows += [[arm, stage, set_name, "slide", *pt] for pt in _roc(yc, ec, pc)]


def _patient_stats(out: _Out, analysis: str, arm: str, stage: str, d: _Data, ypat, eta17, p17, t: float,
                   sets: Sequence[str] = ("c17-held",), roc_rows=None, table=None) -> None:
    """§7.3 (3): the patient's score is the highest of their scored nodes; flagged if that is >= t. On each patient
    set, the same patient draws kept to its patients."""
    n_all = len(d.pat.ids)
    ep_all, pp_all = _patient_max(eta17, d.pidx17, n_all), _patient_max(p17, d.pidx17, n_all)
    for set_name in sets:
        m = d.pat.subsets[set_name]
        w, yp, ep, pp = d.pat.counts[:, m], ypat[m], ep_all[m], pp_all[m]
        pos, neg = yp == 1, yp == 0
        out.entry(analysis, arm, stage, set_name, n=int(m.sum()), n_pos=int(pos.sum()), n_neg=int(neg.sum()))
        sens, spec = stats.sens_spec(yp, pp, t)
        for stat, point, draws in (("auc", stats.auc(yp, ep), _auc_draws(w, yp, ep)),
                                   ("sens_triage", sens, _rate_draws(w[:, pos], pp[pos] >= t)),
                                   ("spec_triage", spec, _rate_draws(w[:, neg], pp[neg] < t))):
            out.put_draws(analysis, arm, stage, set_name, "patient", stat, point, draws, table)
        if roc_rows is not None and pos.any() and neg.any():
            roc_rows += [[arm, stage, set_name, "patient", *pt] for pt in _roc(yp, ep, pp)]


# --- the run ------------------------------------------------------------------------------------------------------

def _read_deviations(paths: Paths) -> list[dict]:
    with open(paths.docs_data / DEVIATIONS_CSV, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _analysis_sets(paths: Paths, arms: dict[str, ArmFiles], n_boot: int):
    """Everything that needs no label: the scored slides, their patients and hospitals, the C17-held draws and the
    patient draws (checked to be the same patients)."""
    split = read_split(paths)
    held = {p for p, (_, role) in split.items() if role == "held-out"}
    m = arms[MAIN]
    ids17 = sorted(m.pred.get(("c17-held", "unadapted"), {}))
    if bad := sum(C17_SLIDE.match(s) is None for s in ids17):
        raise EvaluationError(f"{bad} c17-held prediction(s) of a slide id that is not patient_NNN_node_N")
    patient17 = np.array([C17_SLIDE.match(s).group(1) for s in ids17])
    if bad := sum(p not in held for p in patient17):
        raise EvaluationError(f"{bad} c17-held prediction(s) of a slide whose patient is not held out")
    for a in arms.values():
        for stage in PER_HOSPITAL_KEY:
            if missing := {split[p][0] for p in held} - set(a.per_hospital[stage]):
                raise EvaluationError(f"runs/{a.name}/recal_per_hospital.json: no {stage} fit for centre(s) "
                                      f"{sorted(missing)}")
    centre17 = np.array([split[p][0] for p in patient17], dtype=int)
    draws17 = stats.cluster_indices(patient17, centre17, n_boot, BOOT_SEED)
    pats = sorted(set(patient17.tolist()))
    pnum = {p: i for i, p in enumerate(pats)}
    pidx17 = np.array([pnum[p] for p in patient17], dtype=int)
    pcentre = np.array([split[p][0] for p in pats], dtype=int)
    draws_p = stats.cluster_indices(np.array(pats), pcentre, n_boot, BOOT_SEED)
    c17 = _Domain(ids17, draws17, _counts(draws17, len(ids17)))
    pat = _Domain(pats, draws_p, _counts(draws_p, len(pats)))
    one_hot = np.zeros((len(ids17), len(pats)))
    one_hot[np.arange(len(ids17)), pidx17] = 1
    if not np.array_equal(c17.counts @ one_hot / one_hot.sum(0), pat.counts):
        raise RuntimeError("the patient draws are not the patients of the slide draws")
    return split, held, c17, patient17, centre17, pat, pidx17, pcentre


def run(paths: Paths, allow_code_change: str | None = None, n_boot: int = N_BOOT,
        rerun_reason: str | None = None) -> dict:
    """The evaluation, once (§3.6): check_stamp2 first; then the predictions and the label-free analysis sets; then
    runs/results/STARTED; only then the labels; then every analysis. Writes runs/results/results.json and
    runs/results/tables/*.csv and returns the results. Refuses an existing results.json or STARTED (a run that got as
    far as the labels) unless rerun_reason is given (`cm evaluate --force REASON`): the earlier run's files are moved
    to runs/results-previous-<time>/ and the rerun is recorded."""
    out_dir = paths.runs / "results"
    markers = [f for f in (out_dir / "results.json", out_dir / STARTED) if f.exists()]
    previous = bool(markers)
    if previous and rerun_reason is None:
        raise EvaluationError(f"{markers[0].relative_to(paths.root)} exists: the evaluation is one run (SAP §3.6); "
                              "pass --force REASON to run it again")
    if rerun_reason is not None and not rerun_reason.strip():
        raise EvaluationError("--force needs a reason")
    if n_boot < 1:
        raise EvaluationError("--n-boot must be at least 1")
    gate = check_stamp2(paths, allow_code_change)
    arms = load_frozen(paths)
    split, held, c17, patient17, centre17, pat, pidx17, pcentre = _analysis_sets(paths, arms, n_boot)

    # the run starts here: the earlier run's files are kept, and STARTED marks this one before any label is read
    started = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    code_commit = gitinfo.git_head(paths.root)
    previous_dir, previous_finished = None, (out_dir / "results.json").exists()
    if previous:
        previous_dir = paths.runs / f"results-previous-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        shutil.move(out_dir, previous_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / STARTED).write_text(f"started: {started}\ncode commit: {code_commit}\n"
                                   f"stamp commit: {gate['stamp_commit']}\nn_boot: {n_boot}\n")

    # the labels, after the gate
    c16_lab = read_c16_test_labels(paths)
    c17_slide, c17_patient = read_c17_labels(paths)
    ids16 = sorted(arms[MAIN].pred[("c16-test", "unadapted")])
    if stray := set(ids16) - set(c16_lab):
        raise EvaluationError(f"{len(stray)} c16-test prediction(s) of a slide that is not a CAMELYON16 test slide")
    expected17 = sorted(s for s in c17_slide if (mt := C17_SLIDE.match(s)) and mt.group(1) in held)
    if stray := set(c17.ids) - set(expected17):
        raise EvaluationError(f"{len(stray)} c17-held prediction(s) of a slide without a label")
    if missing := sorted(held - set(c17_patient)):
        raise EvaluationError(f"{len(missing)} held-out patient(s) without a patient-level stage")
    recorded = arms[MAIN].sets
    for s, n_expected, n_scored in (("c16-test", len(c16_lab), len(ids16)),
                                    ("c17-held", len(expected17), len(c17.ids))):
        if recorded.get(s, {}).get("slides") != n_expected or recorded[s].get("scored") != n_scored:
            raise EvaluationError(f"the {s} slides without a prediction are not the technical failures "
                                  f"runs/predictions/{MAIN}.json records (§5.6)")
    y16 = np.array([c16_lab[s][0] for s in ids16], dtype=int)
    cls16 = np.array([c16_lab[s][1] for s in ids16])
    centre16 = np.array([c16_lab[s][2] for s in ids16], dtype=int)
    draws16 = stats.stratified_indices(y16, n_boot, BOOT_SEED)
    c16 = _Domain(ids16, draws16, _counts(draws16, len(ids16)))
    c16.subsets = {"c16-test": np.ones(len(ids16), bool), **_centre_sets("c16-test", centre16)}
    stage17 = np.array([c17_slide[s] for s in c17.ids])
    c17.subsets = {"c17-held": np.ones(len(c17.ids), bool), "c17-h2": np.isin(centre17, H2_CENTRES),
                   **_centre_sets("c17-held", centre17)}
    pstage = [c17_patient[p] for p in pat.ids]
    pat.subsets = {"c17-held": np.ones(len(pat.ids), bool), "c17-h2": np.isin(pcentre, H2_CENTRES),
                   **_centre_sets("c17-held", pcentre)}
    d = _Data(c16=c16, y16=y16, cls16=cls16, centre16=centre16, c17=c17,
              y17=np.isin(stage17, list(SLIDE_POSITIVE)).astype(int),
              y17_itc=np.isin(stage17, list(SLIDE_POSITIVE_ITC)).astype(int), stage17=stage17, centre17=centre17,
              patient17=patient17, pat=pat, pidx17=pidx17,
              ypat=np.array([int(patient_positive(s)) for s in pstage]),
              ypat_itc=np.array([int(s != "pN0") for s in pstage]), pcentre=pcentre,
              scores16={a: tuple(np.array([f.pred[("c16-test", "unadapted")][s][k] for s in ids16]) for k in (1, 2))
                        for a, f in arms.items()},
              scores17={(a, st): tuple(np.array([f.pred[("c17-held", st)][s][k] for s in c17.ids]) for k in (0, 1, 2))
                        for a, f in arms.items() for st in STAGES})
    out = _Out()
    curve_rows: list[list] = []
    roc_rows: list[list] = []
    n_curve = n_boot

    # §7.3 (1), (2), (4), (7): every arm and stage, on every set
    for a, f in arms.items():
        eta, p = d.scores16[a]
        for set_name in c16.subsets:
            _slide_stats(out, "slide_level", a, "unadapted", set_name, c16, y16, eta, p, f.thresholds["unadapted"],
                         cls16 if set_name == "c16-test" else None, n_curve, curve_rows, roc_rows)
        for stage in STAGES:
            _, eta, p = d.scores17[(a, stage)]
            for set_name in c17.subsets:
                _slide_stats(out, "slide_level", a, stage, set_name, c17, d.y17, eta, p, f.thresholds[stage],
                             stage17 if set_name == "c17-held" else None, n_curve, curve_rows, roc_rows)
            # §7.3 (3): patient level, on C17-held, C17-H2 and each hospital
            _patient_stats(out, "patient_level", a, stage, d, d.ypat, eta, p, f.thresholds[stage][0],
                           list(pat.subsets), roc_rows)

    # §7.3 (5): adaptation, paired differences on C17-held and C17-H2
    for a in arms:
        for s1, s0 in ADAPT_PAIRS:
            for set_name in ("c17-held", "c17-h2"):
                src = out.tree["slide_level"][a][s1][set_name]
                out.entry("adaptation", a, f"{s1} minus {s0}", set_name, n=src["n"], n_pos=src["n_pos"],
                          n_neg=src["n_neg"])
                for stat in ADAPT_STATS:
                    p1, d1 = out.draws[("slide_level", a, s1, set_name, stat)]
                    p0, d0 = out.draws[("slide_level", a, s0, set_name, stat)]
                    out.put_draws("adaptation", a, f"{s1} minus {s0}", set_name, "slide", stat, p1 - p0, d1 - d0,
                                  table="adaptation" if a == MAIN else "adaptation_appendix")

    # §7.3 (6): the arms, unadapted, on C16-test and C17-H2, with each arm's own AUC
    for set_name in ("c16-test", "c17-h2"):
        src = out.tree["slide_level"][MAIN]["unadapted"][set_name]
        auc = {a: out.draws[("slide_level", a, "unadapted", set_name, "auc")] for a in arms}
        series = [(a, *auc[a]) for a in arms]
        series += [(f"{x} minus {z}", auc[x][0] - auc[z][0], auc[x][1] - auc[z][1]) for x, z in ARM_PAIRS]
        for label, point, draws in series:
            out.entry("arms", label, "unadapted", set_name, n=src["n"], n_pos=src["n_pos"], n_neg=src["n_neg"])
            out.put_draws("arms", label, "unadapted", set_name, "slide", "auc", point, draws)

    # §7.4 (1): ITC positive, model M at every stage, slides and patients of C17-held
    w, yi = c17.counts, d.y17_itc
    for stage in STAGES:
        _, eta, p = d.scores17[(MAIN, stage)]
        t = arms[MAIN].thresholds[stage][0]
        out.entry("itc_positive_slide", MAIN, stage, "c17-held", n=len(yi), n_pos=int(yi.sum()),
                  n_neg=int((yi == 0).sum()))
        sens, spec = stats.sens_spec(yi, p, t)
        for stat, point, draws in (("auc", stats.auc(yi, eta), _auc_draws(w, yi, eta)),
                                   ("sens_triage", sens, _rate_draws(w[:, yi == 1], p[yi == 1] >= t)),
                                   ("spec_triage", spec, _rate_draws(w[:, yi == 0], p[yi == 0] < t))):
            out.put_draws("itc_positive_slide", MAIN, stage, "c17-held", "slide", stat, point, draws,
                          table="itc_positive")
        _patient_stats(out, "itc_positive_patient", MAIN, stage, d, d.ypat_itc, eta, p, t, table="itc_positive")

    # §7.4 (2): per-hospital recalibration of M, at the pooled thresholds, per hospital and pooled
    fallback = {}
    for stage in PER_HOSPITAL_KEY:
        fits = arms[MAIN].per_hospital[stage]
        fallback[stage] = sorted(c for c, v in fits.items() if v["fallback"] and c in set(centre17.tolist()))
        logit = d.scores17[(MAIN, stage)][0]
        a_c = np.array([fits[c]["a"] for c in centre17])
        b_c = np.array([fits[c]["b"] for c in centre17])
        eta = a_c + b_c * logit
        p = expit(eta)
        thr = arms[MAIN].thresholds[stage]
        for set_name in ["c17-held", *(s for s in c17.subsets if s.startswith("c17-held-centre"))]:
            m = c17.subsets[set_name]
            w, yc, ec, pc = c17.counts[:, m], d.y17[m], eta[m], p[m]
            out.entry("per_hospital_recalibration", MAIN, stage, set_name, n=int(m.sum()), n_pos=int(yc.sum()),
                      n_neg=int((yc == 0).sum()))
            for name, t in zip(("triage", "flagging"), thr, strict=True):
                sens, spec = stats.sens_spec(yc, pc, t)
                out.put_draws("per_hospital_recalibration", MAIN, stage, set_name, "slide", f"sens_{name}", sens,
                              _rate_draws(w[:, yc == 1], pc[yc == 1] >= t))
                out.put_draws("per_hospital_recalibration", MAIN, stage, set_name, "slide", f"spec_{name}", spec,
                              _rate_draws(w[:, yc == 0], pc[yc == 0] < t))
            cal = _calibration_from_counts(w, yc, ec, pc)
            point = stats.calibration(yc, ec, pc)
            for k in ("intercept", "slope", "brier"):
                out.put_draws("per_hospital_recalibration", MAIN, stage, set_name, "slide", k, point[k], cal[k])

    # §7.2: H1 and H2, by stats.bootstrap itself; §7.4 (3): DeLong for H1, a slide bootstrap beside H2
    eta16, p16 = d.scores16[MAIN]
    b1 = stats.bootstrap(stats.auc, c16.index_sets, y16, eta16)
    h1_met = bool(b1.lo > H1_ANCHOR)
    dl = stats.delong(y16, eta16)
    h1 = {"hypothesis": "H1", "arm": MAIN, "stage": "unadapted", "set": "c16-test", "anchor": H1_ANCHOR,
          "rule": "met if the lower bound of the two-sided 95 % bootstrap interval is above the anchor (§4.2, §7.2)",
          "n": len(ids16), "n_pos": int(y16.sum()), "n_neg": int((y16 == 0).sum()), "auc": _boot(b1), "met": h1_met,
          "delong": {"point": dl[0], "lo": dl[1], "hi": dl[2]}}
    _, eta17_m, p17_m = d.scores17[(MAIN, "unadapted")]
    h2m = c17.subsets["c17-h2"]
    b2 = stats.bootstrap(stats.auc, _restrict(c17.index_sets, h2m), d.y17[h2m], eta17_m[h2m])
    yb, eb = d.y17[h2m], eta17_m[h2m]
    b2s = stats.bootstrap(stats.auc, stats.stratified_indices(yb, n_boot, BOOT_SEED), yb, eb)
    h2 = {"hypothesis": "H2", "arm": MAIN, "stage": "unadapted", "set": "c17-h2", "centres": list(H2_CENTRES),
          "anchor": H2_ANCHOR, "status": "tested" if h1_met else "not tested",
          "label": "key secondary" if h1_met else "descriptive", "met": bool(b2.lo > H2_ANCHOR) if h1_met else None,
          "rule": "tested only if H1 is met; met if the lower bound of the two-sided 95 % patient-bootstrap interval "
                  "is above the anchor (§4.2, §7.2)",
          "n": int(h2m.sum()), "n_pos": int(yb.sum()), "n_neg": int((yb == 0).sum()),
          "n_patients": len(set(patient17[h2m].tolist())), "auc": _boot(b2), "slide_bootstrap": _boot(b2s)}
    for hyp, stat, summ in (("h1", "auc", h1["auc"]), ("h1", "auc_delong", {**h1["delong"], "n_undefined": None,
                                                                             "flagged": None}),
                            ("h2", "auc", h2["auc"]), ("h2", "auc_slide_bootstrap", h2["slide_bootstrap"])):
        src = h1 if hyp == "h1" else h2
        out.entry(f"hypotheses_{hyp}", MAIN, "unadapted", src["set"], n=src["n"], n_pos=src["n_pos"],
                  n_neg=src["n_neg"])
        out.put(f"hypotheses_{hyp}", MAIN, "unadapted", src["set"], "slide", stat, summ, table="hypotheses")

    # §7.4 (5): the hospital mapping, M unadapted on the other two assignments' new hospitals
    for centres in (H2_CENTRES, *H2_ALT_CENTRES):
        name = _centres_name(centres)
        mk = np.isin(centre17, centres)
        b = stats.bootstrap(stats.auc, _restrict(c17.index_sets, mk), d.y17[mk], eta17_m[mk])
        out.entry("hospital_mapping", MAIN, "unadapted", name, n=int(mk.sum()), n_pos=int(d.y17[mk].sum()),
                  n_neg=int((d.y17[mk] == 0).sum()), centres=list(centres), lo_above_h2_anchor=bool(b.lo > H2_ANCHOR))
        out.put("hospital_mapping", MAIN, "unadapted", name, "slide", "auc", _boot(b))

    # §7.4 (6): H1 without test_116, with its own draw
    keep = np.array([s != TEST_116 for s in ids16])
    bt = stats.bootstrap(stats.auc, stats.stratified_indices(y16[keep], n_boot, BOOT_SEED), y16[keep], eta16[keep])
    t116 = {"slide": TEST_116, "scored": bool(not keep.all()), "n": int(keep.sum()), "n_pos": int(y16[keep].sum()),
            "n_neg": int((y16[keep] == 0).sum()), "auc": _boot(bt), "lo_above_h1_anchor": bool(bt.lo > H1_ANCHOR),
            "note": "the decision on H1 stays with the main analysis (§7.4, 6)"}
    out.entry("test_116", MAIN, "unadapted", "c16-test-without-test_116", n=t116["n"], n_pos=t116["n_pos"],
              n_neg=t116["n_neg"])
    out.put("test_116", MAIN, "unadapted", "c16-test-without-test_116", "slide", "auc", t116["auc"])

    # §5.6, §7.6: technical failures, counted; §7.4 (4): the worst case
    failed16 = sorted(set(c16_lab) - set(ids16))
    failed17 = sorted(set(expected17) - set(c17.ids))
    counts = _counts_record(c16_lab, ids16, c17_slide, c17_patient, expected17, c17.ids, split, held)
    if not failed16 and not failed17:
        worst: dict | str = "no technical failures"
    else:
        worst = _worst_case(out, arms[MAIN], c16_lab, ids16, eta16, p16, c17_slide, expected17, c17.ids, eta17_m,
                            p17_m, split, c17_patient, n_boot)

    # ties in float64 probabilities (1.0 or 0.0) that the AUC on the linear predictor breaks, per arm, stage and set
    ties = {a: {st: {"c17-held": _saturated(*d.scores17[(a, st)][1:])} for st in STAGES} for a in arms}
    for a in arms:
        ties[a]["unadapted"] = {"c16-test": _saturated(*d.scores16[a]), **ties[a]["unadapted"]}
    since = ("src", "pyproject.toml", "uv.lock")
    results = {
        "sap": "docs/SAP.md v1.0",
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "started": started,
        "code_commit": code_commit,
        "stamp": gate,
        "changes_since_stamp": "\n".join([s for s in [_diffstat(paths.root, gate["stamp_commit"], *since)] if s]
                                         + [f"?? {u}" for u in _untracked(paths.root, *since)]),
        "n_boot": n_boot, "n_boot_override": n_boot != N_BOOT, "boot_seed": BOOT_SEED,
        "lowess_band_resamples": n_curve,
        "rerun": previous, "rerun_reason": rerun_reason if previous else None, "previous_results": None,
        "constants": {"TRIAGE_SENSITIVITY": TRIAGE_SENSITIVITY, "FLAG_SPECIFICITY": FLAG_SPECIFICITY,
                      "H1_ANCHOR": H1_ANCHOR, "H2_ANCHOR": H2_ANCHOR, "N_BOOT": N_BOOT, "BOOT_SEED": BOOT_SEED,
                      "UNDEFINED_FLAG_FRACTION": UNDEFINED_FLAG_FRACTION, "H2_CENTRES": list(H2_CENTRES),
                      "H2_ALT_CENTRES": [list(c) for c in H2_ALT_CENTRES], "LOWESS_FRAC": LOWESS_FRAC,
                      "TEST_116": TEST_116, "calibration_grid": "101 points on [0, 1]"},
        "deviations": _read_deviations(paths),
        "recalibration_method": {a: dict(f.methods) for a, f in arms.items()},
        "recalibration": {a: {st: {k: f.recal[st][k] for k in ("a", "b", "method", "triage", "flagging", "n_pos",
                                                                "n_neg", "n_used", "n_failed", "failed_by_stage",
                                                                "macenko_fallback") if k in f.recal[st]}
                              for st in f.recal} for a, f in arms.items()},
        "technical_failures": {s: {k: c[k] for k in ("slides", "scored", "failed", "failed_by_stage")}
                               for s, c in arms[MAIN].sets.items()},
        "macenko_fallback": {a: {s: c["macenko_fallback"] for s, c in f.sets.items()} for a, f in arms.items()},
        "thresholds": {a: {st: {"triage": t[0], "flagging": t[1]} for st, t in f.thresholds.items()}
                       for a, f in arms.items()},
        "probability_ties": ties,
        "sets": {**{s: {"n": int(m.sum())} for s, m in c16.subsets.items()},
                 **{s: {"n": int(m.sum()), "n_patients": len(set(patient17[m].tolist()))}
                    for s, m in c17.subsets.items()}},
        "counts": counts,
        "h1": h1, "h2": h2,
        **{k: out.tree[k] for k in ("slide_level", "patient_level", "adaptation", "arms", "itc_positive_slide",
                                    "itc_positive_patient", "hospital_mapping")},
        "per_hospital_recalibration": {"fallback_centres": fallback, MAIN: out.tree["per_hospital_recalibration"][MAIN],
                                       "note": "pooled thresholds; each centre's own fit, or the pooled fit where its "
                                               "own did not converge (fallback_centres) (§7.4, 2)"},
        "test_116": t116,
        "worst_case": worst,
    }
    if gate["code_changed"]:
        results["deviations"].append({"date": results["date"][:10], "sap_section": "§1 (Stamps)",
                                      "change": "the evaluation code differs from stamp 2's commit "
                                                f"{gate['stamp_commit'][:12]} (cm evaluate --allow-code-change)",
                                      "reason": gate["reason"], "decided_before": "",
                                      "consequence": gate["diffstat"]})
    if previous_dir is not None:
        results["previous_results"] = previous_dir.relative_to(paths.root).as_posix()
        results["deviations"].append({"date": results["date"][:10], "sap_section": "§3.6",
                                      "change": "the evaluation was run again (cm evaluate --force)",
                                      "reason": rerun_reason, "decided_before": "",
                                      "consequence": "the earlier run's files ("
                                                     + ("finished: results.json" if previous_finished else
                                                        "not finished: STARTED, no results.json")
                                                     + f") are kept in {results['previous_results']}"})
    results = _clean(results)
    _write_outputs(out_dir, results, out.rows, curve_rows, roc_rows)
    return results


def _counts_record(c16_lab, ids16, c17_slide, c17_patient, expected17, scored17, split, held) -> dict:
    """The flow of slides and patients (§8): per set, slides expected, scored and failed, by class or stage and by
    centre; patients by stage, with a failed node and without a scored node."""
    scored16, scored17 = set(ids16), set(scored17)

    def tally(ids, scored, key):
        out: dict[str, dict[str, int]] = {}
        for s in ids:
            e = out.setdefault(str(key(s)), {"slides": 0, "scored": 0, "failed": 0})
            e["slides"] += 1
            e["scored" if s in scored else "failed"] += 1
        return dict(sorted(out.items()))

    c16_ids = sorted(c16_lab)
    rec = {"c16-test": {"slides": len(c16_ids), "scored": len(scored16 & set(c16_ids)),
                        "failed": len(set(c16_ids) - scored16),
                        "by_class": tally(c16_ids, scored16, lambda s: c16_lab[s][1]),
                        "by_centre": tally(c16_ids, scored16, lambda s: c16_lab[s][2])}}
    patient_of = {s: C17_SLIDE.match(s).group(1) for s in expected17}
    for name, centres in (("c17-held", None), ("c17-h2", H2_CENTRES)):
        pats = sorted(p for p in held if centres is None or split[p][0] in centres)
        ids = [s for s in expected17 if patient_of[s] in set(pats)]
        nodes = Counter(patient_of[s] for s in ids)
        scored_nodes = Counter(patient_of[s] for s in ids if s in scored17)
        rec[name] = {"patients": len(pats), "patients_scored": sum(scored_nodes[p] > 0 for p in pats),
                     "patients_with_a_failed_node": sum(scored_nodes[p] < nodes[p] for p in pats),
                     "patients_without_a_scored_node": sum(scored_nodes[p] == 0 for p in pats),
                     "patients_node_positive": sum(patient_positive(c17_patient[p]) for p in pats),
                     "patients_by_stage": dict(sorted(Counter(c17_patient[p] for p in pats).items())),
                     "slides": len(ids), "scored": sum(s in scored17 for s in ids),
                     "failed": sum(s not in scored17 for s in ids),
                     "by_stage": tally(ids, scored17, lambda s: c17_slide[s]),
                     "by_centre": tally(ids, scored17, lambda s: split[patient_of[s]][0])}
    rec["c17-excluded-patients"] = sum(role == "excluded" for _, role in split.values())
    return rec


def _worst_case(out: _Out, m: ArmFiles, c16_lab, ids16, eta16, p16, c17_slide, expected17, scored17, eta17, p17,
                split, c17_patient, n_boot: int) -> dict:
    """§7.4 (4), §7.6: H1 and H2 again over all slides, a failed positive slide scored lowest (logit -inf, probability
    0) and a failed negative slide highest (+inf, 1): for the AUC and for sensitivity and specificity at triage. At
    patient level (C17-held and C17-H2; deviation 2) a patient with a failed node counts as misclassified: a positive
    patient gets the lowest patient score (-inf, 0) and a negative patient the highest (+inf, 1), whatever their other
    nodes score; a patient whose nodes all scored keeps the highest node score. Neither can be better than the main
    analysis. The decisions stay with the main analysis."""
    t = m.thresholds["unadapted"][0]
    res: dict = {"note": "failed positive slides scored lowest, failed negative slides highest (§7.6); at patient "
                         "level a patient with a failed node is misclassified (deviation 2); the decisions stay with "
                         "the main analysis"}

    def fill(ids, scored_ids, y, eta, p):
        pos = {s: i for i, s in enumerate(scored_ids)}
        e = np.array([eta[pos[s]] if s in pos else (-np.inf if yy else np.inf) for s, yy in zip(ids, y, strict=True)])
        q = np.array([p[pos[s]] if s in pos else (0.0 if yy else 1.0) for s, yy in zip(ids, y, strict=True)])
        return e, q

    def record(analysis, set_name, level, index_sets, y, e, q, anchor, extra) -> dict:
        counts = _counts(index_sets, len(y))
        b = stats.bootstrap(stats.auc, index_sets, y, e)
        entry = out.entry(analysis, m.name, "unadapted", set_name, n=len(y), n_pos=int(y.sum()),
                          n_neg=int((y == 0).sum()), **extra)
        out.put(analysis, m.name, "unadapted", set_name, level, "auc", _boot(b), table="worst_case")
        sens, spec = stats.sens_spec(y, q, t)
        out.put_draws(analysis, m.name, "unadapted", set_name, level, "sens_triage", sens,
                      _rate_draws(counts[:, y == 1], q[y == 1] >= t), table="worst_case")
        out.put_draws(analysis, m.name, "unadapted", set_name, level, "spec_triage", spec,
                      _rate_draws(counts[:, y == 0], q[y == 0] < t), table="worst_case")
        rec = dict(entry)
        if anchor is not None:
            rec["lo_above_anchor"] = bool(b.lo > anchor)
        return rec

    ids = sorted(c16_lab)
    y = np.array([c16_lab[s][0] for s in ids], dtype=int)
    e, q = fill(ids, ids16, y, eta16, p16)
    res["h1"] = record("worst_case_slide", "c16-test", "slide", stats.stratified_indices(y, n_boot, BOOT_SEED), y, e,
                       q, H1_ANCHOR, {"n_failed": len(ids) - len(ids16)})
    patient = np.array([C17_SLIDE.match(s).group(1) for s in expected17])
    centre = np.array([split[p][0] for p in patient], dtype=int)
    y = np.isin([c17_slide[s] for s in expected17], list(SLIDE_POSITIVE)).astype(int)
    e, q = fill(expected17, scored17, y, eta17, p17)
    draws = stats.cluster_indices(patient, centre, n_boot, BOOT_SEED)
    h2m = np.isin(centre, H2_CENTRES)
    scored = np.isin(expected17, list(scored17))
    res["h2"] = record("worst_case_slide", "c17-h2", "slide", _restrict(draws, h2m), y[h2m], e[h2m], q[h2m],
                       H2_ANCHOR, {"n_failed": int((h2m & ~scored).sum())})
    # patient level: every held-out patient; one with a failed node is misclassified (deviation 2)
    pats = sorted(set(patient.tolist()))
    pnum = {p: i for i, p in enumerate(pats)}
    pidx = np.array([pnum[p] for p in patient], dtype=int)
    yp = np.array([int(patient_positive(c17_patient[p])) for p in pats])
    pcentre = np.array([split[p][0] for p in pats], dtype=int)
    failed_p = np.zeros(len(pats), bool)
    failed_p[pidx[~scored]] = True
    ep, qp = _patient_max(e, pidx, len(pats)), _patient_max(q, pidx, len(pats))     # all nodes scored where kept
    ep[failed_p] = np.where(yp[failed_p] == 1, -np.inf, np.inf)
    qp[failed_p] = np.where(yp[failed_p] == 1, 0.0, 1.0)
    pdraws = stats.cluster_indices(np.array(pats), pcentre, n_boot, BOOT_SEED)
    res["patient_level"] = {}
    for set_name, mk in (("c17-held", np.ones(len(pats), bool)), ("c17-h2", np.isin(pcentre, H2_CENTRES))):
        res["patient_level"][set_name] = record(
            "worst_case_patient", set_name, "patient", _restrict(pdraws, mk), yp[mk], ep[mk], qp[mk], None,
            {"n_failed": int((mk[pidx] & ~scored).sum()),
             "patients_with_a_failed_node": int(failed_p[mk].sum())})
    return res


# --- the output files ---------------------------------------------------------------------------------------------

def _clean(o):
    """JSON-safe: numpy scalars to Python, nan to null, ±inf to "inf"/"-inf"."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.bool_ | bool):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating | float):
        v = float(o)
        return v if math.isfinite(v) else (None if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    return o


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool | np.bool_):
        return "true" if v else "false"
    if isinstance(v, float | np.floating):
        return repr(float(v))
    return str(v)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([_cell(v) for v in r] for r in rows)


def _write_outputs(out_dir: Path, results: dict, rows: dict[str, list[list]], curve_rows, roc_rows) -> None:
    """tables/*.csv first, results.json last (atomically): a results.json means a complete run."""
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        _write_csv(tables / f"{name}.csv", TABLE_HEADER, r)
    _write_csv(tables / "calibration_curves.csv",
               ["arm", "stage", "set", "p", "observed", "lo", "hi", "n_undefined", "flagged", "n_resamples"],
               curve_rows)
    _write_csv(tables / "roc_curves.csv", ["arm", "stage", "set", "level", "fpr", "tpr", "threshold"], roc_rows)
    count_rows = []
    for s, rec in results["counts"].items():
        if not isinstance(rec, dict):
            continue
        count_rows.append([s, "all", "all", rec["slides"], rec["scored"], rec["failed"]])
        for by in ("by_class", "by_stage", "by_centre"):
            for value, c in rec.get(by, {}).items():
                count_rows.append([s, by.removeprefix("by_"), value, c["slides"], c["scored"], c["failed"]])
    _write_csv(tables / "counts.csv", ["set", "by", "value", "slides", "scored", "failed"], count_rows)
    tmp = out_dir / "results.json.tmp"
    tmp.write_text(json.dumps(results, indent=1, allow_nan=False))
    tmp.replace(out_dir / "results.json")


def decision_lines(results: dict) -> list[str]:
    """What `cm evaluate` prints: the decisions on H1 and H2, with their estimates."""
    def f(x):
        return "nan" if x is None else f"{x:.3f}"

    h1, h2 = results["h1"], results["h2"]
    a1, a2 = h1["auc"], h2["auc"]
    lines = [f"H1 (AUC of {h1['arm']} on C16-test, lower 95 % bound above {h1['anchor']}): "
             f"{'met' if h1['met'] else 'not met'}; AUC {f(a1['point'])} (95 % CI {f(a1['lo'])} to {f(a1['hi'])}), "
             f"{h1['n']} slides",
             f"H2 (AUC of {h2['arm']} on C17-H2, centres {', '.join(map(str, h2['centres']))}, lower 95 % bound above "
             f"{h2['anchor']}, tested only if H1 is met): "
             + ({True: "met", False: "not met"}[h2["met"]] if h2["status"] == "tested"
                else "not tested (H1 not met); descriptive")
             + f"; AUC {f(a2['point'])} (95 % CI {f(a2['lo'])} to {f(a2['hi'])}), {h2['n']} slides of "
               f"{h2['n_patients']} patients"]
    if results["n_boot_override"]:
        lines.append(f"n_boot {results['n_boot']}: not the SAP's {N_BOOT:,} (a test or dry run)")
    if results["stamp"]["code_changed"]:
        lines.append(f"the evaluation code differs from stamp 2's commit (allowed: {results['stamp']['reason']})")
    return lines
