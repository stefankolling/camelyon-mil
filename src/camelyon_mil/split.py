"""The CAMELYON17 patient split (spec §4.2): per centre, 5 patients for adaptation and 15 held out, stratified by
node status (pN1mi or worse), with a fixed seed (config.SPLIT_SEED), drawn once.

The one reader of data/sealed/c17_labels.csv that uses its labels before the evaluation (manifest.check_written also
opens the file, for the class totals of the manifest check only, and passes on none). It writes:
- docs/data/c17_split.csv: patient_id, center, role (adaptation, held-out, excluded), note. No label: the file is
  committed and stamped with the SAP (stamp 1) before any training. An existing file is never rewritten with another
  result (SplitError): the split is drawn once;
- data/meta/c17_adaptation_labels.csv: the slide labels of the adaptation patients, for adapt (Plan 4);
- data/meta/c17_split_counts.csv: per centre and role, numbers of patients and slides by class, for the SAP's
  precision statement. Counts, not labels: an excluded patient's classes are left blank, as they would be its label.
The held-out labels stay sealed until stamp 2.

A held-out patient with a slide the owner confirmed as a near duplicate (check 4, docs/data/c17_duplicates.csv, which
records a registration score per pair) is excluded, not replaced: the SAP's rule. The split is drawn before the
exclusions and does not depend on them."""
from __future__ import annotations

import csv
import io
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import N_ADAPT_PER_CENTRE, SPLIT_SEED, Paths
from .manifest import C17_LABELS, SlideRecord, read_records, write_dicts

POSITIVE_STAGES = frozenset({"pN1mi", "pN1", "pN2", "pN3"})   # node status pN1mi or worse
NEGATIVE_STAGES = frozenset({"pN0", "pN0(i+)"})               # ITC only is node-negative (spec decision 4)
SLIDE_STAGES = ("negative", "itc", "micro", "macro")
SPLIT_CSV = "c17_split.csv"
ADAPT_LABELS = "c17_adaptation_labels.csv"
COUNTS_CSV = "c17_split_counts.csv"
DUPLICATES_CSV = "c17_duplicates.csv"
C17_SLIDE = re.compile(r"(patient_\d{3})_node_\d$")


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
    """patient_id → note, for the slides the owner confirmed as duplicates (decision "duplicate"). The row's patient
    gets "duplicate of <other> (<slide>)". When other_slide is itself a CAMELYON17 slide, its patient is involved too
    and gets "duplicate of <slide> (<other>)": whichever of the two is held out is then excluded."""
    if not path.exists():
        raise SplitError(f"{path} is missing: run `cm qc-overlap` and record the owner's decisions there (a file with "
                         "only the header if there is no candidate)")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if bad := sorted({r.get("decision") or "" for r in rows} - {"duplicate", "distinct"}, key=str):
        raise SplitError(f"{path}: decision must be 'duplicate' or 'distinct', not {bad}")
    out: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["decision"] != "duplicate":
            continue
        slide, pid, other = r["c17_slide"] or "", r["patient_id"] or "", r["other_slide"] or ""
        if not pid or not slide.startswith(pid + "_"):
            raise SplitError(f"{path}: slide {slide!r} does not belong to patient {pid!r}")
        out[pid].append(f"duplicate of {other} ({slide})")
        if (m := C17_SLIDE.fullmatch(other)) and m.group(1) != pid:
            out[m.group(1)].append(f"duplicate of {slide} ({other})")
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


def _counts(records: list[SlideRecord], final: dict[str, tuple[str, str]], patient_stage: dict[str, str],
            slide_stage: dict[str, str]) -> list[dict]:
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
    try:
        with open(paths.sealed / C17_LABELS, newline="") as f:
            labels = list(csv.DictReader(f))
    except FileNotFoundError:
        raise SplitError(f"{paths.sealed / C17_LABELS} is missing: run `cm metadata` first") from None
    patient_stage = {d["slide_id"]: d["stage"] for d in labels if d["level"] == "patient"}
    slide_stage = {d["slide_id"]: d["stage"] for d in labels if d["level"] == "slide"}
    if set(patient_stage) != set(centre_of) or set(slide_stage) != {r.slide_id for r in records}:
        raise SplitError("the CAMELYON17 labels and the manifest name different patients or slides")
    if bad := sorted(set(slide_stage.values()) - set(SLIDE_STAGES)):
        raise SplitError(f"unknown slide stages {bad}")
    roles = split_patients([(p, centre_of[p], patient_positive(patient_stage[p])) for p in sorted(centre_of)],
                           seed=seed)
    duplicates = read_duplicates(paths.docs_data / DUPLICATES_CSV)
    if unknown := sorted(set(duplicates) - set(centre_of)):
        raise SplitError(f"{DUPLICATES_CSV} names patients that are not CAMELYON17 manifest patients: {unknown}")
    final = apply_duplicates(roles, duplicates)
    rows = [{"patient_id": p, "center": centre_of[p], "role": final[p][0], "note": final[p][1]} for p in sorted(final)]
    _write_once(paths.docs_data / SPLIT_CSV, _csv_text(rows, ["patient_id", "center", "role", "note"]))
    write_dicts(paths.meta / ADAPT_LABELS,
                [{"slide_id": r.slide_id, "patient_id": r.patient_id, "center": r.center,
                  "stage": slide_stage[r.slide_id], "patient_stage": patient_stage[r.patient_id]}
                 for r in records if final[r.patient_id][0] == "adaptation"])
    write_dicts(paths.meta / COUNTS_CSV, _counts(records, final, patient_stage, slide_stage))
    return rows
