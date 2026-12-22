"""Pathology case numbers in the probes' scanner metadata (`cm qc-cases`): which CAMELYON16 test slides share a case
with another slide.

CAMELYON16's Philips converter wrote each slide's source file name into its DICOM derivation description
(`sourceFilename = "<case number> - <date> …"`). The case number is the hospital's accession number of the specimen;
two slides with one case number are two scans of one case (two sections, or a rescan). That bears on the independence
of the CAMELYON16 test set from its training set (the SAP). CAMELYON17's metadata carries none.

A case number is `CASE_PATTERN`: after `sourceFilename` at most 6 characters that are not letters or digits (the
`= "`), then up to two letters, 2–4 digits, a hyphen or underscore and 2–7 digits. Matching runs on the raw text
(`sourceFilename` is case-sensitive); only the captured number is upper-cased. Case numbers are accession numbers:
this module never writes or prints one, and writes no training slide's id (`shares_with` names a group, never a
slide).

Writes, from data/qc/probe/<set>/*.json:
- data/qc/case_numbers.csv: test_slide, center, shares_with, one row per CAMELYON16 test slide that shares a case with
  another slide; shares_with lists the groups it shares with (`c16-train`, `c16-test`, `c17`), joined by `;`;
- data/qc/case_counts.csv: measure, value: the counts `run` returns, for the data-validation report."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict

from .config import Paths
from .probe import probe_dir

CASE_NUMBER = r"[A-Za-z]{0,2}\d{2,4}[-_]\d{2,7}"
CASE_PATTERN = re.compile(rf"sourceFilename[^A-Za-z0-9]{{0,6}}({CASE_NUMBER})")
GROUPS = ("c16-train", "c16-test", "c17")


def case_number(info: dict) -> str | None:
    """The case number in a probe's metadata (the first match over its string values), upper-cased; None if none."""
    for value in (info.get("metadata") or {}).values():
        if isinstance(value, str) and (m := CASE_PATTERN.search(value)):
            return m.group(1).upper()
    return None


def _group(info: dict) -> str:
    if info["dataset"] == "c17":
        return "c17"
    return "c16-test" if str(info["slide_id"]).startswith("test_") else "c16-train"


def run(paths: Paths) -> dict:
    """Scan the probes; write the two files; return {"slides": {group: n}, "with_case": {group: n}, "repeated":
    {"c16-train": k, "c16-test": k, "train-test": k, "c16-c17": k} (numbers of distinct cases), "shared_test": the
    number of CAMELYON16 test slides sharing a case}."""
    slides: dict[str, int] = dict.fromkeys(GROUPS, 0)
    by_case: dict[str, dict[str, list[str]]] = defaultdict(lambda: {g: [] for g in GROUPS})
    centre: dict[str, int] = {}
    for dataset in ("c16", "c17"):
        for j in sorted(probe_dir(paths, dataset).glob("*.json")):
            if j.name == "failures.json":
                continue
            info = json.loads(j.read_text())
            g = _group(info)
            slides[g] += 1
            if g == "c16-test":
                centre[info["slide_id"]] = int(info["center"])
            if (case := case_number(info)) is not None:
                by_case[case][g].append(info["slide_id"])
    with_case = {g: sum(len(v[g]) for v in by_case.values()) for g in GROUPS}
    repeated = {"c16-train": sum(len(v["c16-train"]) > 1 for v in by_case.values()),
                "c16-test": sum(len(v["c16-test"]) > 1 for v in by_case.values()),
                "train-test": sum(bool(v["c16-train"] and v["c16-test"]) for v in by_case.values()),
                "c16-c17": sum(bool((v["c16-train"] or v["c16-test"]) and v["c17"]) for v in by_case.values())}
    shares: dict[str, list[str]] = {}
    for v in by_case.values():
        for sid in v["c16-test"]:
            groups = [g for g in GROUPS if len(v[g]) - (g == "c16-test") > 0]
            if groups:
                shares[sid] = groups
    out = paths.qc / "case_numbers.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_slide", "center", "shares_with"])
        w.writerows((sid, centre[sid], ";".join(shares[sid])) for sid in sorted(shares))
    result = {"slides": slides, "with_case": with_case, "repeated": repeated, "shared_test": len(shares)}
    with open(paths.qc / "case_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measure", "value"])
        w.writerows([(f"slides {g}", slides[g]) for g in GROUPS] + [(f"with case {g}", with_case[g]) for g in GROUPS]
                    + [(f"repeated {k}", v) for k, v in repeated.items()] + [("shared test", len(shares))])
    return result
