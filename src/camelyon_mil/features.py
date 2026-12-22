"""The feature files a consumer reads (spec §4.5, *Reading the features*).

Every consumer of the feature files (the data checks, mil, adapt, explain) reads them through feature_files: the
files directly in data/features/<set>/, each complete and made with config.MASK_METHOD. data/features/superseded/
holds the files of earlier tissue masks and is never read. A file that breaks the rule is an error, not skipped: a
run that mixed two masks, or read a half-written file, would be wrong without a sign."""
from __future__ import annotations

import csv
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


FAILURE_STAGES = ("download", "extract")      # runner.run_jobs records a failed slide at one of these stages


def failures_csv(paths: Paths, dataset: str) -> Path:
    """data/logs/failures-<dataset>.csv: the extraction's record of the slides it could not download or extract
    (runner._record_failure; `cm extract --set <dataset>`)."""
    return paths.logs / f"failures-{dataset}.csv"


def recorded_failures(paths: Paths, dataset: str) -> dict[str, str]:
    """slide_id → stage ("download" or "extract") of the latest row per slide of failures_csv; {} without the file.
    Raises FeatureSetError on a row of another stage."""
    path = failures_csv(paths, dataset)
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, str] = {}
    for r in rows:                                          # in file order: the last row per slide is its latest
        if r.get("stage") not in FAILURE_STAGES:
            raise FeatureSetError(f"{path}: a row of stage {r.get('stage')!r}, not one of {', '.join(FAILURE_STAGES)}")
        out[r["slide_id"]] = r["stage"]
    return out


def stage_counts(failed: dict[str, str]) -> dict[str, int]:
    """{stage: number of slides} over FAILURE_STAGES, for the outputs that report the technical failures."""
    return {st: sum(v == st for v in failed.values()) for st in FAILURE_STAGES}


def scored_files(paths: Paths, dataset: str, ids: Iterable[str], set_name: str | None = None
                 ) -> tuple[dict[str, Path], dict[str, str]]:
    """The feature files of the slides of `ids` that a consumer scores, and the technical failures among them
    (SAP §5.6): ({slide_id: path} sorted by slide_id, {slide_id: stage} of the slides without a file).

    A slide without a feature file is a technical failure only if the extraction recorded it as failed
    (recorded_failures: an unreadable file, "download", or no tissue or another extraction error, "extract").
    Raises FeatureSetError, naming the counts, if any slide of ids has no feature file and no such record, or if
    feature_files refuses the set. A recorded slide that has a file (a later run extracted it) is scored."""
    files = feature_files(paths, dataset)
    want = sorted(set(ids))
    missing = [sid for sid in want if sid not in files]
    record = recorded_failures(paths, dataset) if missing else {}
    failed = {sid: record[sid] for sid in missing if sid in record}
    if unrecorded := [sid for sid in missing if sid not in record]:
        by_stage = ", ".join(f"{st} {n}" for st, n in stage_counts(failed).items())
        raise FeatureSetError(
            f"{set_name or dataset}: {len(unrecorded)} of {len(want)} slides have no feature file in "
            f"{paths.features / dataset} and are not recorded as failed in {failures_csv(paths, dataset)} "
            f"({len(failed)} recorded failures: {by_stage}). A slide is a technical failure only if the extraction "
            f"recorded it (SAP §5.6): finish `cm extract --set {dataset}` first")
    return {sid: files[sid] for sid in want if sid in files}, failed
