"""Batch extraction over the manifest: prefetch, extract, delete; resumable and failure-tolerant."""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .bucket import object_url
from .config import MASK_FRACTION_WARN, MASK_METHOD, MAX_CONSECUTIVE_DOWNLOAD_FAILURES, NET_MAX_OUTAGE_S, Paths
from .extract import ExtractOptions, extract_slide
from .fetch import FetchItem, NetworkUnavailable, Prefetcher
from .manifest import SlideRecord
from .sparse import fetch_attrs, fetch_slide, sidecar_path
from .store import is_complete, read_attr


@dataclass(frozen=True)
class SlideJob:
    slide_id: str
    url: str
    md5: str
    local_path: Path
    out_path: Path
    options: ExtractOptions
    size: int | None = None       # bytes, from the manifest: the download checks it against the server's


def plan_jobs(records: list[SlideRecord], paths: Paths, dataset: str,
              only: set[str] | None = None) -> list[SlideJob]:
    """One job per slide of `dataset`, sorted by ID; `only` restricts them and must name known slides."""
    if only and (unknown := sorted(set(only) - {r.slide_id for r in records if r.dataset == dataset})):
        raise ValueError(f"unknown {dataset} slide IDs: {', '.join(unknown)}")
    jobs = []
    for r in sorted(records, key=lambda r: r.slide_id):
        if r.dataset != dataset or (only and r.slide_id not in only):
            continue
        opts = ExtractOptions(with_views=r.dataset == "c16" and r.subset == "train",
                              keep_jpeg=r.dataset == "c16" and r.subset == "test")
        jobs.append(SlideJob(r.slide_id, object_url(r.key), r.md5, paths.slides / f"{r.slide_id}.tif",
                             paths.features / r.dataset / f"{r.slide_id}.h5", opts, r.size))
    return jobs


def pilot_ids(records: list[SlideRecord]) -> set[str]:
    ids = sorted(r.slide_id for r in records if r.dataset == "c16")
    pick = []
    for prefix, k in (("normal_", 8), ("tumor_", 8), ("test_", 4)):
        pick += [i for i in ids if i.startswith(prefix)][:k]
    return set(pick)


def is_done(path: Path) -> bool:
    """The feature file is complete and was made with the current tissue mask (config.MASK_METHOD). A complete file
    made with another mask, or recording none (the pilot's, from before the mask method was recorded), is not done:
    run_jobs moves it to features/superseded/<set>/ and extracts the slide again."""
    return is_complete(path) and read_attr(path, "mask_method") == MASK_METHOD


SUPERSEDED = "superseded"     # features/superseded/<set>/: files made with an earlier tissue mask, kept for reference


def superseded_path(out_path: Path, mask_method: str | None) -> Path:
    """features/superseded/<set>/<id>.<its mask method, or "unknown">.h5: where a file made with another mask goes,
    for out_path features/<set>/<id>.h5. It lies outside features/<set>/, so a reader of the set's features cannot
    take it in, even one that searches recursively. Never an existing file: a slide superseded again with the same
    method gets <id>.<method>.2.h5, .3, ..."""
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", mask_method) if mask_method else "unknown"
    stem = out_path.parent.parent / SUPERSEDED / out_path.parent.name / f"{out_path.stem}.{tag}"
    path, k = stem.with_name(stem.name + ".h5"), 1
    while path.exists():
        k += 1
        path = stem.with_name(f"{stem.name}.{k}.h5")
    return path


class RunStopped(RuntimeError):
    """The run stopped on purpose before its end (network down, or repeated download failures).
    Nothing is lost: the same command resumes it."""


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


def _prune_failures(path: Path, jobs: list[SlideJob]) -> None:
    """Rewrite the failures CSV: the latest row per slide, without the slides now done (is_done).
    Rows of slides outside `jobs` (e.g. a run with --only) are kept: their state is not checked here."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    latest: dict[str, dict[str, str]] = {}
    for r in rows:                                  # in file order, so the last row per slide is its latest
        latest.pop(r["slide_id"], None)
        latest[r["slide_id"]] = r
    out_paths = {j.slide_id: j.out_path for j in jobs}
    keep = [r for sid, r in latest.items() if not (sid in out_paths and is_done(out_paths[sid]))]
    if not keep:
        path.unlink()
        return
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide_id", "stage", "error", "time"])
        w.writeheader()
        w.writerows(keep)
    tmp.replace(path)


def extract_job(job: SlideJob, encoders: dict, workers: int, extract_fn: Callable[..., dict] = extract_slide) -> dict:
    """Extract one downloaded slide. The HDF5 attrs get the manifest MD5, which names the published file, and how
    the slide was fetched (sparse.fetch_attrs: range or whole, whether its MD5 was verified). A sparse copy planned
    for other extraction options raises sparse.FetchPlanMismatch."""
    return extract_fn(job.local_path, job.slide_id, job.out_path, encoders,
                      dataclasses.replace(job.options, num_workers=workers),
                      extra_attrs={"md5": job.md5, **fetch_attrs(job.local_path, job.options)})


FETCH_MODES = ("range", "whole")
PREFETCH = functools.partial(Prefetcher, download_fn=fetch_slide)     # run_jobs' prefetcher: per slide by its options


def fetch_options(job: SlideJob, fetch_mode: str, keep_ids: frozenset[str] = frozenset()) -> dict:
    """sparse.fetch_slide's keywords for the job (FetchItem.options). The whole file in mode "whole" and for a kept
    slide, which stays on disk for `cm smoke`, `cm qc-augment` and the data tests; else a sparse copy planned with
    the job's own extraction options, so the fetch and the extraction cannot disagree about the regions."""
    if fetch_mode not in FETCH_MODES:
        raise ValueError(f"fetch mode {fetch_mode!r}: one of {', '.join(FETCH_MODES)}")
    return {"whole": fetch_mode == "whole" or job.slide_id in keep_ids,
            "region_tiles": job.options.region_tiles, "allow_upsampling": job.options.allow_upsampling}


def run_jobs(jobs: list[SlideJob], extract_fn: Callable[[SlideJob], dict], failures_csv: Path,
             log: Callable[[str], None] = print,
             prefetch_fn: Callable[[Iterable[FetchItem]], Iterable] = PREFETCH,
             keep_ids: frozenset[str] = frozenset(),
             max_consecutive_failures: int = MAX_CONSECUTIVE_DOWNLOAD_FAILURES,
             fetch_mode: str = "range") -> RunSummary:
    """Download and extract every job not done (is_done); a failed slide is recorded in failures_csv and skipped.

    A complete feature file made with another tissue mask is moved to features/superseded/<set>/ (superseded_path)
    before anything is downloaded, then the slide is extracted again. So from the start of a run, the out_path of
    each of its jobs holds a file made with the current mask or nothing, even if the re-extraction fails or the run
    stops. Files of slides outside `jobs` (e.g. a run with --only) are not touched; the QC commands skip those made
    otherwise.
    A slide whose mask covers more than MASK_FRACTION_WARN of its mask-level image gets a warning line.

    fetch_mode "range" fetches a sparse copy of each slide, "whole" the whole file (fetch_options); a slide in
    keep_ids is always fetched whole and stays on disk.

    Raises RunStopped, after the summary line, when the network is down for longer than the download policy's
    outage budget (no failure row: the slide is not at fault), or after max_consecutive_failures download
    failures of any other kind in a row (a full disk or a broken bucket would otherwise fail every slide)."""
    summary = RunSummary()
    _prune_failures(failures_csv, jobs)
    pending, remask = [], 0
    for j in jobs:
        if is_done(j.out_path):
            summary.skipped += 1
            continue
        if is_complete(j.out_path):                        # made with another tissue mask
            method = read_attr(j.out_path, "mask_method")
            old = superseded_path(j.out_path, method)
            old.parent.mkdir(parents=True, exist_ok=True)
            os.replace(j.out_path, old)
            log(f"{j.slide_id}: extracted again: its tissue mask method changed from {method or 'none recorded'} "
                f"to {MASK_METHOD}; the old file is now {old.relative_to(j.out_path.parents[2])}")
            remask += 1
        pending.append(j)
    log(f"{len(pending)} to do" + (f" ({remask} of them for the new tissue mask)" if remask else "")
        + f", {summary.skipped} already complete")
    t0 = time.time()
    items = [FetchItem(j.url, j.local_path, j.md5, j.size, fetch_options(j, fetch_mode, keep_ids)) for j in pending]
    stop: str | None = None
    consecutive = 0                                                  # download failures in a row
    with contextlib.closing(iter(prefetch_fn(items))) as fetched:   # an abort cancels running downloads at once
        for k, (_, result) in enumerate(fetched):
            job = pending[k]
            tag = f"[{k + 1}/{len(pending)}] {job.slide_id}"
            if isinstance(result, NetworkUnavailable):
                stop = (f"{tag}: the network has been down for over {NET_MAX_OUTAGE_S / 60:.0f} min ({result}). "
                        "Stopping the run; nothing is lost, and the same command resumes it.")
                break
            stage = "download"
            try:
                if isinstance(result, BaseException):
                    raise result
                consecutive = 0
                stage = "extract"
                stats = extract_fn(job)
                per_slide = (time.time() - t0) / (k + 1)
                eta_h = per_slide * (len(pending) - k - 1) / 3600
                log(f"{tag}: {stats['n_tiles']} tiles, {stats['tiles_per_s']} tiles/s, ETA {eta_h:.1f} h")
                if stats.get("mask_fraction", 0.0) > MASK_FRACTION_WARN:
                    log(f"{tag}: warning: the tissue mask covers {100 * stats['mask_fraction']:.0f} % of the "
                        f"mask-level image (over {100 * MASK_FRACTION_WARN:.0f} %): check that glass was not taken "
                        "for tissue (cm qc-tissue precision, the contact sheet)")
                summary.done += 1
            except Exception as e:  # recorded and skipped; KeyboardInterrupt still stops the run
                summary.failed += 1
                _record_failure(failures_csv, job.slide_id, stage, e)
                log(f"{tag}: FAILED at {stage}: {e!r}")
                if stage == "download":
                    consecutive += 1
                    if consecutive >= max_consecutive_failures:
                        stop = (f"{consecutive} downloads failed in a row: stopping the run. Check the disk space "
                                f"and {failures_csv.name}; the same command resumes the run.")
            # Reached only after a success or an Exception: on Ctrl-C the downloaded slide (and its sidecar) stays
            # for the rerun. A kept slide loses only its sidecar.
            if job.slide_id not in keep_ids:
                job.local_path.unlink(missing_ok=True)
            sidecar_path(job.local_path).unlink(missing_ok=True)
            if stop:
                break
    if stop:
        log(stop)
    log(f"done {summary.done}, skipped {summary.skipped}, failed {summary.failed}")
    if stop:
        raise RunStopped(stop)
    return summary
