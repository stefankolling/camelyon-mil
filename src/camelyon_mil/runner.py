"""Batch extraction over the manifest: prefetch, extract, delete; resumable and failure-tolerant."""
from __future__ import annotations

import contextlib
import csv
import dataclasses
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .bucket import object_url
from .config import Paths
from .extract import ExtractOptions, extract_slide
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


def extract_job(job: SlideJob, encoders: dict, workers: int, extract_fn: Callable[..., dict] = extract_slide) -> dict:
    """Extract one downloaded slide. The manifest MD5 goes into the HDF5 attrs."""
    return extract_fn(job.local_path, job.slide_id, job.out_path, encoders,
                      dataclasses.replace(job.options, num_workers=workers), extra_attrs={"md5": job.md5})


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
    with contextlib.closing(iter(prefetch_fn(items))) as fetched:   # an abort cancels running downloads at once
        for k, (_, result) in enumerate(fetched):
            job = pending[k]
            stage = "download"
            try:
                if isinstance(result, BaseException):
                    raise result
                stage = "extract"
                stats = extract_fn(job)
                per_slide = (time.time() - t0) / (k + 1)
                eta_h = per_slide * (len(pending) - k - 1) / 3600
                log(f"[{k + 1}/{len(pending)}] {job.slide_id}: {stats['n_tiles']} tiles, "
                    f"{stats['tiles_per_s']} tiles/s, ETA {eta_h:.1f} h")
                summary.done += 1
            except Exception as e:  # recorded and skipped; KeyboardInterrupt still stops the run
                summary.failed += 1
                _record_failure(failures_csv, job.slide_id, stage, e)
                log(f"[{k + 1}/{len(pending)}] {job.slide_id}: FAILED at {stage}: {e!r}")
            finally:
                if job.slide_id not in keep_ids:
                    job.local_path.unlink(missing_ok=True)
    log(f"done {summary.done}, skipped {summary.skipped}, failed {summary.failed}")
    return summary
