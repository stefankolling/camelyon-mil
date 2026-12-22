"""A first look at the slides before extraction (spec §4.5, checks 3–5).

`cm probe --set <set>` fetches, per slide, its TIFF metadata; for CAMELYON17 also every page from the tissue-mask
level down (sparse.fetch_coarse: about 1 % of the file, into a sparse copy deleted at once). It keeps:
- data/qc/probe/<set>/<id>.json: the scanner metadata (as SlideReader.metadata gives it), the levels, the TIFF pages
  (size, tiling, compression, a hash of the JPEG tables), the bytes fetched, and for CAMELYON17 the tissue mask's
  level, µm/px and mask_fraction. Written last: a JSON of the current PROBE_VERSION means the slide is done;
- data/qc/probe/c17/<id>.npz: `thumb` (the mask-level image, RGB) and `mask` (config.MASK_METHOD's tissue mask),
  the same arrays a feature file holds.
CAMELYON16's feature files already hold the images, so its probe reads the metadata only: check 3 compares the
scanners of the two datasets."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openslide

from . import fetch, slide
from .bucket import object_url
from .config import MASK_METHOD, MAX_CONSECUTIVE_DOWNLOAD_FAILURES, Paths
from .manifest import SlideRecord
from .sparse import fetch_coarse
from .tissue import MaskLevelError, mask_level, mask_level_image, tissue_mask

PROBE_VERSION = 1


def probe_dir(paths: Paths, dataset: str) -> Path:
    return paths.qc / "probe" / dataset


def is_probed(out_dir: Path, slide_id: str, coarse: bool) -> bool:
    """The slide's JSON is of the current PROBE_VERSION, was made in a mode that covers `coarse` (a coarse JSON
    serves a metadata probe too, not the reverse) and, for a coarse probe whose pages were fetched, its image is
    there."""
    try:
        info = json.loads((out_dir / f"{slide_id}.json").read_text())
    except (OSError, ValueError):
        return False
    if info.get("probe_version") != PROBE_VERSION:
        return False
    if coarse and not info.get("coarse"):
        return False                              # a metadata-only probe has no pages from the mask level down
    return not (coarse and info.get("thumb")) or (out_dir / f"{slide_id}.npz").exists()


class ProbeMaskError(RuntimeError):
    """A probe image was made with a tissue mask other than config.MASK_METHOD."""


def check_mask_method(out_dir: Path, slide_id: str) -> None:
    """The reader rule for probe images (spec §4.5, as features.feature_files is for feature files): a slide's probe
    image is read only if its JSON says it was made with config.MASK_METHOD. Raises ProbeMaskError otherwise; a slide
    with no image is not checked."""
    info = json.loads((out_dir / f"{slide_id}.json").read_text())
    if info.get("thumb") and (method := info.get("mask_method")) != MASK_METHOD:
        raise ProbeMaskError(f"{out_dir / (slide_id + '.json')}: the probe image was made with tissue mask "
                             f"{method or 'not recorded'}, not {MASK_METHOD}: probe the slide again "
                             "(remove its JSON and npz, then `cm probe`)")


def load_image(out_dir: Path, slide_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The probe image and mask of a slide; ProbeMaskError if made with another tissue mask (check_mask_method)."""
    check_mask_method(out_dir, slide_id)
    with np.load(out_dir / f"{slide_id}.npz") as z:
        return z["thumb"], z["mask"]


def _atomic(path: Path, write: Callable[[object], None], mode: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, mode) as f:
            write(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _pages(part: Path) -> list[dict]:
    import tifffile

    out = []
    with tifffile.TiffFile(part) as tf:
        for p in tf.pages:
            jt = p.jpegtables
            out.append({"width": int(p.imagewidth), "height": int(p.imagelength), "tiled": bool(p.is_tiled),
                        "tile": [int(p.tilewidth), int(p.tilelength)] if p.is_tiled else None,
                        "compression": int(p.compression), "photometric": int(p.photometric),
                        "jpegtables": hashlib.sha1(bytes(jt)).hexdigest()[:12] if jt else None})
    return out


def probe_slide(rec: SlideRecord, out_dir: Path, *, coarse: bool, url: str | None = None,
                policy: fetch.NetPolicy | None = None, cancel: threading.Event | None = None,
                n_streams: int = 4) -> dict:
    """Probe one slide (the module docstring) and return what its JSON holds. Fetch and parse errors propagate; the
    sparse copy is deleted whatever happens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / ".parts" / f"{rec.slide_id}.tif.part"
    npz = out_dir / f"{rec.slide_id}.npz"
    npz.unlink(missing_ok=True)                   # never left over from an earlier attempt
    info: dict = {"slide_id": rec.slide_id, "dataset": rec.dataset, "center": rec.center,
                  "probe_version": PROBE_VERSION, "coarse": coarse}
    try:
        remote, layout, reason = fetch_coarse(url or object_url(rec.key), part, expected_size=rec.size,
                                              coarse=coarse, cancel=cancel, policy=policy, n_streams=n_streams)
        info.update(size=remote.size, etag=remote.etag, bytes_fetched=remote.bytes_fetched,
                    n_requests=remote.n_requests, bigtiff=layout.bigtiff, pages=_pages(part))
        try:
            reader = slide.open_slide(part)
        except (ValueError, openslide.OpenSlideError) as e:   # the open failed: no µm/px, or OpenSlide refused it
            info["open_error"] = str(e)
            reader = None
        if reader is not None:
            with contextlib.closing(reader):
                info.update(metadata=reader.metadata(), mpp0=reader.mpp0, mpp0_y=reader.mpp0_y,
                            level_dimensions=[list(d) for d in reader.level_dimensions],
                            level_downsamples=list(reader.level_downsamples))
                if coarse and reason is None:
                    try:
                        thumb, mask_mpp = mask_level_image(reader)
                    except MaskLevelError as e:
                        reason = str(e)
                    else:
                        mask = tissue_mask(thumb)
                        _atomic(npz, lambda f: np.savez_compressed(f, thumb=thumb, mask=mask), "wb")
                        info.update(mask_level=mask_level(reader), mask_mpp=mask_mpp, mask_method=MASK_METHOD,
                                    mask_fraction=float(mask.mean()))
        info["coarse_reason"] = reason
        info["thumb"] = npz.exists()
    finally:
        part.unlink(missing_ok=True)
    _atomic(out_dir / f"{rec.slide_id}.json", lambda f: f.write(json.dumps(info, indent=1)), "w")
    return info


@dataclass(frozen=True)
class ProbeSummary:
    done: int
    skipped: int
    failed: int
    stopped: bool          # the run stopped early: the same command resumes once the cause is fixed
    stop_reason: str = ""  # "network" (outage over budget) or "failures in a row" (the bucket or the disk)


# Errors from talking to the bucket or writing the local disk, which the breaker counts (as runner.py does). A
# slide's own content (not a TIFF, OpenSlide refuses it, a size mismatch) repeats on every attempt: listed, not counted.
_BREAKER_ERRORS = (fetch.LocalFileError, fetch.BadResponse, OSError)


def drop_no_image(records: list[SlideRecord], out_dir: Path) -> list[str]:
    """Remove the JSON and npz of every slide of `records` whose coarse probe has no image (`thumb` false and a
    `coarse_reason`), so that the next run probes it again, e.g. after the layout code that failed on it was fixed.
    Returns the slide ids."""
    dropped = []
    for r in records:
        try:
            info = json.loads((out_dir / f"{r.slide_id}.json").read_text())
        except (OSError, ValueError):
            continue
        if info.get("coarse") and not info.get("thumb") and info.get("coarse_reason"):
            (out_dir / f"{r.slide_id}.json").unlink()
            (out_dir / f"{r.slide_id}.npz").unlink(missing_ok=True)
            dropped.append(r.slide_id)
    return dropped


def run_probe(records: list[SlideRecord], out_dir: Path, *, coarse: bool, jobs: int = 4,
              url_for: Callable[[SlideRecord], str] | None = None, policy: fetch.NetPolicy | None = None,
              log: Callable[[str], None] = print, redo_no_image: bool = False) -> ProbeSummary:
    """Probe every record not probed yet, `jobs` slides at a time, those that failed in the last run last. The
    caller holds the set's lock (as `cm probe` does): leftover sparse copies in out_dir/.parts are removed first.

    out_dir/failures.csv lists the slides whose most recent attempt failed and that are still not probed: rows of
    the previous file are kept, except those of slides now probed or attempted in this run, and this run's failures
    are added. It is written however the run ends. A slide cancelled by a stop was not attempted. A network outage
    over budget, or MAX_CONSECUTIVE_DOWNLOAD_FAILURES bucket or disk errors in a row (_BREAKER_ERRORS; only slides
    not in the previous failures.csv count, and only their successes reset the count), stops the run. Slides done
    are skipped, so the same command resumes.

    redo_no_image (`--redo-no-image`, coarse probes): first drop_no_image, so that the slides whose JSON exists but
    holds no image (`thumb` false, a `coarse_reason`) are probed again."""
    shutil.rmtree(out_dir / ".parts", ignore_errors=True)
    if redo_no_image and coarse and (dropped := drop_no_image(records, out_dir)):
        log(f"--redo-no-image: probing {len(dropped)} slides again that had no image")
    previous = _read_failures(out_dir / "failures.csv", log)
    todo = sorted((r for r in records if not is_probed(out_dir, r.slide_id, coarse)),
                  key=lambda r: r.slide_id in previous)           # stable: the slides never tried come first
    cancel = threading.Event()
    done, run_failures, attempted = 0, {}, set()
    url_for = url_for or (lambda r: object_url(r.key))
    lock = threading.Lock()
    streak = 0                                    # bucket or disk errors in a row; under the lock
    stop: tuple[str, str] | None = None           # (reason, last error), set once, under the lock

    def trip(reason: str, detail: str) -> None:
        nonlocal stop
        with lock:
            if stop is None:
                stop = (reason, detail)
        cancel.set()

    def attempt(r: SlideRecord) -> dict:
        nonlocal streak
        if cancel.is_set():
            raise fetch.DownloadCancelled(r.slide_id)    # not started: no request is made
        try:
            info = probe_slide(r, out_dir, coarse=coarse, url=url_for(r), policy=policy, cancel=cancel)
        except fetch.NetworkUnavailable as e:
            trip("network", str(e))               # before this worker takes the next slide
            raise
        except fetch.DownloadCancelled:
            raise
        except _BREAKER_ERRORS as e:
            if r.slide_id in previous:
                raise                             # failed last run too: listed, but a per-slide 404 repeats
            with lock:
                streak += 1
                count = streak
            if count >= MAX_CONSECUTIVE_DOWNLOAD_FAILURES:
                trip("failures in a row", f"{count} failures in a row: {e!r}")
            raise
        # any other exception (a slide's own: not a TIFF, OpenSlide refuses it) leaves through no except above:
        # listed by the caller, neither counted nor resetting
        if r.slide_id not in previous:
            with lock:
                streak = 0
        return info

    def record_failure(r: SlideRecord, e: Exception) -> None:
        attempted.add(r.slide_id)
        run_failures[r.slide_id] = repr(e)
        log(f"{r.slide_id}: failed: {e!r}")

    def log_stop() -> None:
        if stop is not None:
            reason, detail = stop
            log(f"stopping after {detail}; the same command resumes" if reason == "failures in a row"
                else f"stopping: {detail}. The same command resumes; done slides are skipped.")

    ex = ThreadPoolExecutor(max_workers=max(1, jobs))
    futs: dict = {}
    try:
        futs = {ex.submit(attempt, r): r for r in todo}
        for fut in as_completed(futs):
            if fut.cancelled():
                continue
            r = futs[fut]
            try:
                info = fut.result()
            except (fetch.NetworkUnavailable, fetch.DownloadCancelled):
                continue                          # stopped: not attempted
            except Exception as e:                # one slide's problem: listed, and the run goes on
                record_failure(r, e)
                continue
            attempted.add(r.slide_id)
            done += 1
            log(f"{r.slide_id}: {info['bytes_fetched'] / 1e6:.1f} MB of {info['size'] / 1e9:.2f} GB"
                + (f", mask fraction {info['mask_fraction']:.2f}" if "mask_fraction" in info else "")
                + (f", no image: {info['coarse_reason']}" if info.get("coarse_reason") else "")
                + f"  [{done + len(run_failures)}/{len(todo)}]")
        log_stop()                                # before failures.csv is written: a full disk keeps the reason
    except BaseException:
        cancel.set()                            # e.g. Ctrl-C: the threads stop at their next block
        log_stop()
        ex.shutdown(wait=True, cancel_futures=True)
        for fut, r in futs.items():               # what finished meanwhile was attempted
            if fut.done() and not fut.cancelled() and (e := fut.exception()) is not None \
                    and not isinstance(e, (fetch.NetworkUnavailable, fetch.DownloadCancelled)) \
                    and r.slide_id not in attempted:
                record_failure(r, e)
        raise
    else:
        ex.shutdown(wait=True)
    finally:
        keep = {sid: err for sid, err in previous.items()
                if sid not in attempted and not is_probed(out_dir, sid, coarse)}
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic(out_dir / "failures.csv", lambda f: _write_failures(f, {**keep, **run_failures}), "w")
    return ProbeSummary(done, len(records) - len(todo), len(run_failures), stop is not None,
                        stop[0] if stop is not None else "")


def _read_failures(path: Path, log: Callable[[str], None] = print) -> dict[str, str]:
    try:
        with open(path, newline="") as f:
            return {r["slide_id"]: r["error"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}
    except (OSError, KeyError, csv.Error, UnicodeDecodeError) as e:
        log(f"{path.name}: unreadable ({e!r}); starting it afresh")
        return {}


def _write_failures(f, rows: dict[str, str]) -> None:
    w = csv.DictWriter(f, fieldnames=["slide_id", "error"])
    w.writeheader()
    w.writerows({"slide_id": sid, "error": rows[sid]} for sid in sorted(rows))
