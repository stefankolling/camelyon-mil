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
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import fetch, slide
from .bucket import object_url
from .config import MASK_METHOD, Paths
from .manifest import SlideRecord
from .sparse import fetch_coarse
from .tissue import MaskLevelError, mask_level, mask_level_image, tissue_mask

PROBE_VERSION = 1


def probe_dir(paths: Paths, dataset: str) -> Path:
    return paths.qc / "probe" / dataset


def is_probed(out_dir: Path, slide_id: str, coarse: bool) -> bool:
    """The slide's JSON is of the current PROBE_VERSION and, for a coarse probe whose pages were fetched, its image
    is there."""
    try:
        info = json.loads((out_dir / f"{slide_id}.json").read_text())
    except (OSError, ValueError):
        return False
    if info.get("probe_version") != PROBE_VERSION:
        return False
    return not (coarse and info.get("thumb")) or (out_dir / f"{slide_id}.npz").exists()


def load_image(out_dir: Path, slide_id: str) -> tuple[np.ndarray, np.ndarray]:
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
        except ValueError as e:                   # no µm/px: the metadata the TIFF has is still in `pages`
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
    stopped: bool          # the network was gone for longer than the outage budget: the same command resumes


def run_probe(records: list[SlideRecord], out_dir: Path, *, coarse: bool, jobs: int = 4,
              url_for: Callable[[SlideRecord], str] | None = None, policy: fetch.NetPolicy | None = None,
              log: Callable[[str], None] = print) -> ProbeSummary:
    """Probe every record not probed yet, `jobs` slides at a time. A slide that fails is listed in
    out_dir/failures.csv (rewritten by each run: the slides that failed in it) and the run goes on; a network
    outage over budget stops the run. Slides done are skipped, so the same command resumes."""
    todo = [r for r in records if not is_probed(out_dir, r.slide_id, coarse)]
    cancel = threading.Event()
    done, failures, stopped = 0, [], False
    url_for = url_for or (lambda r: object_url(r.key))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = {ex.submit(probe_slide, r, out_dir, coarse=coarse, url=url_for(r), policy=policy, cancel=cancel): r
                for r in todo}
        try:
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    info = fut.result()
                except fetch.NetworkUnavailable as e:
                    if not stopped:
                        log(f"stopping: {e}. The same command resumes; done slides are skipped.")
                    stopped = True
                    cancel.set()
                except fetch.DownloadCancelled:
                    pass                          # stopped by the outage above
                except Exception as e:            # one slide's problem: listed, and the run goes on
                    failures.append({"slide_id": r.slide_id, "error": repr(e)})
                    log(f"{r.slide_id}: failed: {e!r}")
                else:
                    done += 1
                    log(f"{r.slide_id}: {info['bytes_fetched'] / 1e6:.1f} MB of {info['size'] / 1e9:.2f} GB"
                        + (f", mask fraction {info['mask_fraction']:.2f}" if "mask_fraction" in info else "")
                        + (f", no image: {info['coarse_reason']}" if info.get("coarse_reason") else "")
                        + f"  [{done + len(failures)}/{len(todo)}]")
        except BaseException:
            cancel.set()                          # e.g. Ctrl-C: the threads stop at their next block
            raise
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic(out_dir / "failures.csv", lambda f: _write_failures(f, failures), "w")
    return ProbeSummary(done, len(records) - len(todo), len(failures), stopped)


def _write_failures(f, rows: list[dict]) -> None:
    w = csv.DictWriter(f, fieldnames=["slide_id", "error"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["slide_id"]))
