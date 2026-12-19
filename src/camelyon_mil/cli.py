"""The `cm` command."""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import statistics
import urllib.error
from datetime import UTC, datetime

from .config import NUM_WORKERS, TUMOR_108_MD5, project_paths

KEEP = frozenset({"tumor_108"})   # the benchmark slide stays on disk


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cm", description="CAMELYON MIL pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("metadata", help="list the bucket, download the label files, build and check the manifest")
    ex = sub.add_parser("extract", help="download slides and extract features")
    ex.add_argument("--set", choices=["c16", "c17"], required=True)
    pick = ex.add_mutually_exclusive_group()
    pick.add_argument("--pilot", action="store_true", help="20 CAMELYON16 slides: 8 normal, 8 tumour, 4 test")
    pick.add_argument("--only", nargs="+", default=None)
    ex.add_argument("--workers", type=int, default=NUM_WORKERS)
    ex.add_argument("--fetch", choices=["range", "whole"], default="range",
                    help="range: fetch only the bytes extraction reads (docs/notes/range-reads.md; default); "
                         "whole: download each whole slide and check its MD5")
    sub.add_parser("smoke", help="extract data/slides/tumor_108.tif without downloading")
    qt = sub.add_parser("qc-tissue", help="Dice against the official CAMELYON16 masks, plus a contact sheet")
    qt.add_argument("--only", nargs="+", default=None)
    qa = sub.add_parser("qc-augment", help="gallery: raw, Macenko and HED views for one slide")
    qa.add_argument("slide_id", nargs="?", default="tumor_108")
    return ap


def _logger(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


class _ForwardHandler(logging.Handler):
    """Sends the package's log records (e.g. the downloader's outage warnings) to a run's log function."""

    def __init__(self, log):
        super().__init__(logging.INFO)
        self._log = log

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._log(f"{record.levelname.lower()}: {record.getMessage()}")
        except Exception:
            self.handleError(record)


@contextlib.contextmanager
def _forward_package_logs(log):
    logger = logging.getLogger("camelyon_mil")
    handler, old_level = _ForwardHandler(log), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def _encoders():
    from .encoders import PhikonV2, ResNet50Trunc
    from .extract import code_commit
    code_commit()                         # stamp the code as it was at start, before the long run
    return {"phikon": PhikonV2(), "resnet50": ResNet50Trunc()}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "extract" and args.pilot and args.set != "c16":
        parser.error("--pilot picks CAMELYON16 slides: use it with --set c16")
    paths = project_paths()

    if args.cmd == "metadata":
        from .bucket import fetch_metadata
        from .manifest import build_and_write
        fetch_metadata(paths)
        problems = build_and_write(paths)
        print("\n".join(problems) if problems else "counts OK")
        return 1 if problems else 0

    if args.cmd == "extract":
        from .manifest import read_records
        from .runner import RunStopped, extract_job, pilot_ids, plan_jobs, run_jobs
        records = read_records(paths.manifest)
        only = pilot_ids(records) if args.pilot else (set(args.only) if args.only else None)
        try:
            jobs = plan_jobs(records, paths, args.set, only)
        except ValueError as e:                   # unknown --only IDs
            parser.error(str(e))
        from .fetch import Prefetcher
        from .sparse import fetch_sparse, sidecar_path
        if args.fetch == "range":
            prefetch = functools.partial(Prefetcher, download_fn=fetch_sparse)
        else:
            prefetch = Prefetcher
            for j in jobs:                        # a sidecar left by a range run would mislabel the whole file
                sidecar_path(j.local_path).unlink(missing_ok=True)
        encoders = _encoders()
        run_one = functools.partial(extract_job, encoders=encoders, workers=args.workers)
        log = _logger(paths.logs / f"extract-{args.set}.log")
        with _forward_package_logs(log):
            log(f"fetch mode: {args.fetch} ("
                + ("only the bytes extraction reads, MD5 not checked; docs/notes/range-reads.md)"
                   if args.fetch == "range" else "whole slides, MD5 checked)"))
            try:
                summary = run_jobs(jobs, run_one, paths.logs / f"failures-{args.set}.csv", log=log, keep_ids=KEEP,
                                   prefetch_fn=prefetch)
            except RunStopped:
                return 3                          # already logged: why, and that the same command resumes
        return 0 if summary.failed == 0 else 1

    if args.cmd == "smoke":
        from .extract import ExtractOptions, extract_slide
        out = paths.features / "smoke" / "tumor_108.h5"
        out.unlink(missing_ok=True)
        stats = extract_slide(paths.slides / "tumor_108.tif", "tumor_108", out, _encoders(),
                              ExtractOptions(with_views=True, keep_jpeg=True),
                              extra_attrs={"md5": TUMOR_108_MD5})
        print(json.dumps(stats, indent=1))
        return 0

    if args.cmd == "qc-tissue":
        from .bucket import download_small
        from .qc import contact_sheet, official_mask_key, tissue_dice
        from .store import is_complete
        h5s = sorted(p for p in (paths.features / "c16").glob("*.h5") if is_complete(p))
        if args.only:
            if missing := sorted(set(args.only) - {p.stem for p in h5s}):
                parser.error(f"no complete CAMELYON16 feature file for: {', '.join(missing)}")
            h5s = [p for p in h5s if p.stem in set(args.only)]
        if not h5s:
            print(f"no complete slides in {paths.features / 'c16'}: run `cm extract --set c16` first")
            return 1
        rows, skipped = [], []
        for p in h5s:
            official = paths.qc / "official_masks" / f"{p.stem}_tissue.tif"
            try:
                if not official.exists():
                    download_small(official_mask_key(p.stem), official)
            except OSError as e:                  # HTTPError (e.g. 404), URLError (network), local errors
                reason = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else repr(e)
                print(f"{p.stem}: no official mask ({reason}), skipped")
                skipped.append(p.stem)
                continue
            rows.append((p.stem, tissue_dice(p, official)))
        (paths.qc / "tissue_dice.csv").parent.mkdir(parents=True, exist_ok=True)
        with open(paths.qc / "tissue_dice.csv", "w") as f:
            f.write("slide_id,dice\n" + "".join(f"{s},{d:.4f}\n" for s, d in rows))
        sheet = contact_sheet(h5s, paths.qc / "contact_sheet_c16.png")
        if rows:
            d = [x for _, x in rows]
            print(f"{len(d)} slides: median Dice {statistics.median(d):.3f}, min {min(d):.3f} "
                  f"({min(rows, key=lambda r: r[1])[0]})")
        if skipped:
            print(f"skipped {len(skipped)} slides without an official mask: {', '.join(skipped)}")
        print(f"contact sheet: {sheet}")
        return 0

    if args.cmd == "qc-augment":
        from .qc import augmentation_sheet
        out = augmentation_sheet(paths.slides / f"{args.slide_id}.tif", args.slide_id,
                                 paths.qc / f"augment_{args.slide_id}.png")
        print(out)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
