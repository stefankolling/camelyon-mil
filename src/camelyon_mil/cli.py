"""The `cm` command."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import functools
import json
import logging
import math
import os
import re
import statistics
import sys
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

from .config import NUM_WORKERS, TUMOR_108_MD5, project_paths

KEEP = frozenset({"tumor_108"})   # the benchmark slide stays on disk
_TRAINING_ID = re.compile(r"(?:normal|tumor)_\d+")


def _refusal(cmd: str, e: BaseException, kind: bool = False) -> int:
    """One line on stderr, `cm <cmd>: <message>` (with the error's type if kind), every CAMELYON16 training slide id
    masked as <slide>: an error of the explain or demo commands must not name a training slide beside the test
    slides. Returns 1."""
    msg = _TRAINING_ID.sub("<slide>", " ".join(str(e).split()))
    print(f"cm {cmd}: " + (f"{type(e).__name__}: " if kind else "") + msg, file=sys.stderr)
    return 1


def _f3(x) -> str:
    """x to 3 decimals; "n/a" for None or nan (a summary with nothing scored)."""
    return f"{x:.3f}" if isinstance(x, int | float) and math.isfinite(x) else "n/a"


class AlreadyRunning(RuntimeError):
    """Another process holds the lock of `cm extract --set <set>` (_single_instance)."""


@contextlib.contextmanager
def _single_instance(path: Path, what: str):
    """Hold an exclusive flock on `path` (data/logs/extract-<set>.lock) while the block runs, with this process's PID
    in the file; raise AlreadyRunning, naming the holder's PID, if another process holds it.

    Two runs of one set would fetch the same slides into the same `<id>.tif.part` and one would zero the bytes the
    other had fetched: tiles cut that way can decode silently, and a sparse copy has no MD5 to catch them. A stopped
    process (SIGSTOP) keeps the lock; the kernel releases it when the process ends, however it ends. On release the
    PID is cleared, but the file stays: deleting it would let a third run lock a new file while a second still holds
    the old one. docs/notes/power_guard.sh reads the PID from the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)      # not inherited by child processes (PEP 446)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pid = os.pread(fd, 64, 0).decode(errors="replace").strip() or "unknown"
            raise AlreadyRunning(f"another `{what}` is running (pid {pid}); it holds {path}. Let it finish or stop "
                                 "it, then run the command again: complete slides are skipped.") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
        try:
            yield
        finally:
            os.ftruncate(fd, 0)
    finally:
        os.close(fd)                                       # releases the lock


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cm", description="CAMELYON MIL pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("metadata", help="list the bucket, download the label files, build and check the manifest")
    ex = sub.add_parser("extract", help="download slides and extract features (one run per set at a time)")
    ex.add_argument("--set", choices=["c16", "c17"], required=True)
    pick = ex.add_mutually_exclusive_group()
    pick.add_argument("--pilot", action="store_true", help="20 CAMELYON16 slides: 8 normal, 8 tumour, 4 test")
    pick.add_argument("--only", nargs="+", default=None)
    ex.add_argument("--workers", type=int, default=NUM_WORKERS)
    ex.add_argument("--fetch", choices=["range", "whole"], default="range",
                    help="range: fetch only the bytes extraction reads (docs/notes/range-reads.md; default); "
                         "whole: download each whole slide and check its MD5")
    sub.add_parser("smoke", help="extract data/slides/tumor_108.tif without downloading")
    qt = sub.add_parser("qc-tissue", help="Dice, precision and recall against the official CAMELYON16 masks, "
                                          "plus a contact sheet")
    qt.add_argument("--only", nargs="+", default=None)
    qm = sub.add_parser("qc-tumour", help="annotated tumour of the CAMELYON16 train slides inside the tissue mask "
                                          "and the kept tiles (never a test annotation)")
    for q in (qt, qm):
        q.add_argument("--any-mask", action="store_true",
                       help="also read feature files made with another tissue mask (refused by default: the reader "
                            "rule), e.g. to compare the masks; the rows record each file's mask_method")
    qa = sub.add_parser("qc-augment", help="gallery: raw, Macenko and HED views for one slide")
    qa.add_argument("slide_id", nargs="?", default="tumor_108")
    pr = sub.add_parser("probe", help="before extraction: each slide's metadata, and for c17 its tissue-mask level "
                                      "(about 1 %% of the file; data/qc/probe/<set>/)")
    pr.add_argument("--set", choices=["c16", "c17"], required=True)
    pr.add_argument("--only", nargs="+", default=None)
    pr.add_argument("--jobs", type=int, default=4, help="slides probed at a time")
    pr.add_argument("--redo-no-image", action="store_true",
                    help="probe again the slides whose JSON exists but holds no image (thumb false, a coarse_reason): "
                         "removes their JSON and npz first (--set c17)")
    sub.add_parser("qc-hospitals", help="check 3: the scanner signature of each centre, and which CAMELYON17 "
                                        "centres match a CAMELYON16 one (needs `cm probe` of both sets)")
    sub.add_parser("qc-overlap", help="check 4: near-duplicate slides across CAMELYON16 and CAMELYON17, by a two-stage "
                                      "registration score (coarse for every pair, band-passed for the best; needs "
                                      "`cm probe --set c17`)")
    qc = sub.add_parser("qc-contact", help="check 5: contact sheets of the probe images with the tissue-mask outline "
                                           "(CAMELYON17: 100 slides a page, data/qc/contact_sheet_c17_<n>.png)")
    qc.add_argument("--set", choices=["c17"], required=True)
    sub.add_parser("qc-cases", help="check 4b: CAMELYON16 test slides that share a pathology case number with another "
                                    "slide (from the probes' scanner metadata; writes no case number and no "
                                    "training slide id)")
    sub.add_parser("split", help="draw the CAMELYON17 patient split once (docs/data/c17_split.csv; needs "
                                 "docs/data/c17_duplicates.csv)")
    qg = sub.add_parser("qc-glass", help="check 5: tinted glass the tissue mask takes for tissue, on every "
                                         "CAMELYON16 feature file and CAMELYON17 probe image")
    qg.add_argument("--jobs", type=int, default=4)
    tr = sub.add_parser("train", help="train the MIL arms: stratified 5-fold CV on the CAMELYON16 training slides")
    tr.add_argument("--arm", choices=["M", "A-raw", "A-mac", "B-mean", "B-r50", "all"], required=True)
    tr.add_argument("--max-epochs", type=int, default=None, help="at least 1 (default: the SAP's 200)")
    tr.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    tr.add_argument("--force", action="store_true", help="overwrite an existing runs/<arm>/; a crash mid-arm leaves a "
                    "partial runs/<arm>/, so rerun with --force")
    arms = ["M", "A-raw", "A-mac", "B-mean", "B-r50", "all"]
    ad = sub.add_parser("adapt", help="recalibrate and fine-tune the trained arms on the CAMELYON17 adaptation "
                                      "slides, less any recorded technical failure (writes runs/<arm>/recal*.json "
                                      "and ft_fold*.pt)")
    pd = sub.add_parser("predict", help="write the frozen predictions runs/predictions/<arm>.csv and .json, on the "
                                        "CPU (no labels; prints counts only)")
    for q in (ad, pd):
        q.add_argument("--arm", choices=arms, required=True)
        q.add_argument("--force", action="store_true", help="overwrite the existing outputs")
    ad.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto",
                    help="the fine-tuning device; the logits the recalibrations are fitted on are computed on the CPU, "
                         "as `cm predict` computes them (deviations entry 9)")
    pd.add_argument("--device", choices=["auto", "cpu", "mps"], default=None,
                    help="ignored: the frozen predictions are always computed on the CPU (deterministic; deviations "
                         "entry 9)")
    sub.add_parser("frozen-files", help="list the files stamp 2 freezes, one path per line: every arm's models, "
                                        "thresholds and adaptation files, and the predictions (refuses an incomplete "
                                        "arm, and files that are not one chain: thresholds from oof.csv, "
                                        "recalibrations from the c17-adapt predictions, a spot re-score); for "
                                        "`cm stamp stamp2 $(cm frozen-files)`")
    ev = sub.add_parser("evaluate", help="the SAP's evaluation, once, after stamp 2: the gate, then H1, H2 and every "
                                         "analysis (writes runs/results/)")
    ev.add_argument("--allow-code-change", metavar="REASON", default=None,
                    help="run although the evaluation code (every package module `cm evaluate` runs) differs "
                         "from stamp 2's commit, or an untracked module sits beside it; recorded as a deviation")
    ev.add_argument("--n-boot", type=int, default=None,
                    help="bootstrap resamples (default: the SAP's 10,000); for tests and dry runs only, and recorded")
    ev.add_argument("--force", metavar="REASON", default=None,
                    help="run again over runs/results/results.json: the earlier results are kept and the rerun "
                         "recorded with its reason")
    em = sub.add_parser("explain-maps", help="after stamp 2: per-tile contributions of model M's fold models, a "
                                             "contribution map and a tile gallery per CAMELYON16 test slide, and the "
                                             "morphology clusters (writes runs/explain/; label-free)")
    em.add_argument("--arm", choices=["M"], default="M", help="SAP §7.7 explains model M only")
    sub.add_parser("explain-eval", help="after stamp 2 and `cm evaluate`: download the CAMELYON16 test annotations of "
                                        "the positive slides (network), then the localisation, the deletion test and "
                                        "the error-review sheets (writes runs/explain/)")
    sub.add_parser("report", help="after `cm evaluate` and the explain commands (and stamp 2): write docs/figures/ and "
                                  "docs/results.md from the result files; a missing input leaves its section out")
    sub.add_parser("demo-assets", help="after `cm package`, `cm explain-maps` and `cm evaluate` (and stamp 2): "
                                       "build release/space/, a static Hugging Face Space folder (index.html) with the "
                                       "test-slide assets, the model and the Gradio demo to run locally (not uploaded)")
    sub.add_parser("package", help="after stamp 2 (the gate), `cm adapt` and ideally `cm evaluate`: build "
                                   "release/model-m/ (safetensors, config.json, model card, inference.py); local only")
    sub.add_parser("data-report", help="write docs/data-validation.md from the outputs of the data checks")
    st = sub.add_parser("stamp", help="hash files into stamps/<name>/MANIFEST.txt and time-stamp it with "
                                      "OpenTimestamps (sends one SHA-256 to the public calendars)")
    st.add_argument("name")
    st.add_argument("files", nargs="+")
    st.add_argument("--no-ots", action="store_true", help="write the manifest only, without the network")
    sv = sub.add_parser("stamp-verify", help="recompute the hashes of a stamp's files; show its proof")
    sv.add_argument("name")
    su = sub.add_parser("stamp-upgrade", help="fetch the Bitcoin-anchored proof of a stamp (hours after the stamp)")
    su.add_argument("name")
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


def _median_min(rows, field: str) -> tuple[float, float, str]:
    """(median, minimum, the slide with the minimum) of one field of qc.TissueAgreement over (slide_id, agreement)."""
    worst = min(rows, key=lambda r: getattr(r[1], field))
    return statistics.median(getattr(a, field) for _, a in rows), getattr(worst[1], field), worst[0]


def _download_reason(e: OSError) -> str:
    return f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else repr(e)


def _c16_feature_files(paths, any_mask: bool) -> list:
    """The CAMELYON16 feature files `cm qc-tissue` and `cm qc-tumour` read: through features.feature_files (the reader
    rule: a file that is incomplete or made with another tissue mask raises FeatureSetError). With --any-mask, the
    deliberate exception for comparing masks, every complete file directly in data/features/c16/, each other-mask file
    with a warning line; the CSV rows record each file's mask_method."""
    from .features import feature_files
    if not any_mask:
        return list(feature_files(paths, "c16").values())
    from .config import MASK_METHOD
    from .store import is_complete, read_attr
    h5s = sorted(p for p in (paths.features / "c16").glob("*.h5") if is_complete(p))
    for p in h5s:
        if (method := read_attr(p, "mask_method")) != MASK_METHOD:
            print(f"warning: {p.stem} was made with the tissue mask {method or 'none recorded'}, not {MASK_METHOD}: "
                  "included (--any-mask)")
    return h5s


def _qc_tumour(paths, any_mask: bool = False) -> int:
    """`cm qc-tumour`: tumour coverage of the complete CAMELYON16 train tumour slides (docs/notes/tissue-mask.md).
    Only tumor_NNN annotations are requested or read: qc.annotation_key and qc.read_annotation refuse any other."""
    from .bucket import download_small
    from .qc import AnnotationError, annotation_key, is_train_tumour, slide_tumour_coverage
    h5s = [p for p in _c16_feature_files(paths, any_mask) if is_train_tumour(p.stem)]
    if not h5s:
        print(f"no complete CAMELYON16 train tumour slides made with the current tissue mask in "
              f"{paths.features / 'c16'}: run `cm extract --set c16` first")
        return 1
    rows, skipped, unreadable = [], [], []
    for p in h5s:
        xml = paths.qc / "annotations" / f"{p.stem}.xml"
        try:
            if not xml.exists():
                download_small(annotation_key(p.stem), xml)
        except OSError as e:                      # HTTPError (e.g. 404), URLError (network), local errors
            print(f"{p.stem}: no annotation file ({_download_reason(e)}), skipped")
            skipped.append(p.stem)
            continue
        try:
            rows.append(slide_tumour_coverage(p, xml))
        except AnnotationError as e:              # the other slides are still measured and written
            print(f"{p.stem}: unreadable annotation ({e}), skipped")
            unreadable.append(p.stem)
    out = paths.qc / "tumour_coverage.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("slide_id,mask_method,lesions,tumour_mm2,pct_in_mask,pct_in_tiles,lesions_missed,lesions_unmeasured,"
                "lesions_excluded,lesions_excluded_missed\n")
        f.writelines(f"{r.slide_id},{r.mask_method},{r.lesions},{r.tumour_mm2:.4f},{r.pct_in_mask:.2f},"
                     f"{r.pct_in_tiles:.2f},{r.lesions_missed},{r.lesions_unmeasured},{r.lesions_excluded},"
                     f"{r.lesions_excluded_missed}\n" for r in rows)
    w = max([len("mask method")] + [len(r.mask_method) for r in rows])
    print(f"{'slide':10} {'mask method':{w}} {'lesions':>7} {'tumour mm²':>10} {'% in mask':>9} {'% in tiles':>10} "
          f"{'missed':>6} {'unmeasured':>10} {'excluded':>8} {'excl. missed':>12}")
    for r in rows:
        print(f"{r.slide_id:10} {r.mask_method:{w}} {r.lesions:7d} {r.tumour_mm2:10.3f} {r.pct_in_mask:9.1f} "
              f"{r.pct_in_tiles:10.1f} {r.lesions_missed:6d} {r.lesions_unmeasured:10d} {r.lesions_excluded:8d} "
              f"{r.lesions_excluded_missed:12d}")

    def per_slide(field):
        pairs = [(r.slide_id, getattr(r, field)) for r in rows if getattr(r, field)]
        return sum(k for _, k in pairs), (f" ({', '.join(f'{s}: {k}' for s, k in pairs)})" if pairs else "")

    (n_missed, missed), (n_unmeasured, unmeasured) = per_slide("lesions_missed"), per_slide("lesions_unmeasured")
    (n_excluded, excluded), (n_excluded_missed, excluded_missed) = (per_slide("lesions_excluded"),
                                                                    per_slide("lesions_excluded_missed"))
    no_area = [r.slide_id for r in rows if math.isnan(r.pct_in_tiles)]
    if rows:
        line = (f"{len(rows)} slides, {sum(r.lesions for r in rows)} lesions: {n_missed} missed{missed}, "
                f"{n_unmeasured} unmeasured{unmeasured}")
        if with_area := [r for r in rows if not math.isnan(r.pct_in_tiles)]:
            worst = min(with_area, key=lambda r: r.pct_in_tiles)
            line += f"; min {worst.pct_in_tiles:.1f} % of the tumour area in tiles ({worst.slide_id})"
        print(line)
    if n_excluded:
        print(f"{n_excluded} lesions lie wholly inside exclusions{excluded}, counted as tumour (the challenge's "
              "reference masks treat such lesions inconsistently): "
              + (f"{n_excluded_missed} touched by no kept tile{excluded_missed}" if n_excluded_missed
                 else "all touched by kept tiles"))
    if no_area:
        print(f"no annotated tumour to measure on {len(no_area)} slides: {', '.join(no_area)}")
    if skipped:
        print(f"skipped {len(skipped)} slides without an annotation file: {', '.join(skipped)}")
    if unreadable:
        print(f"skipped {len(unreadable)} slides with an unreadable annotation: {', '.join(unreadable)}")
    # The criterion (docs/notes/tissue-mask.md): every annotated lesion touched by a kept tile. A lesion or slide
    # that could not be measured would pass a count of the missed alone unseen, so it fails the criterion too. A
    # lesion wholly inside exclusions counts as tumour, as the reference masks disagree on such lesions: it fails
    # if no tile touches its own outline.
    not_measured = len(no_area) + len(skipped) + len(unreadable)
    if rows and not (n_missed or n_unmeasured or n_excluded_missed or not_measured):
        print(f"criterion met: all {sum(r.lesions for r in rows)} lesions on {len(rows)} slides are touched by a kept "
              f"tile (0 missed, 0 unmeasured, {n_excluded} wholly inside exclusions)")
    else:
        print(f"criterion NOT met: {n_missed} lesions missed, {n_unmeasured} unmeasured, {n_excluded_missed} inside "
              f"exclusions and touched by no tile, {not_measured} slides not measured")
    print(f"table: {out}")
    return 0


def _extract(args, parser, paths) -> int:
    """`cm extract`, run under the set's lock (_single_instance)."""
    from .features import failures_csv
    from .manifest import read_records
    from .runner import RunStopped, extract_job, pilot_ids, plan_jobs, run_jobs
    records = read_records(paths.manifest)
    only = pilot_ids(records) if args.pilot else (set(args.only) if args.only else None)
    try:
        jobs = plan_jobs(records, paths, args.set, only)
    except ValueError as e:                   # unknown --only IDs
        parser.error(str(e))
    encoders = _encoders()
    run_one = functools.partial(extract_job, encoders=encoders, workers=args.workers)
    log = _logger(paths.logs / f"extract-{args.set}.log")
    with _forward_package_logs(log):
        log(f"fetch mode: {args.fetch} ("
            + ("only the bytes extraction reads, MD5 not checked, kept slides whole; docs/notes/range-reads.md)"
               if args.fetch == "range" else "whole slides, MD5 checked)"))
        try:
            summary = run_jobs(jobs, run_one, failures_csv(paths, args.set), log=log, keep_ids=KEEP,
                               fetch_mode=args.fetch)
        except RunStopped:
            return 3                          # already logged: why, and that the same command resumes
    return 0 if summary.failed == 0 else 1


def _probe(args, parser, paths) -> int:
    """`cm probe`, run under the set's lock: 0 if every slide is probed, 1 if some failed (failures.csv), 3 if the
    run stopped early, for a network outage or failures in a row (the summary says which); the same command
    resumes once the cause is fixed."""
    from .manifest import read_records
    from .probe import probe_dir, run_probe
    records = [r for r in read_records(paths.manifest) if r.dataset == args.set]
    if args.only:
        if unknown := sorted(set(args.only) - {r.slide_id for r in records}):
            parser.error(f"not {args.set} slides: {', '.join(unknown)}")
        records = [r for r in records if r.slide_id in set(args.only)]
    log = _logger(paths.logs / f"probe-{args.set}.log")
    with _forward_package_logs(log):
        s = run_probe(records, probe_dir(paths, args.set), coarse=args.set == "c17", jobs=args.jobs, log=log,
                      redo_no_image=args.redo_no_image)
    log(f"probe {args.set}: done {s.done}, skipped {s.skipped}, failed {s.failed}"
        + (f", stopped: {s.stop_reason}" if s.stopped else ""))
    return 3 if s.stopped else (1 if s.failed else 0)


def _adapt_predict(args, paths) -> int:
    """cm adapt / cm predict: counts only, never a score or a label (SAP §6.6)."""
    from . import adapt, mil, predict
    names = [n for n in mil.TRAIN_ORDER if args.arm in ("all", n)]
    outputs = {"adapt": lambda n: [paths.runs / n / "recal.json", paths.runs / n / "ft_recal.json",
                                   paths.runs / n / "recal_per_hospital.json",
                                   *sorted((paths.runs / n).glob("ft_fold*.pt"))],
               "predict": lambda n: [paths.runs / "predictions" / f"{n}.csv",
                                     predict.companion_path(paths, n)]}[args.cmd]
    existing = [p for n in names for p in outputs(n) if p.exists()]
    if existing and not args.force:
        print(f"cm {args.cmd}: {existing[0]} already exists; use --force to overwrite", file=sys.stderr)
        return 1
    if args.cmd == "predict":
        ignored = f" (--device {args.device} ignored)" if args.device not in (None, "cpu") else ""
        print(f"cm predict: device cpu{ignored}")
        for n in names:
            predict.predict_arm(paths, mil.ARMS[n])
        return 0
    import torch
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("cm adapt: --device mps, but MPS is not available on this machine", file=sys.stderr)
        return 1
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"cm adapt: device {device} for the fine-tuning; device cpu for the logits the recalibrations are fitted on")
    for n in names:
        adapt.adapt_arm(paths, mil.ARMS[n], torch.device(device))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Runs a command. A feature file or probe image the reader rule refuses (FeatureSetError, ProbeMaskError) ends a
    qc-* command with one line, `cm: error: …`, on stderr and exit code 1, not a traceback."""
    from .features import FeatureSetError
    from .probe import ProbeMaskError

    try:
        return _main(argv)
    except (FeatureSetError, ProbeMaskError) as e:
        print("cm: error: " + " ".join(str(e).split()), file=sys.stderr)
        return 1


def _main(argv: list[str] | None) -> int:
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
        try:
            with _single_instance(paths.logs / f"extract-{args.set}.lock", f"cm extract --set {args.set}"):
                return _extract(args, parser, paths)
        except AlreadyRunning as e:
            print(f"cm extract: {e}", file=sys.stderr)
            return 2

    if args.cmd == "probe":
        try:
            with _single_instance(paths.logs / f"probe-{args.set}.lock", f"cm probe --set {args.set}"):
                return _probe(args, parser, paths)
        except AlreadyRunning as e:
            print(f"cm probe: {e}", file=sys.stderr)
            return 2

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
        from .qc import contact_sheet, official_mask_key, tissue_agreement
        from .store import read_attr
        h5s = _c16_feature_files(paths, args.any_mask)
        if args.only:
            if missing := sorted(set(args.only) - {p.stem for p in h5s}):
                parser.error(f"no complete CAMELYON16 feature file for: {', '.join(missing)}")
            h5s = [p for p in h5s if p.stem in set(args.only)]
        if not h5s:
            print(f"no complete slides made with the current tissue mask in {paths.features / 'c16'}: "
                  "run `cm extract --set c16` first")
            return 1
        rows, skipped, methods = [], [], {}
        for p in h5s:
            official = paths.qc / "official_masks" / f"{p.stem}_tissue.tif"
            try:
                if not official.exists():
                    download_small(official_mask_key(p.stem), official)
            except OSError as e:                  # HTTPError (e.g. 404), URLError (network), local errors
                print(f"{p.stem}: no official mask ({_download_reason(e)}), skipped")
                skipped.append(p.stem)
                continue
            rows.append((p.stem, tissue_agreement(p, official)))
            methods[p.stem] = read_attr(p, "mask_method") or "none"
        (paths.qc / "tissue_dice.csv").parent.mkdir(parents=True, exist_ok=True)
        with open(paths.qc / "tissue_dice.csv", "w") as f:
            f.write("slide_id,mask_method,dice,precision,recall\n"
                    + "".join(f"{s},{methods[s]},{a.dice:.4f},{a.precision:.4f},{a.recall:.4f}\n" for s, a in rows))
        sheet = contact_sheet(h5s, paths.qc / "contact_sheet_c16.png")
        if rows:
            (dm, dmin, dworst), (pm, pmin, pworst), (rm, rmin, rworst) = (
                _median_min(rows, f) for f in ("dice", "precision", "recall"))
            print(f"{len(rows)} slides: median Dice {dm:.3f}, min {dmin:.3f} ({dworst})")
            print(f"precision (ours inside the official mask): median {pm:.3f}, min {pmin:.3f} ({pworst}); "
                  f"recall (the official tissue we find): median {rm:.3f}, min {rmin:.3f} ({rworst})")
        if skipped:
            print(f"skipped {len(skipped)} slides without an official mask: {', '.join(skipped)}")
        print(f"contact sheet: {sheet}")
        return 0

    if args.cmd == "qc-tumour":
        return _qc_tumour(paths, args.any_mask)

    if args.cmd == "qc-augment":
        from .qc import augmentation_sheet
        out = augmentation_sheet(paths.slides / f"{args.slide_id}.tif", args.slide_id,
                                 paths.qc / f"augment_{args.slide_id}.png")
        print(out)
        return 0

    if args.cmd == "qc-hospitals":
        from .hospitals import FIELDS, run
        from .manifest import read_records
        slides, centres, matches = run(paths)
        want = {"c16": 0, "c17": 0}
        for r in read_records(paths.manifest):
            want[r.dataset] += 1
        got = {d: sum(s["dataset"] == d for s in slides) for d in want}
        if got != want:
            print(f"warning: probed {got}, the manifest has {want}: run `cm probe` for the rest")
        for c in centres:
            print(f"{c['dataset']} centre {c['center']}: {c['slides']} slides; "
                  + "; ".join(f"{f} {c[f] or '–'} ({100 * c[f + '_share']:.0f} %)" for f in FIELDS))
        for m in matches:
            print(f"c17 centre {m['c17_center']} vs c16 centre {m['c16_center']}: {m['fields_equal']}/{len(FIELDS)} "
                  f"fields equal" + (f"; differ: {m['differ']}" if m["differ"] else ""))
        print(f"tables: {paths.qc / 'hospital_centres.csv'}, {paths.qc / 'hospital_matches.csv'}")
        return 0

    if args.cmd == "qc-overlap":
        from .overlap import FINE_UM_PER_PX, MIN_SCORE, run
        s = run(paths)
        top = f"{s['top_score_other']:.3f}" if s["top_score_other"] is not None else "none"
        print(f"compared {s['c16']} and {s['c17']} slides; {s['refined']} pairs re-scored at "
              f"{FINE_UM_PER_PX:g} µm/px; {s['candidates']} candidates at score ≥ {MIN_SCORE:.2f}; "
              f"highest other {top}")
        if s["c17_missing"]:
            print(f"warning: {len(s['c17_missing'])} CAMELYON17 slides have no probe image: "
                  + ", ".join(s["c17_missing"][:20]) + (" …" if len(s["c17_missing"]) > 20 else ""))
        print(f"tables: {paths.qc / 'overlap_candidates.csv'}, {paths.qc / 'overlap_nearest.csv'}; "
              f"sheet: {paths.qc / 'overlap_pairs.png'}")
        return 0

    if args.cmd == "qc-contact":
        from .qc import c17_contact_sheets
        sheets = c17_contact_sheets(paths)
        print(f"{len(sheets)} contact sheets: {sheets[0].parent / 'contact_sheet_c17_<n>.png'}")
        return 0

    if args.cmd == "qc-cases":
        from .cases import run
        s = run(paths)
        print("slides with a case number: " + ", ".join(
            f"{g} {s['with_case'][g]} of {s['slides'][g]}" for g in s["slides"]))
        r = s["repeated"]
        print(f"cases repeated within CAMELYON16 train: {r['c16-train']}, within CAMELYON16 test: {r['c16-test']}, "
              f"across train and test: {r['train-test']}, across CAMELYON16 and CAMELYON17: {r['c16-c17']}")
        print(f"{s['shared_test']} CAMELYON16 test slides share a case with another slide; "
              f"table: {paths.qc / 'case_numbers.csv'}")
        return 0

    if args.cmd == "qc-glass":
        from .glass import run
        res = run(paths, jobs=args.jobs)
        rows = res["rows"]

        def _line(r):
            guard = f", guard {r['guard_mask_fraction']:.2f}" if r["tinted"] else ""
            return f"{r['slide_id']} (glass {r['glass']:.3f}, mask {r['mask_fraction']:.2f}{guard})"

        for ds in ("c16", "c17"):
            rs = [r for r in rows if r["dataset"] == ds]
            fl = [r for r in rs if r["flagged"]]
            print(f"{ds}: {len(rs)} slides, {len(fl)} flagged, {sum(bool(r['tinted']) for r in fl)} tinted: "
                  + ", ".join(_line(r) for r in fl[:30]) + (" …" if len(fl) > 30 else ""))
        if res["c17_missing"]:
            print(f"warning: {len(res['c17_missing'])} CAMELYON17 slides have no probe image: "
                  + ", ".join(res["c17_missing"][:20]) + (" …" if len(res["c17_missing"]) > 20 else ""))
        print(f"table: {paths.qc / 'glass.csv'}; sheet: {paths.qc / 'glass_flagged.png'}")
        return 0
    if args.cmd == "split":
        from collections import Counter

        from .split import SplitError, run
        try:
            rows = run(paths)
        except SplitError as e:
            print(f"cm split: {e}", file=sys.stderr)
            return 1
        by = Counter((r["center"], r["role"]) for r in rows)
        for c in sorted({r["center"] for r in rows}):
            print(f"centre {c}: " + ", ".join(f"{role} {by[(c, role)]}" for role in ("adaptation", "held-out",
                                                                                   "excluded")))
        print(f"split: {paths.docs_data / 'c17_split.csv'}; counts: {paths.meta / 'c17_split_counts.csv'}")
        return 0
    if args.cmd == "train":
        from . import mil
        if args.max_epochs is not None and args.max_epochs < 1:
            print("cm train: --max-epochs must be at least 1", file=sys.stderr)
            return 1
        names = list(mil.TRAIN_ORDER) if args.arm == "all" else [args.arm]
        existing = [n for n in names if (paths.runs / n).exists()]
        if existing and not args.force:
            print(f"cm train: {', '.join(str(paths.runs / n) for n in existing)} already exists; use --force to "
                  "overwrite", file=sys.stderr)
            return 1
        import torch
        device = args.device
        if device == "mps" and not torch.backends.mps.is_available():
            print("cm train: --device mps, but MPS is not available on this machine", file=sys.stderr)
            return 1
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"cm train: device {device}")
        epochs = mil.MAX_EPOCHS if args.max_epochs is None else args.max_epochs
        mil.train_arms(paths, names, torch.device(device), epochs)
        return 0
    if args.cmd in ("adapt", "predict"):
        return _adapt_predict(args, paths)
    if args.cmd == "frozen-files":
        from . import evaluate
        if problems := evaluate.check_frozen(paths):
            print("cm frozen-files: " + "; ".join(" ".join(p.split()) for p in problems), file=sys.stderr)
            return 1
        print("\n".join(evaluate.frozen_files(paths)))
        return 0
    if args.cmd == "evaluate":
        from . import evaluate
        try:
            results = evaluate.run(paths, allow_code_change=args.allow_code_change,
                                   n_boot=evaluate.N_BOOT if args.n_boot is None else args.n_boot,
                                   rerun_reason=args.force)
        except evaluate.EvaluationError as e:
            print("cm evaluate: " + " ".join(str(e).split()), file=sys.stderr)
            return 1
        print("\n".join(evaluate.decision_lines(results)))
        out = paths.runs / "results"
        print(f"wrote {out / 'results.json'} and {out / 'tables'}/")
        return 0
    if args.cmd == "explain-maps":
        from . import evaluate, explain
        from .features import FeatureSetError
        try:
            evaluate.check_stamp2(paths)
            res = explain.run(paths, args.arm)
        except evaluate.EvaluationError as e:
            return _refusal("explain-maps", e)
        except (FeatureSetError, FileNotFoundError, ValueError) as e:
            return _refusal("explain-maps", e, kind=True)
        print(f"{res['slides']} slides ({res['technical_failures']} recorded technical failures left out); clusters "
              f"from {res['cluster_tiles']} tiles, sizes {res['cluster_sizes']}")
        print(f"wrote {explain.explain_dir(paths)}/")
        return 0
    if args.cmd == "explain-eval":
        from . import evaluate, explain, qc
        from .features import FeatureSetError
        try:
            evaluate.check_stamp2(paths)
            res = explain.run_eval(paths)
        except (evaluate.EvaluationError, FileNotFoundError, qc.AnnotationError, urllib.error.HTTPError,
                FeatureSetError) as e:
            return _refusal("explain-eval", e, kind=True)
        loc, dele, err = res["localisation"], res["deletion"], res["error_review"]
        print(f"localisation: {loc['n_scored']} of {loc['n_positive']} positive slides in the median, tile AUC "
              f"median {_f3(loc['median'])} (IQR {_f3(loc['q1'])} to {_f3(loc['q3'])}); "
              f"{len(loc.get('separate') or {})} reported separately, {len(loc['no_tumour_tile'])} with no tumour "
              f"tile, {len(loc['annotation_missing'])} without an annotation, "
              f"{len(loc.get('annotation_unreadable') or {})} with an unreadable annotation, "
              f"{len(loc.get('technical_failure') or [])} technical failures")
        print(f"deletion test: {dele['n_slides']} true-positive slides")
        print(f"error review: {err['false_negatives']} false negatives, {err['false_positives']} false positives; "
              f"{len(res.get('technical_failures') or [])} c16-test technical failures left out")
        print(f"wrote {explain.explain_dir(paths)}/")
        return 0
    if args.cmd == "report":
        from . import evaluate, report
        try:
            res = report.run(paths)
        except evaluate.EvaluationError as e:
            print("cm report: " + " ".join(str(e).split()), file=sys.stderr)
            return 1
        print(f"wrote {res['results_md']} and {len(res['figures'])} figures in {res['results_md'].parent / 'figures'}/")
        return 0
    if args.cmd == "package":
        from . import evaluate, package
        try:
            out = package.run(paths)
        except (evaluate.EvaluationError, FileNotFoundError, ValueError) as e:
            print("cm package: " + " ".join(str(e).split()), file=sys.stderr)
            return 1
        print(f"wrote {out}/ ({len(list(out.iterdir()))} files); not uploaded")
        return 0
    if args.cmd == "demo-assets":
        from . import demo_assets, evaluate
        from .features import FeatureSetError
        try:
            out = demo_assets.run(paths)
        except (evaluate.EvaluationError, FileNotFoundError, ValueError, FeatureSetError) as e:
            return _refusal("demo-assets", e)
        mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
        summary = json.loads((out / "assets" / demo_assets.SUMMARY).read_text())
        print(f"wrote {out}/ ({summary['slides']} slides, {len(summary['technical_failures'])} c16-test technical "
              f"failures left out, {mb:.0f} MB); not uploaded")
        return 0
    if args.cmd == "data-report":
        from .validation import write_report
        print(f"wrote {write_report(paths)}")
        return 0
    if args.cmd in ("stamp", "stamp-verify", "stamp-upgrade"):
        from . import stamp
        try:
            if args.cmd == "stamp":
                print(f"wrote {stamp.create(paths.root, args.name, args.files, run_ots=not args.no_ots)}")
                return 0
            if args.cmd == "stamp-upgrade":
                return stamp.upgrade(paths.root, args.name)
            problems = stamp.verify(paths.root, args.name)
            print("\n".join(problems) if problems else f"stamp {args.name}: every file matches its hash")
            with contextlib.suppress(stamp.StampError):
                print(stamp.info(paths.root, args.name))
            return 1 if problems else 0
        except stamp.StampError as e:
            print(f"cm {args.cmd}: {e}", file=sys.stderr)
            return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
