"""The generated report (SAP §8): the figures of docs/figures/ and docs/results.md, from the result files alone.

`cm report` runs after `cm evaluate`, `cm explain-maps` and `cm explain-eval`. It calls evaluate.check_stamp2 first,
then reads only runs/results/results.json and tables/*.csv, runs/explain/ (explain.json, the CSVs, the maps and
galleries), the frozen predictions of model M (to rank the example slides), each arm's frozen runs/<arm>/
thresholds.json (the fold models' operating points, SAP §6.5), docs/data-validation.md and docs/data/c17_split.csv.
It computes no statistic: every number is copied from a result file, with its 95 % interval, n, and the dagger where
the interval is flagged (SAP §4.1). A section whose input is missing is left out with the reason "not run".

Blinding: the report names CAMELYON16 test slides only (the examples, the errors); it never names a training slide and
never prints a pathology case number. The examples are CAMELYON16 test slides, checked against the test-slide
pattern."""
from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import re
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import evaluate, mil
from .config import (
    DELETION_RATIO_MIN_RANDOM,
    ERROR_CATEGORIES,
    H1_ANCHOR,
    H2_ANCHOR,
    H2_CENTRES,
    N_BOOT,
    NOT_EXHAUSTIVELY_ANNOTATED,
    Paths,
)

DPI = 150
STAGES = evaluate.STAGES
MAIN = evaluate.MAIN
TEST_SLIDE = re.compile(r"^test_\d{3}$")
PACKAGES = ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "scikit-image", "h5py", "matplotlib", "pillow",
            "transformers")
FIGURES = ("roc_c16_test.png", "roc_c17_h2.png", "calibration_c17.png", "forest_adaptation.png", "forest_arms.png",
           "forest_hospitals.png", "deletion.png")
EXAMPLE_ROLES = ("tp1", "tp2", "fp", "fn")
SET_LABEL = {"c16-test": "C16-test", "c17-held": "C17-held", "c17-h2": "C17-H2 (centres 1, 3, 4)"}
FONT = 8                  # the smallest text of any figure, in points
CLUSTERS_PNG = "clusters.png"
DEVIATION_1 = "§6.6 (2) and (3)"      # the SAP section of deviation 1 (Firth), the first row of deviations.csv
# The deviations this report cites by number (docs/data/deviations.csv): a text each row's change contains, and the
# number it has there; the report looks the row up in results.json and falls back to the number.
DEVIATION_CITED = {"macenko": ("macenko_failed", 6), "adapt_failed": ("remaining adaptation slides", 7),
                   "ratio": ("ratio top/random", 10), "bias": ("share of the output bias", 11),
                   "test_114": ("test_114", 12)}
STAT_NAMES = {"auc": "AUC", "sens_triage": "sensitivity at the triage threshold",
              "spec_triage": "specificity at the triage threshold", "intercept": "calibration intercept",
              "slope": "calibration slope", "brier": "Brier score"}      # evaluate.ADAPT_STATS, for readers
STAGE_FIT = {"recalibrated": "recal.json (unadapted ensemble)", "fine-tuned": "ft_recal.json (fine-tuned ensemble)"}


ANCHOR_SOURCE = "Ehteshami Bejnordi et al., JAMA 2017"
BENCHMARK = "a benchmark, not a measurement in these hospitals (SAP §2.2)"


def h1_anchor_text(a: str) -> str:
    """The H1 anchor with its context: who measured it, on which slides, how (SAP §2.2)."""
    return (f"{a}, the AUC of the best of the 11 pathologists reading under time pressure, measured on the CAMELYON16 "
            f"test slides ({ANCHOR_SOURCE})")


def h2_anchor_text(a: str, c17: bool = True, also: str = "") -> str:
    """The H2 anchor with its context; beside CAMELYON17 results it is a benchmark, not a measurement there.
    `also` is a further SAP section to cite in the same parentheses as the benchmark's (SAP §2.2)."""
    bench = BENCHMARK.replace("(SAP §2.2)", f"(SAP §2.2, {also})") if also else BENCHMARK
    return (f"{a}, the panel mean: the mean AUC of the 11 pathologists reading under time pressure (the same panel as "
            f"the H1 anchor), measured on the CAMELYON16 test slides ({ANCHOR_SOURCE}); a pathologist without a time "
            f"limit reached an AUC of 0.966 in the same study"
            + (f"; for the CAMELYON17 hospitals {bench}" if c17 else ""))


class NotRun(Exception):
    """An input of a section or figure is missing: the section is left out, with this reason."""


class Unreadable(Exception):
    """An input is there but not as expected (a key or column missing): reported, never skipped silently."""


def unreadable(file: str, e: Exception) -> str:
    """'Unreadable: <file> lacks <key>' for a missing key; the error otherwise."""
    if isinstance(e, KeyError):
        return f"Unreadable: {file} lacks {e.args[0] if e.args else '?'}"
    return f"Unreadable: {file} is not in the expected shape ({type(e).__name__}: {' '.join(str(e).split())[:100]})"


SHAPE_ERRORS = (KeyError, TypeError, ValueError, AttributeError, IndexError, Unreadable)


def guarded(file: str, fn: Callable[[], list[str]]) -> list[str]:
    """fn()'s lines; "Not run: <reason>." if an input is missing; "Unreadable: ..." if it is malformed."""
    try:
        return fn()
    except NotRun as e:
        return [f"Not run: {e}.", ""]
    except Unreadable as e:
        return [f"Unreadable: {e}.", ""]
    except SHAPE_ERRORS as e:
        return [unreadable(file, e) + ".", ""]


# --- formatting ---------------------------------------------------------------------------------------------------

def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _f3(x: float) -> str:
    return f"{x:.3f}".replace("-", "−")      # a true minus sign: "(−0.542–−0.231)" stays readable


def est(s) -> str:
    """'0.912 (0.871–0.947)', with † where the summary is flagged; 'n/a' for a missing or undefined estimate."""
    if not isinstance(s, dict) or (p := _num(s.get("point"))) is None:
        return "n/a"
    lo, hi = _num(s.get("lo")), _num(s.get("hi"))
    text = _f3(p) if lo is None or hi is None else f"{_f3(p)} ({_f3(lo)}–{_f3(hi)})"
    return text + ("†" if s.get("flagged") else "")


def n_text(e) -> str:
    if not isinstance(e, dict) or e.get("n") is None:
        return "n/a"
    out = f"{e['n']}"
    if e.get("n_pos") is not None:
        out += f" ({e['n_pos']} pos, {e['n_neg']} neg)"
    return out


def _cell(v) -> str:
    return " ".join(str(v).split()).replace("|", "\\|")


def table(header: Sequence[str], rows: Sequence[Sequence]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return [*lines, ""]


def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def set_label(name: str) -> str:
    if name in SET_LABEL:
        return SET_LABEL[name]
    if m := re.fullmatch(r"(c16-test|c17-held)-centre(\d+)", name):
        c = m.group(2)
        return f"C16-test, centre {c}" if m.group(1) == "c16-test" else f"C17 centre {c}"
    return name


def _centres(results: dict, prefix: str) -> list[int]:
    sets = _g(results, "slide_level", MAIN, "unadapted") or {}
    return sorted(int(k.rsplit("centre", 1)[1]) for k in sets if k.startswith(f"{prefix}-centre"))


# --- inputs -------------------------------------------------------------------------------------------------------

@dataclass
class Ctx:
    paths: Paths
    gate: dict
    results: dict | None
    out: Path                 # docs/
    results_error: str | None = None

    @property
    def tables(self) -> Path:
        return self.paths.runs / "results" / "tables"

    @property
    def explain(self) -> Path:
        return self.paths.runs / "explain"

    def need_results(self) -> dict:
        if self.results is None:
            if self.results_error:
                raise Unreadable(f"runs/results/results.json {self.results_error}")
            raise NotRun("runs/results/results.json is missing")
        return self.results

    @property
    def flag_share(self) -> str:
        """The share of undefined resamples that flags an interval, as results.json records it
        (constants.UNDEFINED_FLAG_FRACTION)."""
        f = _num(_g(self.results, "constants", "UNDEFINED_FLAG_FRACTION"))
        return f"{100 * f:g} %" if f is not None else "the SAP's fraction"

    @property
    def flag_short(self) -> str:
        return f"† flagged: more than {self.flag_share} of resamples undefined (SAP §4.1)"

    @property
    def flag_text(self) -> str:
        """The † rule for the document."""
        share = self.flag_share
        return (f"† More than {share} of the bootstrap resamples were left out because the statistic was undefined in "
                "them; the interval is flagged as unreliable (SAP §4.1).")

    def csv(self, path: Path, need: Sequence[str] = ()) -> list[dict]:
        """The rows of a CSV; NotRun if it is missing, Unreadable (naming the file) if it lacks a column of need."""
        rel = path.relative_to(self.paths.root).as_posix()
        if not path.is_file():
            raise NotRun(f"{rel} is missing")
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if missing := [c for c in need if c not in (reader.fieldnames or [])]:
                raise Unreadable(f"{rel} lacks {missing[0]}")
            return list(reader)

    def thresholds(self, arm: str) -> dict:
        """runs/<arm>/thresholds.json; NotRun if it is missing."""
        p = self.paths.runs / arm / "thresholds.json"
        if not p.is_file():
            raise NotRun(f"runs/{arm}/thresholds.json is missing")
        try:
            d = json.loads(p.read_text())
        except ValueError:
            raise Unreadable(f"runs/{arm}/thresholds.json is not valid JSON") from None
        if not isinstance(d, dict):
            raise Unreadable(f"runs/{arm}/thresholds.json is not a JSON object")
        return d

    def deviation(self, key: str) -> int:
        """The number of a deviation this report cites (DEVIATION_CITED), as results.json lists the deviations."""
        needle, default = DEVIATION_CITED[key]
        devs = _g(self.results, "deviations")
        if isinstance(devs, list):
            for i, d in enumerate(devs):
                if isinstance(d, dict) and needle in str(d.get("change", "")):
                    return i + 1
        return default

    def explain_json(self) -> dict:
        p = self.explain / "explain.json"
        if not p.is_file():
            raise NotRun("runs/explain/explain.json is missing (cm explain-maps and cm explain-eval)")
        return json.loads(p.read_text())


def _load_results(paths: Paths) -> tuple[dict | None, str | None]:
    """(results, None); (None, None) if the file is missing; (None, reason) if it is not a JSON object."""
    p = paths.runs / "results" / "results.json"
    if not p.is_file():
        return None, None
    try:
        res = json.loads(p.read_text())
    except ValueError:
        return None, "is not valid JSON"
    return (res, None) if isinstance(res, dict) else (None, "is not a JSON object")


# --- figures ------------------------------------------------------------------------------------------------------

def _fig(w: float, h: float):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)


def anchor_lines(c17: bool) -> str:
    """The reference AUCs of a ROC figure, with their context (SAP §2.2)."""
    text = (f"Reference AUCs (SAP §2.2), measured on the CAMELYON16 test slides\n({ANCHOR_SOURCE}): "
            f"{H1_ANCHOR:.3f}, the best of 11 pathologists\nunder time pressure (H1 anchor); {H2_ANCHOR:.3f}, the "
            "panel mean (H2 anchor).")
    return text + ("\nOn CAMELYON17 they are a benchmark, not a measurement in these hospitals." if c17 else "")


def _anchor_text(ax, c17: bool = False) -> None:
    """The anchors, under the axes (below the x label), so they never cover a curve or the legend."""
    ax.text(0.0, -0.13, anchor_lines(c17), transform=ax.transAxes, ha="left", va="top", fontsize=FONT,
            linespacing=1.3)


def marks_flags(fn):
    """A figure builder that marks flagged estimates: its caption explains the mark (SAP §4.1)."""
    fn.marks_flags = True
    return fn


def reads(source: str):
    """The input a figure builder reads; a figure that cannot be drawn from it names it (_figure_line)."""
    def mark(fn):
        fn.source = source
        return fn
    return mark


def _flag_handle(ctx: Ctx, marker: str = ""):
    from matplotlib.lines import Line2D

    return Line2D([], [], color="C0", lw=0, marker=marker, ms=4, label=ctx.flag_short)


ROC_COLUMNS = ("arm", "stage", "set", "level", "fpr", "tpr")


def _roc_points(rows: list[dict], arm: str, stage: str, set_name: str, level: str = "slide"):
    pts = [(float(r["fpr"]), float(r["tpr"])) for r in rows
           if (r["arm"], r["stage"], r["set"], r["level"]) == (arm, stage, set_name, level)]
    return ([p[0] for p in pts], [p[1] for p in pts]) if pts else None


def _roc_axes(title: str, c17: bool = False):
    fig = _fig(5.2, 6.3 if c17 else 6.1)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="1 - specificity", ylabel="sensitivity", title=title)
    ax.set_aspect("equal")
    return fig, ax


@marks_flags
@reads("runs/results/results.json and runs/results/tables/roc_curves.csv")
def fig_roc_c16(ctx: Ctx, path: Path) -> None:
    res, rows = ctx.need_results(), ctx.csv(ctx.tables / "roc_curves.csv", ROC_COLUMNS)
    pts = _roc_points(rows, MAIN, "unadapted", "c16-test")
    if pts is None:
        raise NotRun("roc_curves.csv has no curve of M on C16-test")
    e = _g(res, "slide_level", MAIN, "unadapted", "c16-test") or {}
    fig, ax = _roc_axes("Model M on C16-test (unadapted)")
    ax.plot(*pts, color="C0", lw=1.6, label=f"M: AUC {est(e.get('auc'))}, n = {e.get('n')}")
    _anchor_text(ax)
    handles, labels = ax.get_legend_handles_labels()
    if "†" in labels[-1]:
        handles.append(_flag_handle(ctx))
    ax.legend(handles=handles, loc="lower right", fontsize=FONT)
    _save(fig, path)


@marks_flags
@reads("runs/results/results.json and runs/results/tables/roc_curves.csv")
def fig_roc_c17(ctx: Ctx, path: Path) -> None:
    res, rows = ctx.need_results(), ctx.csv(ctx.tables / "roc_curves.csv", ROC_COLUMNS)
    pts = _roc_points(rows, MAIN, "unadapted", "c17-h2")
    if pts is None:
        raise NotRun("roc_curves.csv has no curve of M on C17-H2")
    sl = _g(res, "slide_level", MAIN, "unadapted") or {}
    fig, ax = _roc_axes("Model M on C17-H2 (unadapted)", c17=True)
    for c in H2_CENTRES:
        p = _roc_points(rows, MAIN, "unadapted", f"c17-held-centre{c}")
        if p is not None:
            ax.plot(*p, lw=0.9, alpha=0.5, label=f"centre {c}: AUC {est(_g(sl, f'c17-held-centre{c}', 'auc'))}")
    e = sl.get("c17-h2") or {}
    ax.plot(*pts, color="C0", lw=1.8, label=f"C17-H2: AUC {est(e.get('auc'))}, n = {e.get('n')}")
    _anchor_text(ax, c17=True)
    handles, labels = ax.get_legend_handles_labels()
    if any("†" in lb for lb in labels):
        handles.append(_flag_handle(ctx))
    ax.legend(handles=handles, loc="lower right", fontsize=FONT)
    _save(fig, path)


@marks_flags
@reads("runs/results/tables/calibration_curves.csv")
def fig_calibration(ctx: Ctx, path: Path) -> None:
    rows = ctx.csv(ctx.tables / "calibration_curves.csv", ("arm", "stage", "set", "p", "observed", "lo", "hi",
                                                            "flagged"))
    fig = _fig(5.6, 5.2)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--", label="ideal")
    drawn = flagged_any = False
    for k, stage in enumerate(STAGES):
        rs = [r for r in rows if (r["arm"], r["stage"], r["set"]) == (MAIN, stage, "c17-held")]
        pts = [(float(r["p"]), _num(r["observed"]), _num(r["lo"]), _num(r["hi"])) for r in rs]
        pts = [t for t in pts if None not in t]
        if not pts:
            continue
        drawn = True
        x = [t[0] for t in pts]
        ax.plot(x, [t[1] for t in pts], color=f"C{k}", lw=1.4, label=stage)
        bad = [r for r in rs if r["flagged"] == "true" and _num(r["observed"]) is not None]
        if bad:
            ax.plot([float(r["p"]) for r in bad], [float(r["observed"]) for r in bad], "x", color=f"C{k}", ms=4)
            flagged_any = True
        ax.fill_between(x, [t[2] for t in pts], [t[3] for t in pts], color=f"C{k}", alpha=0.15, lw=0)
    if not drawn:
        raise NotRun("calibration_curves.csv has no curve of M on C17-held")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted probability", ylabel="observed proportion",
           title="Model M on C17-held: lowess calibration, 95 % bands")
    handles, _ = ax.get_legend_handles_labels()
    if flagged_any:
        handles.append(_flag_handle(ctx, "x"))
    ax.legend(handles=handles, fontsize=FONT, loc="upper left")
    _save(fig, path)


def _forest(ax, rows: Sequence[tuple[str, dict | None]], xlabel: str, ref: float | None = None,
            flag_label: str | None = None) -> None:
    rows = [(label, s) for label, s in rows if _num(_g(s, "point")) is not None]
    for i, (_, s) in enumerate(rows):
        p, lo, hi = _num(s["point"]), _num(s.get("lo")), _num(s.get("hi"))
        xerr = [[p - lo], [hi - p]] if lo is not None and hi is not None else None
        ax.errorbar([p], [i], xerr=xerr, fmt="s" if not s.get("flagged") else "D", color="C0", capsize=2, ms=4, lw=1)
    if flag_label and any(s.get("flagged") for _, s in rows):
        ax.plot([], [], "D", color="C0", ms=4, lw=0, label=flag_label)
        ax.legend(fontsize=FONT, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=FONT)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel, fontsize=FONT)
    ax.tick_params(axis="x", labelsize=FONT)
    if ref is not None:
        ax.axvline(ref, color="0.5", lw=0.8, ls="--")


def stat_name(stat: str) -> str:
    return STAT_NAMES.get(stat, stat)


def _title(text: str) -> str:
    return text[:1].upper() + text[1:]


@marks_flags
@reads("runs/results/results.json")
def fig_forest_adaptation(ctx: Ctx, path: Path) -> None:
    ad = _g(ctx.need_results(), "adaptation", MAIN)
    if not ad:
        raise Unreadable("runs/results/results.json lacks adaptation of M")
    fig = _fig(12.5, 10.5)               # 3 x 2 panels, the labels once on the left: legible at 100 % zoom
    axes = fig.subplots(3, 2, squeeze=False, sharey=True)
    for ax, stat in zip(axes.ravel(), evaluate.ADAPT_STATS, strict=True):
        rows = [(f"{pair.replace(' minus ', ' - ')}, {set_label(s)}", _g(ad, pair, s, stat))
                for pair in (f"{a} minus {b}" for a, b in evaluate.ADAPT_PAIRS) for s in ("c17-held", "c17-h2")]
        _forest(ax, rows, f"difference in the {stat_name(stat)}", ref=0.0, flag_label=ctx.flag_short)
        ax.set_title(_title(stat_name(stat)), fontsize=FONT + 1)
    _save(fig, path)


@marks_flags
@reads("runs/results/results.json")
def fig_forest_arms(ctx: Ctx, path: Path) -> None:
    arms = ctx.need_results()["arms"]
    if not arms:
        raise Unreadable("runs/results/results.json lacks arm comparison")
    rows = [(f"{x} - {z}, {set_label(s)}", _g(arms, f"{x} minus {z}", "unadapted", s, "auc"))
            for s in ("c16-test", "c17-h2") for x, z in evaluate.ARM_PAIRS]
    fig = _fig(7.5, 4.2)
    ax = fig.subplots()
    _forest(ax, rows, "paired difference in AUC (unadapted)", ref=0.0, flag_label=ctx.flag_short)
    ax.set_title("The five arm comparisons", fontsize=FONT + 1)
    _save(fig, path)


@marks_flags
@reads("runs/results/results.json")
def fig_forest_hospitals(ctx: Ctx, path: Path) -> None:
    res = ctx.need_results()
    rows = [(f"C17 centre {c}", _g(res, "slide_level", MAIN, "unadapted", f"c17-held-centre{c}", "auc"))
            for c in _centres(res, "c17-held")]
    rows += [(f"C16 centre {c}", _g(res, "slide_level", MAIN, "unadapted", f"c16-test-centre{c}", "auc"))
             for c in _centres(res, "c16-test")]
    if not rows:
        raise Unreadable("runs/results/results.json lacks per-hospital AUC")
    fig = _fig(6.5, 3.8)
    ax = fig.subplots()
    _forest(ax, rows, "AUC of M, unadapted", ref=0.5, flag_label=ctx.flag_short)
    ax.set_title("AUC per hospital", fontsize=FONT + 1)
    _save(fig, path)


@reads("runs/explain/explain.json")
def fig_deletion(ctx: Ctx, path: Path) -> None:
    cond = _g(ctx.explain_json(), "deletion", "conditions")
    done = {k: v for k, v in (cond or {}).items() if _num(v.get("median_top_drop")) is not None}
    if not done:
        raise NotRun("explain.json has no deletion result")
    names = list(done)
    fig = _fig(6.5, 4)
    ax = fig.subplots()
    xs = range(len(names))
    ax.bar([x - 0.2 for x in xs], [done[n]["median_top_drop"] for n in names], 0.4, label="top tiles")
    ax.bar([x + 0.2 for x in xs], [_num(done[n]["median_random_drop"]) or 0.0 for n in names], 0.4,
           label="random tiles")
    ax.set_xticks(list(xs), [n.replace("pct", " %").replace("top", "top ") for n in names], fontsize=FONT)
    ax.set(ylabel="median drop in the ensemble logit", title="Deletion test, true-positive C16-test slides")
    ax.legend(fontsize=FONT)
    _save(fig, path)


# --- the example maps and galleries -------------------------------------------------------------------------------

def example_slides(ctx: Ctx) -> dict[str, str]:
    """role → CAMELYON16 test slide id: the 2 highest-scoring true positives (tp1, tp2: the slides of the deletion
    test) and the highest-scoring false positive (fp) and false negative (fn), by model M's linear predictor; a role
    with no slide is left out."""
    deletion = ctx.csv(ctx.explain / "deletion.csv")
    review = ctx.csv(ctx.explain / "error_review" / "error_review.csv")
    pred = ctx.paths.runs / "predictions" / f"{MAIN}.csv"
    if not pred.is_file():
        raise NotRun(f"runs/predictions/{MAIN}.csv is missing")
    with open(pred, newline="") as f:
        score = {r["slide_id"]: float(r["logit"]) for r in csv.DictReader(f)
                 if (r["set"], r["stage"]) == ("c16-test", "unadapted")}

    def best(ids, n):
        ok = [s for s in dict.fromkeys(ids) if TEST_SLIDE.match(s) and s in score]
        return sorted(ok, key=lambda s: (-score[s], s))[:n]

    tp = best([r["slide_id"] for r in deletion], 2)
    fp = best([r["slide_id"] for r in review if r["error"] == "FP"], 1)
    fn = best([r["slide_id"] for r in review if r["error"] == "FN"], 1)
    roles = {**{f"tp{i + 1}": s for i, s in enumerate(tp)}, **({"fp": fp[0]} if fp else {}),
             **({"fn": fn[0]} if fn else {})}
    return roles


def copy_examples(ctx: Ctx, fig_dir: Path) -> dict[str, str]:
    """Copies the maps and galleries of example_slides into docs/figures/example_<role>_{map,gallery}.png."""
    roles = example_slides(ctx)
    copied = {}
    for role, sid in roles.items():
        for kind, folder in (("map", "maps"), ("gallery", "galleries")):
            src = ctx.explain / folder / f"{sid}.png"
            if src.is_file():
                fig_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, fig_dir / f"example_{role}_{kind}.png")
                copied[role] = sid
    return copied


# --- the sections -------------------------------------------------------------------------------------------------

def _figure_line(ctx: Ctx, name: str, caption: str, builder: Callable[[Ctx, Path], None],
                 notes: list[str]) -> list[str]:
    """The figure and its caption; a figure that marks flagged estimates says what the mark means."""
    fig_dir = ctx.out / "figures"
    try:
        builder(ctx, fig_dir / name)
    except NotRun as e:
        (fig_dir / name).unlink(missing_ok=True)
        return [f"*Figure `{name}`: not run ({e}).*", ""]
    except Unreadable as e:
        (fig_dir / name).unlink(missing_ok=True)
        return [f"*Figure `{name}`: Unreadable: {e}.*", ""]
    except SHAPE_ERRORS as e:
        (fig_dir / name).unlink(missing_ok=True)
        return [f"*Figure `{name}`: {unreadable(getattr(builder, 'source', 'its input'), e)}.*", ""]
    notes.append(name)
    if getattr(builder, "marks_flags", False):
        caption += f". Flagged estimates are marked: {ctx.flag_short}"
    return [f"![{caption}](figures/{name})", "", f"*{caption}*", ""]


def sec_flow(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    counts = res["counts"]
    rows = []
    for s in ("c16-test", "c17-held", "c17-h2"):
        c = counts.get(s)
        if c:
            rows.append([set_label(s), c["slides"], c["scored"], c["failed"], c.get("patients", "–"),
                         c.get("patients_scored", "–"), c.get("patients_with_a_failed_node", "–"),
                         c.get("patients_without_a_scored_node", "–")])
    lines = ["Slides and patients through the analysis sets (a slide is excluded only for a technical failure, "
             "SAP §5.6, §7.6).", ""]
    lines += table(["set", "slides", "scored", "failed", "patients", "patients scored", "with a failed node",
                    "without a scored node"], rows)
    if (n := counts.get("c17-excluded-patients")) is not None:
        lines += [f"CAMELYON17 patients excluded from the held-out set (near-duplicates, SAP §5.5): {n}.", ""]
    lines += guarded("runs/results/results.json (technical_failures)", lambda: _failure_lines(ctx))
    lines += guarded("runs/results/results.json (macenko_fallback)", lambda: _fallback_lines(ctx))
    lines += _validation_lines(ctx)
    return lines


def _failure_lines(ctx: Ctx) -> list[str]:
    """The technical failures per set, by the stage at which the extraction recorded them (SAP §5.6)."""
    tf = ctx.need_results()["technical_failures"]
    if not isinstance(tf, dict) or not tf:
        raise Unreadable("runs/results/results.json lacks technical_failures")
    stages = sorted({st for c in tf.values() for st in c["failed_by_stage"]})
    rows = [[set_label(s) if s != "c17-adapt" else "C17-adapt (adaptation only)", c["slides"], c["scored"],
             c["failed"], *(c["failed_by_stage"].get(st, 0) for st in stages)] for s, c in tf.items()]
    return ["**Technical failures by stage** (`technical_failures` in results.json; a slide is a failure only if the "
            "extraction recorded it, at download or at extraction; SAP §5.6):", "",
            *table(["set", "slides", "scored", "failed", *(f"failed at {st}" for st in stages)], rows)]


def _fallback_lines(ctx: Ctx) -> list[str]:
    """The Macenko fallback per arm and set (deviations entry 6): slides an arm on Macenko features scored raw."""
    fb = ctx.need_results()["macenko_fallback"]
    if not isinstance(fb, dict) or not fb:
        raise Unreadable("runs/results/results.json lacks macenko_fallback")
    mac = [a for a in fb if a in mil.ARMS and mil.ARMS[a].infer_feature == mil.MACENKO_FEATURE]
    shown = [a for a in fb if a in mac or any(fb[a].values())]
    sets = list(dict.fromkeys(s for a in shown for s in fb[a]))
    n = ctx.deviation("macenko")
    lines = [f"**Macenko fallback** (deviations entry {n}): slides whose Macenko stain estimate failed, scored on raw "
             "Phikon-v2 features by the arm that otherwise uses Macenko features. The other arms use no Macenko "
             "features" + (" and have none." if set(shown) == set(mac) else "."), ""]
    return lines + table(["arm", *(set_label(s) if s != "c17-adapt" else "C17-adapt" for s in sets)],
                         [[a, *(fb[a].get(s, "–") for s in sets)] for a in shown])


def _validation_lines(ctx: Ctx) -> list[str]:
    """The counts of docs/data-validation.md that the flow needs, each with the table that follows it there."""
    p = ctx.paths.root / "docs" / "data-validation.md"
    if not p.is_file():
        return ["Data validation: not run (docs/data-validation.md is missing).", ""]
    src = p.read_text().splitlines()
    out: list[str] = []
    for i, ln in enumerate(src):
        if not ln.startswith(("CAMELYON16, ", "The owner's verdicts", "Patients excluded from")):
            continue
        out.append(f"- {ln}")
        if ln.rstrip().endswith(":"):              # a heading of a table: copy the table with it
            j = i + 1
            while j < len(src) and not src[j].strip():
                j += 1
            block = []
            while j < len(src) and src[j].startswith("|"):
                block.append(src[j])
                j += 1
            if block:
                out += ["", *(f"  {b}" for b in block), ""]
    return [*out, "", "The checks are in `docs/data-validation.md`.", ""]


def sec_characteristics(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    counts = res["counts"]
    lines = []
    sets = res["sets"]
    lines += table(["analysis set", "slides", "patients"],
                   [[set_label(s), v.get("n"), v.get("n_patients", "–")] for s, v in sets.items()
                    if not re.search(r"-centre\d+$", s)])
    for s in ("c16-test", "c17-held"):
        c = counts.get(s) or {}
        for by, label in (("by_class", "class"), ("by_stage", "slide stage"), ("by_centre", "centre")):
            if c.get(by):
                lines += [f"**{set_label(s)} by {label}** (slides, scored, failed)", ""]
                lines += table([label, "slides", "scored", "failed"],
                               [[k, v["slides"], v["scored"], v["failed"]] for k, v in c[by].items()])
    pb = (counts.get("c17-held") or {}).get("patients_by_stage")
    if pb:
        lines += ["**C17-held patients by pN stage**", ""]
        lines += table(["stage", "patients"], [[k, v] for k, v in pb.items()])
    split = ctx.paths.docs_data / "c17_split.csv"
    if split.is_file():
        with open(split, newline="") as f:
            by = Counter((r["center"], r["role"]) for r in csv.DictReader(f))
        roles = sorted({r for _, r in by})
        lines += ["**CAMELYON17 patients by centre and role** (`docs/data/c17_split.csv`)", ""]
        lines += table(["centre", *roles], [[c, *(by[(c, r)] for r in roles)] for c in sorted({c for c, _ in by})])
    else:
        lines += ["CAMELYON17 split: not run (docs/data/c17_split.csv is missing).", ""]
    lines += _scanner_table(ctx)
    return lines


def _scanner_table(ctx: Ctx) -> list[str]:
    p = ctx.paths.root / "docs" / "data-validation.md"
    if not p.is_file():
        return []
    block, on, seen = [], False, False
    for ln in p.read_text().splitlines():
        if ln.startswith("## 3."):
            on = True
        elif ln.startswith("## ") and on:
            break
        elif on and ln.startswith("|"):
            seen = True
            block.append(ln)
        elif on and seen:
            break
    return ["**Scanners per centre** (`docs/data-validation.md`, check 3)", "", *block, ""] if block else []


def sec_hypotheses(ctx: Ctx, notes: list[str]) -> list[str]:
    res = ctx.need_results()
    h1, h2 = res["h1"], res["h2"]
    met1 = h1.get("met")
    if not isinstance(met1, bool):
        raise KeyError("h1.met")
    a1, a2 = h1["anchor"], h2["anchor"]
    status = h2["status"]
    lines = [f"**H1: {'met' if met1 else 'not met'}.** The AUC of model M, unadapted, on C16-test is "
             f"{est(h1['auc'])}, n = {n_text(h1)}; the rule is a lower 95 % bound above "
             f"{h1_anchor_text(f'{a1:.3f}')} (SAP §4.2, §7.2).", ""]
    if met1:
        met2 = h2.get("met")
        if not isinstance(met2, bool):
            raise KeyError("h2.met")
        h2_text = (f"**H2: {'met' if met2 else 'not met'}.** The AUC of model M, unadapted, on C17-H2 "
                   f"(centres {', '.join(map(str, h2['centres']))}) is {est(h2['auc'])}, n = {n_text(h2)} slides of "
                   f"{h2['n_patients']} patients; the rule is a lower 95 % bound above "
                   f"{h2_anchor_text(f'{a2:.3f}')}. Status in results.json: {status}.")
    else:
        h2_text = (f"**H2: not tested (H1 not met); descriptive only.** The AUC of model M, unadapted, on C17-H2 is "
                   f"{est(h2['auc'])}, n = {n_text(h2)} slides of {h2['n_patients']} patients; no decision is "
                   f"drawn against {h2_anchor_text(f'{a2:.3f}', also='§4.2')}. Status in results.json: {status}.")
    lines += [h2_text, ""]
    sb = h2["slide_bootstrap"]
    dl = h1["delong"]
    lines += table(["analysis", "n", "AUC (95 % CI)"],
                   [["H1: M on C16-test (stratified bootstrap)", n_text(h1), est(h1["auc"])],
                    ["H1: DeLong interval (SAP §7.4, 3)", n_text(h1), est(dl)],
                    ["H2: M on C17-H2 (patient bootstrap within hospital)", n_text(h2), est(h2["auc"])],
                    ["H2: slide bootstrap, ignoring patients (SAP §7.4, 3)", n_text(h2), est(sb)]])
    lines += _figure_line(ctx, "roc_c16_test.png", "ROC of model M on C16-test", fig_roc_c16, notes)
    lines += _figure_line(ctx, "roc_c17_h2.png", "ROC of model M on C17-H2, with each hospital's curve", fig_roc_c17,
                          notes)
    lines += [f"The reference AUCs are the two SAP anchors, both measured on the CAMELYON16 test slides "
              f"({ANCHOR_SOURCE}): {H1_ANCHOR:.3f}, the best of the 11 pathologists reading under time pressure, and "
              f"{H2_ANCHOR:.3f}, the panel mean (SAP §2.2). Beside the CAMELYON17 results they are a benchmark, not a "
              "measurement in these hospitals. No individual pathologist is drawn.", ""]
    return lines


def thr(x) -> str:
    """A threshold, to 4 significant digits (a probability threshold can sit close to 0 or 1)."""
    return f"{x:.4g}" if _num(x) is not None else "n/a"


def _thr(res: dict, stage: str) -> tuple[str, str]:
    t = _g(res, "thresholds", MAIN, stage) or {}
    return thr(t.get("triage")), thr(t.get("flagging"))


def _m_rows(res: dict) -> list[tuple[str, str, str, dict]]:
    """(set, stage, label, entry) of model M: C16-test unadapted, then C17-held and C17-H2 at each stage."""
    out = [("c16-test", "unadapted")] + [(s, st) for s in ("c17-held", "c17-h2") for st in STAGES]
    return [(s, st, f"{set_label(s)}, {st}", e) for s, st in out if (e := _g(res, "slide_level", MAIN, st, s))]


def _provenance(ctx: Ctx, res: dict) -> str:
    """Where each stage's thresholds come from (SAP §6.5, §6.6), with the slide counts the files record."""
    try:
        th = ctx.thresholds(MAIN)
        train = f"the {int(th['n_pos']) + int(th['n_neg'])} CAMELYON16 training slides ({th['n_pos']} tumour, " \
                f"{th['n_neg']} normal)"
    except (NotRun, Unreadable, KeyError, TypeError, ValueError):
        train = "the CAMELYON16 training slides"
    n = _g(res, "recalibration", MAIN, "recalibrated", "n_used")
    adapt = f"the {n} CAMELYON17 adaptation slides used" if isinstance(n, int) else "the CAMELYON17 adaptation slides"
    return ("Model M. Each stage has its own pair of thresholds; a score at or above a threshold is positive. "
            f"**Unadapted:** set on the out-of-fold scores of the fold models on {train} (SAP §6.5): triage is the "
            "highest threshold at which at least 95 % of the training tumour slides are positive, flagging the lowest "
            "at which at least 95 % of the normal training slides are negative. **Recalibrated:** the same two rules, "
            f"re-derived on the recalibrated probabilities of {adapt} (SAP §6.6, 2). **Fine-tuned:** the same rules "
            "on the fine-tuned and recalibrated probabilities of the same adaptation slides (SAP §6.6, 3). No "
            "threshold was set on an evaluated slide. Exploratory (SAP §4.2).")


def _per_fold(ctx: Ctx, arm: str) -> list[dict]:
    pf = ctx.thresholds(arm).get("per_fold")
    if not isinstance(pf, list) or not pf:
        raise NotRun(f"runs/{arm}/thresholds.json has no per_fold")
    return pf


def _fold_lines(ctx: Ctx) -> list[str]:
    """SAP §6.5: each fold model's sensitivity and specificity at the triage threshold, on its own out-of-fold
    slides (runs/M/thresholds.json, per_fold)."""
    rows = [[f["fold"], _f3(float(f["sensitivity"])), _f3(float(f["specificity"]))] for f in _per_fold(ctx, MAIN)]
    return ["**The fold models at the triage threshold** (SAP §6.5): the thresholds come from single fold models but "
            "are applied to the ensemble, so here is each fold model's sensitivity and specificity at the unadapted "
            "triage threshold, on its own out-of-fold CAMELYON16 training slides (`runs/M/thresholds.json`, "
            "`per_fold`; point estimates, no interval).", "",
            *table(["fold", "sensitivity at triage", "specificity at triage"], rows)]


def _fold_appendix(ctx: Ctx) -> list[str]:
    arms = [a for a in mil.ARMS if a != MAIN]
    folds: dict[str, list[dict] | str] = {}
    for a in arms:
        try:
            folds[a] = _per_fold(ctx, a)
        except NotRun as e:
            folds[a] = f"Not run: {e}"
    n = max((len(f) for f in folds.values() if isinstance(f, list)), default=0)
    rows = [[a, f] + [""] * max(n - 1, 0) if isinstance(f, str) else
            [a, *(f"{_f3(float(x['sensitivity']))} / {_f3(float(x['specificity']))}" for x in f)]
            for a, f in folds.items()]
    return ["**Appendix: the fold models of the other arms** (sensitivity / specificity at each arm's own unadapted "
            "triage threshold, on the fold's out-of-fold slides; SAP §6.5):", "",
            *table(["arm", *(f"fold {k}" for k in range(max(n, 1)))], rows)]


def sec_operating(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    rows = [[label, *_thr(res, st), n_text(e), est(e.get("sens_triage")), est(e.get("spec_triage")),
             est(e.get("sens_flagging")), est(e.get("spec_flagging"))] for s, st, label, e in _m_rows(res)]
    if not rows:
        raise Unreadable("runs/results/results.json lacks slide-level results of M")
    lines = [_provenance(ctx, res), "",
             *table(["set, stage", "triage threshold", "flagging threshold", "n", "sensitivity, triage",
                     "specificity, triage", "sensitivity, flagging", "specificity, flagging"], rows)]
    lines += guarded("runs/M/thresholds.json", lambda: _fold_lines(ctx))
    lines += guarded("runs/<arm>/thresholds.json", lambda: _fold_appendix(ctx))
    return lines


def sec_calibration(ctx: Ctx, notes: list[str]) -> list[str]:
    res = ctx.need_results()
    rows = [[label, n_text(e), est(e.get("intercept")), est(e.get("slope")), est(e.get("brier"))]
            for s, st, label, e in _m_rows(res)]
    if not rows:
        raise Unreadable("runs/results/results.json lacks slide-level results of M")
    lines = ["Model M. Calibration intercept with the slope fixed at 1 (ideal 0), calibration slope (ideal 1) and "
             "Brier score; no binned calibration error is reported (SAP §7.3, 2).", "",
             *table(["set, stage", "n", "intercept", "slope", "Brier"], rows)]
    lines += _figure_line(ctx, "calibration_c17.png", "Lowess calibration of M on C17-held", fig_calibration, notes)
    return lines


def sec_patient(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    rows = []
    for st in STAGES:
        for s in ("c17-held", "c17-h2"):
            e = _g(res, "patient_level", MAIN, st, s)
            if e:
                rows.append([f"{set_label(s)}, {st}", n_text(e), est(e.get("auc")), est(e.get("sens_triage")),
                             est(e.get("spec_triage"))])
    if not rows:
        raise Unreadable("runs/results/results.json lacks patient-level results")
    return ["Model M. A patient's score is the highest of their scored nodes; the patient is flagged if it reaches "
            "the stage's triage threshold (SAP §7.1). n counts patients.", "",
            *table(["set, stage", "n", "AUC", "sensitivity, triage", "specificity, triage"], rows)]


def sec_hospital(ctx: Ctx, notes: list[str]) -> list[str]:
    res = ctx.need_results()
    rows = []
    for prefix, name in (("c16-test", "C16"), ("c17-held", "C17")):
        for c in _centres(res, prefix):
            s = f"{prefix}-centre{c}"
            e = _g(res, "slide_level", MAIN, "unadapted", s) or {}
            p = _g(res, "patient_level", MAIN, "unadapted", s) or {}
            rows.append([f"{name} centre {c}", n_text(e), est(e.get("auc")), est(e.get("sens_triage")),
                         est(e.get("spec_triage")), (n_text(p) + ": " + est(p.get("auc"))) if p else "–"])
    if not rows:
        raise Unreadable("runs/results/results.json lacks per-hospital results")
    lines = ["Model M, unadapted, slide level at the triage threshold; the last column is the patient-level AUC "
             "(CAMELYON17 only). The centre numbers are the datasets' own centre indices. For CAMELYON17, their "
             "mapping to hospitals follows the order of the dataset's README: an assumption, checked by the scanner "
             "metadata for the two centres it can tell apart, 2 and 4 (SAP §3.2), and varied in sensitivity "
             "analysis 5.", "",
             *table(["hospital", "n", "AUC", "sensitivity, triage", "specificity, triage", "patient level: n, AUC"],
                    rows)]
    lines += _figure_line(ctx, "forest_hospitals.png", "AUC of M per hospital", fig_forest_hospitals, notes)
    return lines


def _recal_lines(ctx: Ctx) -> list[str]:
    """The pooled recalibrations of every arm (SAP §6.6; `recalibration` in results.json): a, b, the method
    (deviations entry 1), the slides used and left out (deviations entry 7), and the re-derived thresholds."""
    rc = ctx.need_results()["recalibration"]
    if not isinstance(rc, dict) or not rc:
        raise Unreadable("runs/results/results.json lacks recalibration")
    rows = []
    for arm, fits in rc.items():
        for stage, f in fits.items():
            rows.append([arm, STAGE_FIT.get(stage, stage), f"{f['a']:.4g}", f"{f['b']:.4g}", f["method"],
                         f.get("n_used", "n/a"), f.get("n_failed", "n/a"), thr(f.get("triage")),
                         thr(f.get("flagging"))])
    n = ctx.deviation("adapt_failed")
    devs = _g(ctx.results, "deviations")
    firth = deviation_one(devs if isinstance(devs, list) else []) + 1
    return ["**The pooled recalibrations**, `sigmoid(a + b · logit)`, fitted on the CAMELYON17 adaptation slides "
            "pooled across hospitals (SAP §6.6). *Used* and *left out* count the adaptation slides fitted and the "
            f"technical failures left out (deviations entry {n}); the method is maximum likelihood (ml) or Firth's "
            f"penalised likelihood (firth, deviations entry {firth}).", "",
            *table(["arm", "fit", "a", "b", "method", "used", "left out", "triage threshold", "flagging threshold"],
                   rows)]


def _adapt_rows(ad: dict) -> list[list]:
    rows = []
    for pair in (f"{a} minus {b}" for a, b in evaluate.ADAPT_PAIRS):
        for s in ("c17-held", "c17-h2"):
            e = _g(ad, pair, s)
            if e:
                rows.append([pair, set_label(s), n_text(e), *(est(e.get(k)) for k in evaluate.ADAPT_STATS)])
    return rows


def sec_adaptation(ctx: Ctx, notes: list[str]) -> list[str]:
    res = ctx.need_results()
    ad = res["adaptation"]
    if not _g(ad, MAIN):
        raise Unreadable("runs/results/results.json lacks adaptation of M")
    head = ["step", "set", "n", *(stat_name(k) for k in evaluate.ADAPT_STATS)]
    lines = guarded("runs/results/results.json (recalibration)", lambda: _recal_lines(ctx))
    lines += ["Model M: paired differences between the stages (the later minus the earlier), on one set of resamples "
              "(SAP §7.3, 5).", "", *table(head, _adapt_rows(ad[MAIN]))]
    lines += _figure_line(ctx, "forest_adaptation.png", "Paired differences between the adaptation stages (M)",
                          fig_forest_adaptation, notes)
    others = [a for a in ad if a != MAIN]
    if others:
        lines += ["**Appendix: the other arms**", ""]
        for a in others:
            lines += [f"Arm {a}", "", *table(head, _adapt_rows(ad[a]))]
    return lines


def sec_arms(ctx: Ctx, notes: list[str]) -> list[str]:
    arms = ctx.need_results()["arms"]
    if not arms:
        raise Unreadable("runs/results/results.json lacks arm comparison")
    own = [a for a in arms if " minus " not in a]
    lines = ["Each arm's own AUC, unadapted (SAP §7.3, 6).", "",
             *table(["arm", "n C16-test", "AUC on C16-test", "n C17-H2", "AUC on C17-H2"],
                    [[a, n_text(_g(arms, a, "unadapted", "c16-test")),
                      est(_g(arms, a, "unadapted", "c16-test", "auc")), n_text(_g(arms, a, "unadapted", "c17-h2")),
                      est(_g(arms, a, "unadapted", "c17-h2", "auc"))] for a in own]),
             "The five paired differences (the first arm minus the second):", ""]
    labels = {"M minus A-raw": "augmentation", "A-mac minus A-raw": "normalisation",
              "A-mac minus M": "normalisation against augmentation", "M minus B-mean": "attention",
              "A-raw minus B-r50": "the encoder"}
    lines += table(["comparison", "effect", "AUC difference on C16-test", "AUC difference on C17-H2"],
                   [[k, v, est(_g(arms, k, "unadapted", "c16-test", "auc")),
                     est(_g(arms, k, "unadapted", "c17-h2", "auc"))] for k, v in labels.items()])
    lines += _figure_line(ctx, "forest_arms.png", "Paired AUC differences between the arms", fig_forest_arms, notes)
    return lines


def sec_size(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    rows = []
    for _, _, label, e in _m_rows(res):
        if "sens_triage_micro" in e:
            rows.append([label, e.get("n_micro"), est(e.get("sens_triage_micro")), e.get("n_macro"),
                         est(e.get("sens_triage_macro"))])
    if not rows:
        raise Unreadable("runs/results/results.json lacks sensitivity by tumour size")
    return ["Model M. Sensitivity at the triage threshold among micro- and among macrometastases (SAP §7.3, 7).", "",
            *table(["set, stage", "micro slides", "sensitivity, micro", "macro slides", "sensitivity, macro"], rows)]


def sec_sensitivity(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    lines = ["Every sensitivity analysis is exploratory; the decisions on H1 and H2 stay with the main analysis "
             "(SAP §7.4).", ""]
    # (1) ITC
    rows = []
    for st in STAGES:
        s_, p_ = (_g(res, f"itc_positive_{k}", MAIN, st, "c17-held") for k in ("slide", "patient"))
        if s_:
            rows.append([st, n_text(s_), est(s_.get("auc")), est(s_.get("sens_triage")), est(s_.get("spec_triage")),
                         n_text(p_), est((p_ or {}).get("auc")), est((p_ or {}).get("sens_triage")),
                         est((p_ or {}).get("spec_triage"))])
    lines += ["**1. ITC counted as positive** (C17-held; patients with pN0(i+) positive)", ""]
    lines += (table(["stage", "slides n", "AUC", "sens.", "spec.", "patients n", "AUC", "sens.", "spec."], rows)
              if rows else ["Not run: results.json has no ITC-positive analysis.", ""])
    # (2) per-hospital recalibration
    ph = res.get("per_hospital_recalibration") or {}
    lines += ["**2. Per-hospital recalibration** (the pooled thresholds)", ""]
    rows = []
    for st in ("recalibrated", "fine-tuned"):
        for s, e in (_g(ph, MAIN, st) or {}).items():
            rows.append([st, set_label(s), n_text(e), est(e.get("sens_triage")), est(e.get("spec_triage")),
                         est(e.get("intercept")), est(e.get("slope")), est(e.get("brier"))])
    if rows:
        lines += table(["stage", "set", "n", "sens., triage", "spec., triage", "intercept", "slope", "Brier"], rows)
        fb = ph.get("fallback_centres") or {}
        lines += ["Hospitals that kept the pooled fit because their own did not converge: "
                  + ("; ".join(f"{st}: {', '.join(map(str, cs)) or 'none'}" for st, cs in fb.items()) or "none")
                  + ". Some hospitals have only 3 positive adaptation slides, so these fits are unstable (SAP §7.4, "
                    "2).", ""]
    else:
        lines += ["Not run: results.json has no per-hospital recalibration.", ""]
    # (3) DeLong is in the H1 and H2 section
    lines += ["**3. DeLong and the slide bootstrap:** see the H1 and H2 table.", ""]
    # (4) worst case
    wc = res.get("worst_case")
    lines += ["**4. Worst case** (technically failed slides count as misclassified, SAP §7.6). The anchors are those "
              f"of H1 ({h1_anchor_text(f'{H1_ANCHOR:.3f}')}) and H2 ({h2_anchor_text(f'{H2_ANCHOR:.3f}')}).", ""]
    if isinstance(wc, str):
        lines += [f"{wc[:1].upper()}{wc[1:]}: the worst case equals the main analysis.", ""]
    elif isinstance(wc, dict):
        rows = []
        for label, rec in (("H1: C16-test", wc.get("h1")), ("H2: C17-H2", wc.get("h2")),
                           *((f"patient level, {set_label(s)}", r)
                             for s, r in (wc.get("patient_level") or {}).items())):
            if rec:
                rows.append([label, n_text(rec), rec.get("n_failed"), est(rec.get("auc")), est(rec.get("sens_triage")),
                             est(rec.get("spec_triage")),
                             {True: "yes", False: "no"}.get(rec.get("lo_above_anchor"), "–")])
        lines += table(["analysis", "n", "failed", "AUC", "sens., triage", "spec., triage", "lower bound above anchor"],
                       rows)
    else:
        lines += ["Not run: results.json has no worst-case entry.", ""]
    # (5) hospital mapping
    hm = _g(res, "hospital_mapping", MAIN, "unadapted")
    lines += ["**5. The hospital mapping** (H2 again with the other two assignments the scanner evidence allows). "
              f"The H2 anchor is {h2_anchor_text(f'{H2_ANCHOR:.3f}')}.", ""]
    lines += (table(["new hospitals", "n", "AUC", "lower bound above the H2 anchor"],
                    [[", ".join(map(str, e.get("centres", []))), n_text(e), est(e.get("auc")),
                      {True: "yes", False: "no"}.get(e.get("lo_above_h2_anchor"), "–")] for e in hm.values()])
              if hm else ["Not run: results.json has no hospital-mapping analysis.", ""])
    if hm and (res.get("h2") or {}).get("status") == "not tested":
        lines += ["The \"lower bound above the H2 anchor\" column is descriptive; H2 was not tested (H1 not met).", ""]
    # (6) test_116
    t = res.get("test_116")
    lines += ["**6. H1 without test_116** (it shares a pathology case with a training slide, SAP §3.2)", ""]
    lines += ([f"AUC {est(t['auc'])}, n = {n_text(t)}; lower bound above {H1_ANCHOR:.3f} (the H1 anchor, the best of "
               "the 11 pathologists under time pressure on the CAMELYON16 test slides): "
               f"{'yes' if t.get('lo_above_h1_anchor') else 'no'}.", ""] if t
              else ["Not run: results.json has no test_116 analysis.", ""])
    # ties
    ties = res.get("probability_ties")
    if ties:
        total = sum(v.get("ties_broken", 0) for a in ties.values() for st in a.values() for v in st.values())
        sat = sum(v.get("prob_1", 0) + v.get("prob_0", 0) for a in ties.values() for st in a.values()
                  for v in st.values())
        lines += ["**Ties in the probabilities.** The AUC ranks the linear predictor, whose sigmoid is the "
                  f"probability. Over all arms, stages and sets, {sat} scores are exactly 0 or 1 in float64; {total} "
                  "of them lie in a tie that the linear predictor breaks (`probability_ties` in results.json).", ""]
    return lines


def _missing_text(ids: list[str], status: dict) -> str:
    return ", ".join(f"{s}: HTTP {status[s]}" if s in status else s for s in ids)


def _read_review(ctx: Ctx) -> list[dict]:
    return ctx.csv(ctx.explain / "error_review" / "error_review.csv")


def sec_explain(ctx: Ctx, notes: list[str]) -> list[str]:
    ex = ctx.explain_json()           # a missing explain.json leaves the whole section out
    lines = ["Explanations are claims, so they are checked like claims (SAP §7.7). All on the CAMELYON16 test "
             "slides, model M's ensemble. A tile's contribution is its attention weight × (the output weights · the "
             "tile's hidden vector + the output bias): each tile carries its attention share of the output bias "
             f"(deviations entry {ctx.deviation('bias')}), so the contributions sum to the slide logit, also for the "
             "logit-averaged ensemble (the mean over the fold models). The maps, the galleries, the deletion test and "
             "the clusters rank tiles by it.", ""]
    failed = ex.get("technical_failures")
    if isinstance(failed, list):
        lines += [f"C16-test slides left out as technical failures (no features, no prediction; SAP §5.6): "
                  f"{len(failed)}" + (f" ({', '.join(failed)})" if failed else "") + ".", ""]
    parts: list[tuple[str, Callable[[], list[str]]]] = [
        ("runs/explain/explain.json", lambda: _localisation_lines(ctx, ex)),
        ("runs/explain/explain.json", lambda: _deletion_lines(ctx, ex, notes)),
        ("runs/explain/error_review/error_review.csv", lambda: _error_lines(ctx, ex)),
        ("runs/explain/ (deletion.csv, error_review.csv, the predictions)", lambda: _examples_lines(ctx, notes)),
        ("runs/explain/clusters.csv", lambda: _cluster_lines(ctx, notes)),
    ]
    for file, part in parts:
        lines += guarded(file, part)
    return lines


def _f3n(x) -> str:
    return _f3(float(x)) if _num(x) is not None else "n/a"


def _localisation_lines(ctx: Ctx, ex: dict) -> list[str]:
    loc = ex["localisation"]
    lines = ["**Localisation.** Tile-level AUC of the contributions against the tumour annotation, per slide with a "
             "metastasis.", ""]
    if loc["n_scored"]:
        lines += [f"{loc['n_scored']} of {loc['n_positive']} positive slides in the median: median tile AUC "
                  f"{_f3n(loc['median'])}, interquartile range {_f3n(loc['q1'])} to {_f3n(loc['q3'])}.", ""]
    else:
        lines += [f"No positive slide was scored for the median ({loc['n_positive']} positive slides).", ""]
    nt, am, ne = ex["no_tumour_tile"], ex["annotation_missing"], ex["not_exhaustively_annotated"]
    status = ex["annotation_http_status"]
    bad = ex.get("annotation_unreadable") or loc.get("annotation_unreadable") or {}
    tf = loc.get("technical_failure") or []
    sep = loc.get("separate") or {}
    n12 = ctx.deviation("test_114")
    if list(ne) != list(NOT_EXHAUSTIVELY_ANNOTATED):
        raise Unreadable(f"runs/explain/explain.json lists {list(ne)} as not exhaustively annotated, not "
                         f"{list(NOT_EXHAUSTIVELY_ANNOTATED)} (deviations entry {n12}): run `cm explain-eval` again")
    ne_text = "none" if not ne else "; ".join(
        f"{s}: tile AUC {_f3n(sep[s])}, reported here and left out of the median and the interquartile range"
        if s in sep else f"{s}: no localisation AUC (not a scored positive slide)" for s in ne)
    return [*lines, f"- slides with no tumour tile (no AUC): {len(nt)}" + (f" ({', '.join(nt)})" if nt else ""),
            f"- slides without an annotation: {len(am)}" + (f" ({_missing_text(am, status)})" if am else ""),
            f"- slides whose annotation could not be read (skipped): {len(bad)}"
            + (" (" + "; ".join(f"{s}: {r}" for s, r in bad.items()) + ")" if bad else ""),
            f"- positive slides left out as technical failures: {len(tf)}" + (f" ({', '.join(tf)})" if tf else ""),
            "- slides treated as not exhaustively annotated, reported separately (deviations entry "
            f"{n12}: the challenge's lesion-level evaluation left test_114 out for that reason, although the data "
            f"bucket's README lists no test slide): {ne_text}", ""]


RATIO_NOT_DEFINED = "not defined (random drop ≈ 0)"


def ratio_cell(v: dict, cutoff: float) -> str:
    """The ratio top / random only where the median random drop exceeds the cutoff (deviations entry 10)."""
    rand, ratio = _num(v.get("median_random_drop")), _num(v.get("ratio"))
    if rand is None:
        return "n/a"
    if rand <= cutoff:
        return RATIO_NOT_DEFINED
    return f"{ratio:.2f}" if ratio is not None else "n/a"


def _deletion_lines(ctx: Ctx, ex: dict, notes: list[str]) -> list[str]:
    dele = ex["deletion"]
    cutoff = _num(dele.get("min_random_for_ratio"))
    cutoff = DELETION_RATIO_MIN_RANDOM if cutoff is None else cutoff
    lines = ["**Deletion test.** The true-positive slides at the triage threshold; the drop in the ensemble logit "
             "when the top tiles are removed, against the same number of random tiles (mean of 100 draws). Per "
             "number of tiles removed: the median drop for the top tiles, the median drop for random tiles and their "
             "difference (top − random). Removing random low-contribution tiles barely moves the logit, so the "
             f"random median can sit near 0, with an unstable sign: the ratio top / random is given only where the "
             f"median random drop exceeds {cutoff:g} in the logit, and is otherwise not defined (deviations entry "
             f"{ctx.deviation('ratio')}). Every slide's values are in `runs/explain/deletion.csv`.", ""]
    cond = dele["conditions"]
    if not cond:
        return [*lines, "Not run: explain.json has no deletion result.", ""]
    lines += [f"{dele['n_slides']} true-positive slides.", "",
              *table(["tiles removed", "slides", "skipped", "median drop, top", "median drop, random",
                      "difference (top − random)", "ratio top / random"],
                     [[k, v["n_slides"], v["n_skipped"], _f3n(v["median_top_drop"]), _f3n(v["median_random_drop"]),
                       _f3n(v.get("difference")), ratio_cell(v, cutoff)] for k, v in cond.items()])]
    return lines + _figure_line(ctx, "deletion.png", "Median logit drop, top tiles against random tiles",
                                fig_deletion, notes)


def _error_lines(ctx: Ctx, ex: dict) -> list[str]:
    err = ex["error_review"]
    lines = ["**Error review.** Every false negative and false positive of model M at the triage threshold on "
             f"C16-test: {err['false_negatives']} false negatives, {err['false_positives']} false positives. The "
             "reviewer is the author, a physician but not a pathologist: each category is the author's reading of "
             "the thumbnail, the contribution map and the 8 top tiles, not a pathologist's diagnosis (SAP §7.7).", ""]
    rev = _read_review(ctx)
    cnt = Counter((r["error"], r["category"] or "not yet reviewed") for r in rev)
    cats = [*ERROR_CATEGORIES, "not yet reviewed"]
    return lines + table(["category", "false negatives", "false positives"],
                         [[c, cnt[("FN", c)], cnt[("FP", c)]] for c in cats])


def _examples_lines(ctx: Ctx, notes: list[str]) -> list[str]:
    copied = copy_examples(ctx, ctx.out / "figures")
    names = {"tp1": "highest-scoring true positive", "tp2": "second-highest-scoring true positive",
             "fp": "highest-scoring false positive", "fn": "highest-scoring false negative"}
    lines = ["**Example maps and galleries** (CAMELYON16 test slides; red is towards tumour, blue against):", ""]
    for role in EXAMPLE_ROLES:
        if role not in copied:
            lines += [f"- {names[role]}: not run (no such slide, or no map in runs/explain/)", ""]
            continue
        notes += [f"example_{role}_map.png", f"example_{role}_gallery.png"]
        lines += [f"- {names[role]}: `{copied[role]}`", "",
                  f"![map of {copied[role]}](figures/example_{role}_map.png)", "",
                  f"![gallery of {copied[role]}](figures/example_{role}_gallery.png)", ""]
    return lines


def _cluster_lines(ctx: Ctx, notes: list[str]) -> list[str]:
    rows = ctx.csv(ctx.explain / "clusters.csv")
    size, slides = Counter(r["cluster"] for r in rows), {}
    for r in rows:
        slides.setdefault(r["cluster"], set()).add(r["slide_id"])
    lines = ["**Morphology clusters** (descriptive): k-means on the Phikon-v2 vectors of the top 1 % contributing "
             "tiles of the C16-test slides.", ""]
    src = ctx.explain / CLUSTERS_PNG
    if src.is_file():
        (ctx.out / "figures").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, ctx.out / "figures" / CLUSTERS_PNG)
        notes.append(CLUSTERS_PNG)
        lines += [f"![The tiles closest to each cluster's centre](figures/{CLUSTERS_PNG})", "",
                  "*The tiles closest to each cluster's centre, one row per cluster.*", ""]
    else:
        lines += [f"Cluster example tiles: not run (runs/explain/{CLUSTERS_PNG} is missing).", ""]
    return lines + table(["cluster", "tiles", "slides"], [[c, size[c], len(slides[c])] for c in sorted(size, key=int)])


def deviation_one(devs: list[dict]) -> int:
    """The index of deviation 1 (Firth): the row of SAP section §6.6 (2) and (3), else the first row."""
    return next((i for i, d in enumerate(devs) if (d.get("sap_section") or "").startswith(DEVIATION_1)), 0)


def sec_deviations(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    devs = res["deviations"]
    lines = ["Every departure from the SAP after stamp 1 (SAP §4.4), from `docs/data/deviations.csv`, plus the "
             "records `cm evaluate` adds (`--allow-code-change`, `--force`).", ""]
    cols = ("date", "sap_section", "change", "reason", "decided_before", "consequence")
    lines += table(["#", *cols], [[i + 1, *(d.get(c, "") for c in cols)] for i, d in enumerate(devs)])
    if devs:
        lines += [f"**Deviation {deviation_one(devs) + 1} (Firth's penalised likelihood), per arm:**", ""]
        methods = res.get("recalibration_method")
        if not isinstance(methods, dict) or not all(isinstance(m, dict) for m in methods.values()):
            lines += ["Unreadable: runs/results/results.json lacks recalibration_method."]
        else:
            for arm, m in methods.items():
                fired = [st for st, how in m.items() if how == "firth"]
                lines += [f"- {arm}: " + (f"triggered for the {', '.join(fired)} fit" if fired
                                          else "not triggered (maximum likelihood for every fit)")
                          + " (" + ", ".join(f"{st}: {how}" for st, how in m.items()) + ")"]
        lines += [""]
    if ch := (res.get("changes_since_stamp") or "").strip():
        lines += ["**Changes since stamp 2** (code, `pyproject.toml` and `uv.lock` against the stamp's commit):", "",
                  "```", ch, "```", ""]
    return lines


def sec_software(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    stamp = res.get("stamp") or {}
    lines = [f"- SAP: {res.get('sap')}", f"- evaluation run: {res.get('date')} at code commit "
             f"`{res.get('code_commit')}`; stamp 2 commit `{stamp.get('stamp_commit')}`",
             f"- bootstrap: {res.get('n_boot')} resamples, seed {res.get('boot_seed')}"
             + (f" (not the SAP's {N_BOOT:,}: a test or dry run)" if res.get("n_boot_override") else "")]
    recorded = res.get("software")
    if isinstance(recorded, dict) and recorded:
        return [*lines, "", "Software of the evaluation, as recorded in results.json:", "",
                *(f"- {k}: {v}" for k, v in recorded.items()), ""]
    lines += ["", "results.json records no software versions. The following is the software on the machine that ran "
              "`cm report`, which need not be the machine that ran the evaluation (SAP §7.8 lists the stamp-1 "
              "versions):", "", f"- Python {platform.python_version()} on {platform.system()} {platform.release()}"]
    for pkg in PACKAGES:
        try:
            lines.append(f"- {pkg} {importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return [*lines, ""]


def _estimates(node, path: tuple = ()):
    """(path, summary) of every bootstrap summary in results.json: a dict with point, n_undefined and flagged."""
    if isinstance(node, dict):
        if {"point", "n_undefined", "flagged"} <= set(node):
            yield path, node
            return
        for k, v in node.items():
            yield from _estimates(v, (*path, str(k)))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _estimates(v, (*path, str(i)))


RESULT_PART = {"h1": "H1", "h2": "H2", "slide_level": "slide level", "patient_level": "patient level",
               "adaptation": "adaptation, paired difference", "arms": "arms", "itc_positive_slide":
               "ITC positive, slide level", "itc_positive_patient": "ITC positive, patient level",
               "hospital_mapping": "hospital mapping", "per_hospital_recalibration": "per-hospital recalibration",
               "test_116": "H1 without test_116", "worst_case": "worst case"}
ESTIMATE_NAME = {**STAT_NAMES, "sens_flagging": "sensitivity at the flagging threshold",
                 "spec_flagging": "specificity at the flagging threshold"}


def _part_text(path: tuple) -> str:
    """A results.json path, for readers: its part, then the arm, stage and set."""
    if not path:
        return "–"
    head, *rest = path
    return ", ".join([RESULT_PART.get(head, head), *(set_label(p) for p in rest)])


def sec_resamples(ctx: Ctx) -> list[str]:
    """SAP §4.1, §7.5: the resamples left out of each flagged estimate's interval, from results.json's n_undefined."""
    res = ctx.need_results()
    n_boot = res.get("n_boot")
    every = [(p, e) for p, e in _estimates({k: v for k, v in res.items() if k not in ("stamp", "constants")})
             if isinstance(e.get("n_undefined"), int)]
    flagged = [(p, e) for p, e in every if e.get("flagged") is True]
    some = [(p, e) for p, e in every if e["n_undefined"] > 0]
    lines = [f"A bootstrap resample in which a statistic is undefined (for example a hospital resample without a "
             f"positive slide) is left out of that statistic's interval; an interval is flagged (†) if more than "
             f"{ctx.flag_share} of the {n_boot} resamples are left out (SAP §4.1, §7.5). Of {len(every)} intervals in "
             f"results.json, {len(some)} have resamples left out and {len(flagged)} are flagged. Every interval's "
             "count is the n_undefined column of `runs/results/tables/*.csv`.", ""]
    if not flagged:
        return [*lines, "No estimate is flagged." + (f" The most resamples left out of any interval: "
                                                     f"{max(e['n_undefined'] for _, e in some)}." if some else ""), ""]
    groups: dict[tuple, list[str]] = {}
    for p, e in flagged:
        groups.setdefault(p[:-1], []).append(f"{ESTIMATE_NAME.get(p[-1], p[-1])}: {e['n_undefined']}")
    return [*lines, f"**Resamples left out, per flagged estimate** (of {n_boot}):", "",
            *table(["analysis", "flagged estimates: resamples left out"],
                   [[_part_text(k), "; ".join(v)] for k, v in groups.items()])]


SECTION_FILE = {"Flow of slides and patients": "runs/results/results.json (counts)",
                "Set characteristics": "runs/results/results.json (counts, sets)"}
SECTION_FILE.update({t: "runs/results/results.json" for t in (
    "H1 and H2", "Operating points", "Calibration", "Patient level", "Per hospital", "Adaptation", "Arms",
    "Tumour size", "Sensitivity analyses", "Deviations", "Software", "Resamples left out")})
SECTION_FILE["Explainability"] = "runs/explain/explain.json"


# --- the document -------------------------------------------------------------------------------------------------

def build_document(ctx: Ctx, notes: list[str]) -> str:
    res = ctx.results
    commit = _g(res, "stamp", "stamp_commit") or ctx.gate.get("stamp_commit") or "unknown"
    sections: list[tuple[str, Callable[[], list[str]]]] = [
        ("Flow of slides and patients", lambda: sec_flow(ctx)),
        ("Set characteristics", lambda: sec_characteristics(ctx)),
        ("H1 and H2", lambda: sec_hypotheses(ctx, notes)),
        ("Operating points", lambda: sec_operating(ctx)),
        ("Calibration", lambda: sec_calibration(ctx, notes)),
        ("Patient level", lambda: sec_patient(ctx)),
        ("Per hospital", lambda: sec_hospital(ctx, notes)),
        ("Adaptation", lambda: sec_adaptation(ctx, notes)),
        ("Arms", lambda: sec_arms(ctx, notes)),
        ("Tumour size", lambda: sec_size(ctx)),
        ("Sensitivity analyses", lambda: sec_sensitivity(ctx)),
        ("Explainability", lambda: sec_explain(ctx, notes)),
        ("Deviations", lambda: sec_deviations(ctx)),
        ("Software", lambda: sec_software(ctx)),
        ("Resamples left out", lambda: sec_resamples(ctx)),
    ]
    doc = ["# Results", "",
           f"> **Do not edit.** Generated by `cm report` from `runs/results/results.json` (stamp-2 commit "
           f"`{commit}`), `runs/results/tables/`, `runs/explain/`, `docs/data-validation.md` and "
           "`docs/data/c17_split.csv`. Change the inputs and run the command again.", "",
           "Every number is copied from a result file. Estimates are given as point (95 % CI), to 3 decimals, with n. "
           "Only H1 and H2 are decided, as a fixed sequence (SAP §4.2); every other result is descriptive and "
           "exploratory, with an unadjusted interval. The author is a physician, not a pathologist.", "",
           ctx.flag_text + " Section 15 gives the number of resamples left out for each flagged estimate.", "",
           "**One seed.** Every model was trained with one master seed (1); multiple seeds are out of scope, so the "
           "intervals do not include seed-to-seed variation (SAP §6.7).", "",
           "**No demographics.** The public data carry no age, sex or other patient characteristics, so fairness "
           "across patient groups cannot be assessed; the hospitals are the only groups compared (SAP §8, "
           "TRIPOD+AI item 14).", ""]
    for k, (title, build) in enumerate(sections, 1):
        doc += [f"## {k}. {title}", ""]
        doc += guarded(SECTION_FILE.get(title, "results.json"), build)
    return "\n".join(doc).rstrip() + "\n"


def run(paths: Paths) -> dict:
    """The gate (evaluate.check_stamp2, which raises EvaluationError), then docs/results.md and docs/figures/.
    Returns {"results_md", "figures"}: the file written and the figure files written."""
    gate = evaluate.check_stamp2(paths)
    results, bad = _load_results(paths)
    ctx = Ctx(paths, gate, results, paths.root / "docs", bad)
    notes: list[str] = []
    doc = build_document(ctx, notes)
    ctx.out.mkdir(parents=True, exist_ok=True)
    out = ctx.out / "results.md"
    out.write_text(doc)
    return {"results_md": out, "figures": sorted(set(notes))}
