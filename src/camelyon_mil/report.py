"""The generated report (SAP §8): the figures of docs/figures/ and docs/results.md, from the result files alone.

`cm report` runs after `cm evaluate`, `cm explain-maps` and `cm explain-eval`. It calls evaluate.check_stamp2 first,
then reads only runs/results/results.json and tables/*.csv, runs/explain/ (explain.json, the CSVs, the maps and
galleries), the frozen predictions of model M (to rank the example slides), docs/data-validation.md and
docs/data/c17_split.csv.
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

from . import evaluate
from .config import ERROR_CATEGORIES, H1_ANCHOR, H2_ANCHOR, H2_CENTRES, Paths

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
DAGGER = ("† More than 1 % of the bootstrap resamples were left out because the statistic was undefined in them; the "
          "interval is flagged as unreliable (SAP §4.1, §4.2).")


class NotRun(Exception):
    """An input of a section or figure is missing: the section is left out, with this reason."""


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

    @property
    def tables(self) -> Path:
        return self.paths.runs / "results" / "tables"

    @property
    def explain(self) -> Path:
        return self.paths.runs / "explain"

    def need_results(self) -> dict:
        if self.results is None:
            raise NotRun("runs/results/results.json is missing")
        return self.results

    def csv(self, path: Path) -> list[dict]:
        if not path.is_file():
            raise NotRun(f"{path.relative_to(self.paths.root).as_posix()} is missing")
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def explain_json(self) -> dict:
        p = self.explain / "explain.json"
        if not p.is_file():
            raise NotRun("runs/explain/explain.json is missing (cm explain-maps and cm explain-eval)")
        return json.loads(p.read_text())


def _load_results(paths: Paths) -> dict | None:
    p = paths.runs / "results" / "results.json"
    return json.loads(p.read_text()) if p.is_file() else None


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


def _anchor_text(ax) -> None:
    ax.text(0.97, 0.04, f"Reference AUCs (SAP §2.2), 11 pathologists:\nbest {H1_ANCHOR:.3f} (H1 anchor), "
                        f"mean {H2_ANCHOR:.3f} (H2 anchor)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.7"})


def _roc_points(rows: list[dict], arm: str, stage: str, set_name: str, level: str = "slide"):
    pts = [(float(r["fpr"]), float(r["tpr"])) for r in rows
           if (r["arm"], r["stage"], r["set"], r["level"]) == (arm, stage, set_name, level)]
    return ([p[0] for p in pts], [p[1] for p in pts]) if pts else None


def _roc_axes(title: str):
    fig = _fig(5.2, 5.2)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="1 - specificity", ylabel="sensitivity", title=title)
    ax.set_aspect("equal")
    return fig, ax


def fig_roc_c16(ctx: Ctx, path: Path) -> None:
    res, rows = ctx.need_results(), ctx.csv(ctx.tables / "roc_curves.csv")
    pts = _roc_points(rows, MAIN, "unadapted", "c16-test")
    if pts is None:
        raise NotRun("roc_curves.csv has no curve of M on C16-test")
    e = _g(res, "slide_level", MAIN, "unadapted", "c16-test") or {}
    fig, ax = _roc_axes("Model M on C16-test (unadapted)")
    ax.plot(*pts, color="C0", lw=1.6, label=f"M: AUC {est(e.get('auc'))}, n = {e.get('n')}")
    _anchor_text(ax)
    ax.legend(loc="lower right", fontsize=7, bbox_to_anchor=(1.0, 0.16))
    _save(fig, path)


def fig_roc_c17(ctx: Ctx, path: Path) -> None:
    res, rows = ctx.need_results(), ctx.csv(ctx.tables / "roc_curves.csv")
    pts = _roc_points(rows, MAIN, "unadapted", "c17-h2")
    if pts is None:
        raise NotRun("roc_curves.csv has no curve of M on C17-H2")
    sl = _g(res, "slide_level", MAIN, "unadapted") or {}
    fig, ax = _roc_axes("Model M on C17-H2 (unadapted)")
    for c in H2_CENTRES:
        p = _roc_points(rows, MAIN, "unadapted", f"c17-held-centre{c}")
        if p is not None:
            ax.plot(*p, lw=0.9, alpha=0.5, label=f"centre {c}: AUC {est(_g(sl, f'c17-held-centre{c}', 'auc'))}")
    e = sl.get("c17-h2") or {}
    ax.plot(*pts, color="C0", lw=1.8, label=f"C17-H2: AUC {est(e.get('auc'))}, n = {e.get('n')}")
    _anchor_text(ax)
    ax.legend(loc="lower right", fontsize=6, bbox_to_anchor=(1.0, 0.16))
    _save(fig, path)


def fig_calibration(ctx: Ctx, path: Path) -> None:
    rows = ctx.csv(ctx.tables / "calibration_curves.csv")
    fig = _fig(5.6, 5.2)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--", label="ideal")
    drawn = False
    for k, stage in enumerate(STAGES):
        rs = [r for r in rows if (r["arm"], r["stage"], r["set"]) == (MAIN, stage, "c17-held")]
        pts = [(float(r["p"]), _num(r["observed"]), _num(r["lo"]), _num(r["hi"])) for r in rs]
        pts = [t for t in pts if None not in t]
        if not pts:
            continue
        drawn = True
        x = [t[0] for t in pts]
        ax.plot(x, [t[1] for t in pts], color=f"C{k}", lw=1.4, label=stage)
        ax.fill_between(x, [t[2] for t in pts], [t[3] for t in pts], color=f"C{k}", alpha=0.15, lw=0)
    if not drawn:
        raise NotRun("calibration_curves.csv has no curve of M on C17-held")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted probability", ylabel="observed proportion",
           title="Model M on C17-held: lowess calibration, 95 % bands")
    ax.legend(fontsize=7, loc="upper left")
    _save(fig, path)


def _forest(ax, rows: Sequence[tuple[str, dict | None]], xlabel: str, ref: float | None = None) -> None:
    rows = [(label, s) for label, s in rows if _num(_g(s, "point")) is not None]
    for i, (_, s) in enumerate(rows):
        p, lo, hi = _num(s["point"]), _num(s.get("lo")), _num(s.get("hi"))
        xerr = [[p - lo], [hi - p]] if lo is not None and hi is not None else None
        ax.errorbar([p], [i], xerr=xerr, fmt="s" if not s.get("flagged") else "D", color="C0", capsize=2, ms=4, lw=1)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    if ref is not None:
        ax.axvline(ref, color="0.5", lw=0.8, ls="--")


def fig_forest_adaptation(ctx: Ctx, path: Path) -> None:
    ad = _g(ctx.need_results(), "adaptation", MAIN)
    if not ad:
        raise NotRun("results.json has no adaptation of M")
    fig = _fig(13, 6.5)
    axes = fig.subplots(2, 3, squeeze=False)
    for ax, stat in zip(axes.ravel(), evaluate.ADAPT_STATS, strict=True):
        rows = [(f"{pair.replace(' minus ', ' - ')}, {set_label(s)}", _g(ad, pair, s, stat))
                for pair in (f"{a} minus {b}" for a, b in evaluate.ADAPT_PAIRS) for s in ("c17-held", "c17-h2")]
        _forest(ax, rows, f"difference in {stat}", ref=0.0)
        ax.set_title(stat, fontsize=8)
    _save(fig, path)


def fig_forest_arms(ctx: Ctx, path: Path) -> None:
    arms = _g(ctx.need_results(), "arms")
    if not arms:
        raise NotRun("results.json has no arm comparison")
    rows = [(f"{x} - {z}, {set_label(s)}", _g(arms, f"{x} minus {z}", "unadapted", s, "auc"))
            for s in ("c16-test", "c17-h2") for x, z in evaluate.ARM_PAIRS]
    fig = _fig(7.5, 4.2)
    ax = fig.subplots()
    _forest(ax, rows, "paired difference in AUC (unadapted)", ref=0.0)
    ax.set_title("The five arm comparisons", fontsize=9)
    _save(fig, path)


def fig_forest_hospitals(ctx: Ctx, path: Path) -> None:
    res = ctx.need_results()
    rows = [(f"C17 centre {c}", _g(res, "slide_level", MAIN, "unadapted", f"c17-held-centre{c}", "auc"))
            for c in _centres(res, "c17-held")]
    rows += [(f"C16 centre {c}", _g(res, "slide_level", MAIN, "unadapted", f"c16-test-centre{c}", "auc"))
             for c in _centres(res, "c16-test")]
    if not rows:
        raise NotRun("results.json has no per-hospital AUC")
    fig = _fig(6.5, 3.8)
    ax = fig.subplots()
    _forest(ax, rows, "AUC of M, unadapted", ref=0.5)
    ax.set_title("AUC per hospital", fontsize=9)
    _save(fig, path)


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
    ax.set_xticks(list(xs), [n.replace("pct", " %").replace("top", "top ") for n in names], fontsize=8)
    ax.set(ylabel="median drop in the ensemble logit", title="Deletion test, true-positive C16-test slides")
    ax.legend(fontsize=7)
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
    fig_dir = ctx.out / "figures"
    try:
        builder(ctx, fig_dir / name)
    except NotRun as e:
        (fig_dir / name).unlink(missing_ok=True)
        return [f"*Figure `{name}`: not run ({e}).*", ""]
    notes.append(name)
    return [f"![{caption}](figures/{name})", "", f"*{caption}*", ""]


def sec_flow(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    counts = res.get("counts") or {}
    rows = []
    for s in ("c16-test", "c17-held", "c17-h2"):
        c = counts.get(s)
        if c:
            rows.append([set_label(s), c.get("slides"), c.get("scored"), c.get("failed"), c.get("patients", "–"),
                         c.get("patients_scored", "–"), c.get("patients_with_a_failed_node", "–"),
                         c.get("patients_without_a_scored_node", "–")])
    lines = ["Slides and patients through the analysis sets (a slide is excluded only for a technical failure, "
             "SAP §5.6, §7.6).", ""]
    lines += table(["set", "slides", "scored", "failed", "patients", "patients scored", "with a failed node",
                    "without a scored node"], rows)
    if (n := counts.get("c17-excluded-patients")) is not None:
        lines += [f"CAMELYON17 patients excluded from the held-out set (near-duplicates, SAP §5.5): {n}.", ""]
    lines += _validation_lines(ctx)
    return lines


def _validation_lines(ctx: Ctx) -> list[str]:
    p = ctx.paths.root / "docs" / "data-validation.md"
    if not p.is_file():
        return ["Data validation: not run (docs/data-validation.md is missing).", ""]
    keep = [ln for ln in p.read_text().splitlines()
            if ln.startswith(("CAMELYON16, ", "The owner's verdicts", "Patients excluded from"))]
    return [*(f"- {ln}" for ln in keep), "", "The checks are in `docs/data-validation.md`.", ""]


def sec_characteristics(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    counts = res.get("counts") or {}
    lines = []
    sets = res.get("sets") or {}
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
    h1, h2 = res.get("h1"), res.get("h2")
    if not h1 or not h2:
        raise NotRun("results.json has no h1 and h2")
    a1, a2 = h1["anchor"], h2["anchor"]
    lines = [f"**H1: {'met' if h1.get('met') else 'not met'}.** The AUC of model M, unadapted, on C16-test is "
             f"{est(h1['auc'])}, n = {n_text(h1)}; the rule is a lower 95 % bound above {a1:.3f}, the best "
             f"pathologist under time pressure (SAP §4.2, §7.2).", ""]
    if h1.get("met") is True and h2.get("status") == "tested":
        h2_text = (f"**H2: {'met' if h2.get('met') else 'not met'}.** The AUC of model M, unadapted, on C17-H2 "
                   f"(centres {', '.join(map(str, h2['centres']))}) is {est(h2['auc'])}, n = {n_text(h2)} slides of "
                   f"{h2.get('n_patients')} patients; the rule is a lower 95 % bound above {a2:.3f}, the mean of the "
                   "11 pathologists.")
    else:
        h2_text = (f"**H2: not tested (H1 not met); descriptive only.** The AUC of model M, unadapted, on C17-H2 is "
                   f"{est(h2['auc'])}, n = {n_text(h2)} slides of {h2.get('n_patients')} patients; no decision is "
                   f"drawn against {a2:.3f} (SAP §4.2).")
    lines += [h2_text, ""]
    sb = h2.get("slide_bootstrap")
    dl = h1.get("delong")
    lines += table(["analysis", "n", "AUC (95 % CI)"],
                   [["H1: M on C16-test (stratified bootstrap)", n_text(h1), est(h1["auc"])],
                    ["H1: DeLong interval (SAP §7.4, 3)", n_text(h1), est(dl)],
                    ["H2: M on C17-H2 (patient bootstrap within hospital)", n_text(h2), est(h2["auc"])],
                    ["H2: slide bootstrap, ignoring patients (SAP §7.4, 3)", n_text(h2), est(sb)]])
    lines += _figure_line(ctx, "roc_c16_test.png", "ROC of model M on C16-test", fig_roc_c16, notes)
    lines += _figure_line(ctx, "roc_c17_h2.png", "ROC of model M on C17-H2, with each hospital's curve", fig_roc_c17,
                          notes)
    lines += [f"The reference AUCs are the two SAP anchors: {H1_ANCHOR:.3f}, the best pathologist, and "
              f"{H2_ANCHOR:.3f}, the mean of the 11 pathologists (SAP §2.2). No individual pathologist is drawn.", ""]
    return lines


def _thr(res: dict, stage: str) -> tuple[str, str]:
    t = _g(res, "thresholds", MAIN, stage) or {}
    return (f"{t['triage']:.3f}" if "triage" in t else "n/a", f"{t['flagging']:.3f}" if "flagging" in t else "n/a")


def _m_rows(res: dict) -> list[tuple[str, str, str, dict]]:
    """(set, stage, label, entry) of model M: C16-test unadapted, then C17-held and C17-H2 at each stage."""
    out = [("c16-test", "unadapted")] + [(s, st) for s in ("c17-held", "c17-h2") for st in STAGES]
    return [(s, st, f"{set_label(s)}, {st}", e) for s, st in out if (e := _g(res, "slide_level", MAIN, st, s))]


def sec_operating(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    rows = [[label, *_thr(res, st), n_text(e), est(e.get("sens_triage")), est(e.get("spec_triage")),
             est(e.get("sens_flagging")), est(e.get("spec_flagging"))] for s, st, label, e in _m_rows(res)]
    if not rows:
        raise NotRun("results.json has no slide-level results of M")
    return ["Model M. Triage: the highest threshold with at least 95 % sensitivity; flagging: the lowest with at "
            "least 95 % specificity on the adaptation data (SAP §6.5). Exploratory (SAP §4.2).", "",
            *table(["set, stage", "triage threshold", "flagging threshold", "n", "sensitivity, triage",
                    "specificity, triage", "sensitivity, flagging", "specificity, flagging"], rows)]


def sec_calibration(ctx: Ctx, notes: list[str]) -> list[str]:
    res = ctx.need_results()
    rows = [[label, n_text(e), est(e.get("intercept")), est(e.get("slope")), est(e.get("brier"))]
            for s, st, label, e in _m_rows(res)]
    if not rows:
        raise NotRun("results.json has no slide-level results of M")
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
        raise NotRun("results.json has no patient-level results")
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
        raise NotRun("results.json has no per-hospital results")
    lines = ["Model M, unadapted, slide level at the triage threshold; the last column is the patient-level AUC "
             "(CAMELYON17 only). The hospital numbers are the scanner-defined centres of the data (SAP §5.4).", "",
             *table(["hospital", "n", "AUC", "sensitivity, triage", "specificity, triage", "patient level: n, AUC"],
                    rows)]
    lines += _figure_line(ctx, "forest_hospitals.png", "AUC of M per hospital", fig_forest_hospitals, notes)
    return lines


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
    ad = res.get("adaptation") or {}
    if not _g(ad, MAIN):
        raise NotRun("results.json has no adaptation of M")
    head = ["step", "set", "n", *evaluate.ADAPT_STATS]
    lines = ["Model M: paired differences between the stages (the later minus the earlier), on one set of resamples "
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
    arms = ctx.need_results().get("arms")
    if not arms:
        raise NotRun("results.json has no arm comparison")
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
        raise NotRun("results.json has no sensitivity by tumour size")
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
    lines += ["**4. Worst case** (technically failed slides count as misclassified, SAP §7.6)", ""]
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
    lines += ["**5. The hospital mapping** (H2 again with the other two assignments the scanner evidence allows)", ""]
    lines += (table(["new hospitals", "n", "AUC", "lower bound above the H2 anchor"],
                    [[", ".join(map(str, e.get("centres", []))), n_text(e), est(e.get("auc")),
                      {True: "yes", False: "no"}.get(e.get("lo_above_h2_anchor"), "–")] for e in hm.values()])
              if hm else ["Not run: results.json has no hospital-mapping analysis.", ""])
    # (6) test_116
    t = res.get("test_116")
    lines += ["**6. H1 without test_116** (it shares a pathology case with a training slide, SAP §3.2)", ""]
    lines += ([f"AUC {est(t['auc'])}, n = {n_text(t)}; lower bound above {H1_ANCHOR:.3f}: "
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
    ex = ctx.explain_json()
    loc, dele, err = ex.get("localisation") or {}, ex.get("deletion") or {}, ex.get("error_review") or {}
    lines = ["Explanations are claims, so they are checked like claims (SAP §7.7). All on the CAMELYON16 test "
             "slides, model M's ensemble.", "", "**Localisation.** Tile-level AUC of the contributions against the "
             "tumour annotation, per slide with a metastasis.", ""]
    if loc.get("n_scored"):
        lines += [f"{loc['n_scored']} of {loc['n_positive']} positive slides scored; median tile AUC "
                  f"{loc['median']:.3f}, interquartile range {loc['q1']:.3f} to {loc['q3']:.3f}.", ""]
    else:
        lines += [f"No positive slide was scored ({loc.get('n_positive', 'n/a')} positive slides).", ""]
    nt, am = ex.get("no_tumour_tile") or [], ex.get("annotation_missing") or []
    ne = ex.get("not_exhaustively_annotated") or []
    status = ex.get("annotation_http_status") or {}
    lines += [f"- slides with no tumour tile (no AUC): {len(nt)}" + (f" ({', '.join(nt)})" if nt else ""),
              f"- slides without an annotation: {len(am)}" + (f" ({_missing_text(am, status)})" if am else ""),
              "- slides the dataset's notes list as not exhaustively annotated, reported separately: "
              + (", ".join(ne) if ne else "none"), ""]
    lines += ["**Deletion test.** The true-positive slides at the triage threshold; the drop in the ensemble logit "
              "when the top tiles are removed, against the same number of random tiles (mean of 100 draws).", ""]
    cond = dele.get("conditions") or {}
    if cond:
        lines += [f"{dele.get('n_slides')} true-positive slides.", "",
                  *table(["tiles removed", "slides", "skipped", "median drop, top", "median drop, random",
                          "ratio top / random"],
                         [[k, v["n_slides"], v["n_skipped"],
                           f"{v['median_top_drop']:.3f}" if _num(v.get("median_top_drop")) is not None else "n/a",
                           f"{v['median_random_drop']:.3f}" if _num(v.get("median_random_drop")) is not None
                           else "n/a",
                           f"{v['ratio']:.2f}" if _num(v.get("ratio")) is not None else "n/a"]
                          for k, v in cond.items()])]
        lines += _figure_line(ctx, "deletion.png", "Median logit drop, top tiles against random tiles", fig_deletion,
                              notes)
    else:
        lines += ["Not run: explain.json has no deletion result.", ""]
    lines += ["**Error review.** Every false negative and false positive of model M at the triage threshold on "
              f"C16-test: {err.get('false_negatives', 'n/a')} false negatives, {err.get('false_positives', 'n/a')} "
              "false positives. The reviewer is the author, a physician but not a pathologist: each category is the "
              "author's reading of the thumbnail, the contribution map and the 8 top tiles, not a pathologist's "
              "diagnosis (SAP §7.7).", ""]
    try:
        rev = _read_review(ctx)
    except NotRun:
        lines += ["Error-review categories: not run (runs/explain/error_review/error_review.csv is missing).", ""]
    else:
        cnt = Counter((r["error"], r["category"] or "not yet reviewed") for r in rev)
        cats = [*ERROR_CATEGORIES, "not yet reviewed"]
        lines += table(["category", "false negatives", "false positives"],
                       [[c, cnt[("FN", c)], cnt[("FP", c)]] for c in cats])
    lines += _examples_lines(ctx, notes)
    lines += _cluster_lines(ctx)
    return lines


def _examples_lines(ctx: Ctx, notes: list[str]) -> list[str]:
    try:
        copied = copy_examples(ctx, ctx.out / "figures")
    except NotRun as e:
        return [f"**Example maps and galleries:** not run ({e}).", ""]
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


def _cluster_lines(ctx: Ctx) -> list[str]:
    try:
        rows = ctx.csv(ctx.explain / "clusters.csv")
    except NotRun as e:
        return [f"**Morphology clusters:** not run ({e}).", ""]
    size, slides = Counter(r["cluster"] for r in rows), {}
    for r in rows:
        slides.setdefault(r["cluster"], set()).add(r["slide_id"])
    return ["**Morphology clusters** (descriptive): k-means on the Phikon-v2 vectors of the top 1 % contributing "
            "tiles of the C16-test slides; the example tiles are in `runs/explain/clusters.png`.", "",
            *table(["cluster", "tiles", "slides"], [[c, size[c], len(slides[c])] for c in sorted(size, key=int)])]


def sec_deviations(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    devs = res.get("deviations")
    if devs is None:
        raise NotRun("results.json has no deviations list")
    lines = ["Every departure from the SAP after stamp 1 (SAP §4.4), from `docs/data/deviations.csv`, plus the "
             "records `cm evaluate` adds (`--allow-code-change`, `--force`).", ""]
    cols = ("date", "sap_section", "change", "reason", "decided_before", "consequence")
    lines += table(["#", *cols], [[i + 1, *(d.get(c, "") for c in cols)] for i, d in enumerate(devs)])
    for i, d in enumerate(devs):
        if "Firth" in (d.get("change") or ""):
            methods = res.get("recalibration_method") or {}
            lines += [f"**Deviation {i + 1} (Firth's penalised likelihood), per arm:**", ""]
            for arm, m in methods.items():
                fired = [st for st, how in m.items() if how == "firth"]
                lines += [f"- {arm}: " + (f"triggered for the {', '.join(fired)} fit" if fired
                                          else "not triggered (maximum likelihood for every fit)")
                          + " (" + ", ".join(f"{st}: {how}" for st, how in m.items()) + ")"]
            lines += [""]
    if (ch := (res.get("changes_since_stamp") or "").strip()):
        lines += ["**Changes since stamp 2** (code, `pyproject.toml` and `uv.lock` against the stamp's commit):", "",
                  "```", ch, "```", ""]
    return lines


def sec_software(ctx: Ctx) -> list[str]:
    res = ctx.need_results()
    stamp = res.get("stamp") or {}
    lines = [f"- SAP: {res.get('sap')}", f"- evaluation run: {res.get('date')} at code commit "
             f"`{res.get('code_commit')}`; stamp 2 commit `{stamp.get('stamp_commit')}`",
             f"- bootstrap: {res.get('n_boot')} resamples, seed {res.get('boot_seed')}"
             + (" (not the SAP's 10,000: a test or dry run)" if res.get("n_boot_override") else ""),
             f"- report generated with Python {platform.python_version()} on {platform.system()} "
             f"{platform.release()}"]
    for pkg in PACKAGES:
        try:
            lines.append(f"- {pkg} {importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return [*lines, ""]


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
    ]
    doc = ["# Results", "",
           f"> **Do not edit.** Generated by `cm report` from `runs/results/results.json` (stamp-2 commit "
           f"`{commit}`), `runs/results/tables/`, `runs/explain/`, `docs/data-validation.md` and "
           "`docs/data/c17_split.csv`. Change the inputs and run the command again.", "",
           "Every number is copied from a result file. Estimates are given as point (95 % CI), to 3 decimals, with n. "
           "Only H1 and H2 are decided, as a fixed sequence (SAP §4.2); every other result is descriptive and "
           "exploratory, with an unadjusted interval. The author is a physician, not a pathologist.", "", DAGGER, ""]
    for k, (title, build) in enumerate(sections, 1):
        doc += [f"## {k}. {title}", ""]
        try:
            doc += build()
        except NotRun as e:
            doc += [f"Not run: {e}.", ""]
    return "\n".join(doc).rstrip() + "\n"


def run(paths: Paths) -> dict:
    """The gate (evaluate.check_stamp2, which raises EvaluationError), then docs/results.md and docs/figures/.
    Returns {"results_md", "figures"}: the file written and the figure files written."""
    gate = evaluate.check_stamp2(paths)
    ctx = Ctx(paths, gate, _load_results(paths), paths.root / "docs")
    notes: list[str] = []
    doc = build_document(ctx, notes)
    ctx.out.mkdir(parents=True, exist_ok=True)
    out = ctx.out / "results.md"
    out.write_text(doc)
    return {"results_md": out, "figures": sorted(set(notes))}
