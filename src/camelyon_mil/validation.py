"""docs/data-validation.md: the data checks of spec §4.5, gathered from the files the checks wrote.

`cm data-report` recomputes only the manifest counts and the fetch provenance; every other section reads the CSVs of
the check command it names, and says "not run yet" while its file is missing. The report is generated: change a
check, then rerun it and this command."""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .config import Paths
from .features import FeatureSetError, feature_files
from .gitinfo import git_head
from .hospitals import FIELDS
from .manifest import check_written
from .overlap import FINE_UM_PER_PX, MIN_SCORE, REFINE_MIN
from .store import read_attrs

C16_TEST_POSITIVE = 49     # CAMELYON16 test: 49 slides with metastases, 80 without (Ehteshami Bejnordi et al. 2017)
C16_TEST_NEGATIVE = 80
PLANNING_AUC = 0.95
ROLES = ("adaptation", "held-out", "excluded")


def hanley_mcneil_halfwidth(auc: float, n_pos: int, n_neg: int, z: float = 1.959964) -> float:
    """Half-width of a 95 % CI of an AUC (Hanley & McNeil, Radiology 1982), for planning only."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return z * math.sqrt(var)


def _rows(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def _not_run(*commands: str) -> str:
    return "not run yet: " + ", then ".join(f"`{c}`" for c in commands)


def _integrity(paths: Paths) -> list[str]:
    try:
        files = feature_files(paths, "c16")
    except FeatureSetError as e:
        return [f"The CAMELYON16 feature files cannot be read: {e}"]
    if not files:
        return [_not_run("cm extract --set c16")]
    n: Counter = Counter()
    for p in files.values():
        a = read_attrs(p)
        n[(a.get("fetch", "unknown"), bool(a.get("md5_verified", False)))] += 1
    rows = [{"fetch": f, "md5_verified": "yes" if v else "no", "slides": k} for (f, v), k in sorted(n.items())]
    return [f"CAMELYON16, {len(files)} feature files, by how each slide was fetched:",
            _table(rows, ["fetch", "md5_verified", "slides"]),
            "A range-fetched slide's MD5 cannot be checked; its integrity rests on the checks of "
            "`docs/notes/range-reads.md`.",
            "CAMELYON17: pending, until the CAMELYON17 extraction (Plan 3)."]


def _counts(paths: Paths) -> list[str]:
    try:
        problems = check_written(paths)
    except FileNotFoundError:
        return [_not_run("cm metadata")]
    if not problems:
        return ["The manifest reproduces the documented counts (spec §2)."]
    return ["The manifest differs from the documented counts:", "\n".join(f"- {p}" for p in problems)]


def _hospitals(paths: Paths) -> list[str]:
    centres = _rows(paths.qc / "hospital_centres.csv")
    if centres is None:
        return [_not_run("cm probe --set c16", "cm probe --set c17", "cm qc-hospitals")]
    cols = ["dataset", "center", "slides"] + [c for f in ("manufacturer", "mpp", "tile", "compression", "jpegtables")
                                               for c in (f, f + "_share")]
    full = [m for m in _rows(paths.qc / "hospital_matches.csv") or [] if int(m["fields_equal"]) == len(FIELDS)]
    out = ["Each centre's most common value per field, and the share of its slides that have it "
           "(`data/qc/hospital_centres.csv`):", _table(centres, cols),
           f"CAMELYON17 centres equal to a CAMELYON16 centre on all {len(FIELDS)} fields: "
           + (", ".join(f"c17 {m['c17_center']} = c16 {m['c16_center']}" for m in full) or "none") + "."]
    decision = _rows(paths.docs_data / "hospital-mapping.csv")
    if decision is None:
        out.append("The owner's decision: not recorded yet (`docs/data/hospital-mapping.csv`).")
    else:
        out += ["The owner's decision (`docs/data/hospital-mapping.csv`; the centres with `in_c16 = no` are the H2 "
                "set):", _table(decision, ["dataset", "center", "hospital", "in_c16", "basis"])]
    return out


def _overlap(paths: Paths) -> list[str]:
    cands = _rows(paths.qc / "overlap_candidates.csv")
    if cands is None:
        return [_not_run("cm probe --set c17", "cm qc-overlap")]
    kinds = Counter(c["kind"] for c in cands)
    out = [f"Candidate pairs (coarse registration score ≥ {REFINE_MIN} or among a slide's best 3, then band-passed "
           f"score at {FINE_UM_PER_PX:g} µm/px ≥ {MIN_SCORE}): "
           + ", ".join(f"{k} {kinds[k]}" for k in ("c16-c17", "c17-c17", "c16-c16")) + "."]
    if nearest := _rows(paths.qc / "overlap_nearest.csv"):
        sc = [float(r["score_c16"]) for r in nearest if r["score_c16"] != ""]
        if sc:
            out.append(f"Each CAMELYON17 slide's best CAMELYON16 fine score: max {max(sc):.3f}, median "
                       f"{statistics.median(sc):.3f}, over {len(sc)} slides.")
    dups = _rows(paths.docs_data / "c17_duplicates.csv")
    if dups is None:
        out.append("The owner's verdicts: not recorded yet (`docs/data/c17_duplicates.csv`).")
    else:
        confirmed = [r for r in dups if r["decision"] == "duplicate"]
        out.append(f"The owner's verdicts: candidates judged: {len(dups)}; duplicates: {len(confirmed)}"
                   + (" (" + ", ".join(f"{r['c17_slide']} = {r['other_slide']}" for r in confirmed) + ")"
                      if confirmed else "") + ".")
    if (split_rows := _rows(paths.docs_data / "c17_split.csv")) is not None:
        excluded = [r["patient_id"] for r in split_rows if r["role"] == "excluded"]
        out.append(f"Patients excluded from the held-out set: {', '.join(excluded) or 'none'}.")
    return out


def _tissue(paths: Paths) -> list[str]:
    out = []
    if (cov := _rows(paths.qc / "tumour_coverage.csv")) is None:
        out.append(_not_run("cm qc-tumour"))
    else:
        tot = {k: sum(int(r[k]) for r in cov)
               for k in ("lesions", "lesions_missed", "lesions_unmeasured", "lesions_excluded")}
        worst = min(cov, key=lambda r: float(r["pct_in_tiles"]))
        out.append(f"Tumour coverage (`cm qc-tumour`, the gate): {tot['lesions']} lesions on {len(cov)} CAMELYON16 "
                   f"train tumour slides; {tot['lesions_missed']} missed, {tot['lesions_unmeasured']} unmeasured, "
                   f"{tot['lesions_excluded']} wholly inside exclusions. Least tumour area in kept tiles: "
                   f"{float(worst['pct_in_tiles']):.1f} % ({worst['slide_id']}).")
    if (dice := _rows(paths.qc / "tissue_dice.csv")) is None:
        out.append(_not_run("cm qc-tissue"))
    else:
        parts = []
        for k in ("dice", "precision", "recall"):
            v = [float(r[k]) for r in dice]
            w = min(dice, key=lambda r: float(r[k]))
            parts.append(f"{k} median {statistics.median(v):.3f}, min {min(v):.3f} ({w['slide_id']})")
        out.append(f"Agreement with the official CAMELYON16 tissue masks (`cm qc-tissue`, descriptive), "
                   f"{len(dice)} slides: " + "; ".join(parts) + ".")
    if (gl := _rows(paths.qc / "glass.csv")) is None:
        out.append(_not_run("cm qc-glass"))
    else:
        for ds in ("c16", "c17"):
            rs = [r for r in gl if r["dataset"] == ds]
            fl = [r for r in rs if r["flagged"] == "True"]
            out.append(f"Tinted glass, {ds}: {len(fl)} of {len(rs)} slides flagged" + (":" if fl else "."))
            if fl:
                out.append(_table(fl, ["slide_id", "center", "tinted", "glass", "mask_fraction", "guard_mask_fraction",
                                       "recall", "guard_recall"]))
        out.append("The decision for CAMELYON17: `docs/notes/tissue-mask.md`, *CAMELYON17: the tinted-glass "
                   "decision*.")
    return out


def _exclusions(paths: Paths) -> list[str]:
    def listed(path: Path, absent: str) -> str:
        rows = _rows(path)
        return absent if rows is None else (", ".join(r["slide_id"] for r in rows) or "none")
    c17_extracted = (paths.features / "c17").exists()
    return [f"CAMELYON16 extraction: {listed(paths.logs / 'failures-c16.csv', 'none')}.",
            "CAMELYON17 extraction: " + (listed(paths.logs / "failures-c17.csv", "none") if c17_extracted
                                         else "not run yet (Plan 3)") + ".",
            f"CAMELYON16 probe: {listed(paths.qc / 'probe' / 'c16' / 'failures.csv', 'not run yet')}.",
            f"CAMELYON17 probe: {listed(paths.qc / 'probe' / 'c17' / 'failures.csv', 'not run yet')}.",
            "Only a technical failure excludes a slide (spec §4.5, check 6)."]


def _split_counts(paths: Paths) -> list[dict] | None:
    return _rows(paths.meta / "c17_split_counts.csv")


def _sum(rows: list[dict], col: str) -> int | str:
    """The column's total; "–" for the class columns of excluded patients, which split.py leaves blank."""
    values = [r[col] for r in rows]
    return "–" if "" in values else sum(int(v) for v in values)


def _split(paths: Paths) -> list[str]:
    if (counts := _split_counts(paths)) is None:
        return [_not_run("cm split")]
    cols = ["center", "role", "patients", "patients_positive", "slides", "slides_negative", "slides_itc",
            "slides_micro", "slides_macro"]
    totals = [{"center": "all", "role": role, **{c: _sum(rs, c) for c in cols[2:]}}
              for role in ROLES if (rs := [r for r in counts if r["role"] == role])]
    return ["Patients and slides per centre and role (`data/meta/c17_split_counts.csv`: counts only, no slide's "
            "label):", _table(counts + totals, cols),
            "The split: `docs/data/c17_split.csv` (seed `config.SPLIT_SEED`, drawn once)."]


def _pos_neg(rows: list[dict]) -> tuple[int, int]:
    """Slides positive (micro or macro) and negative (no tumour, or ITC only: negative in the main analysis)."""
    return (sum(int(r["slides_micro"]) + int(r["slides_macro"]) for r in rows),
            sum(int(r["slides_negative"]) + int(r["slides_itc"]) for r in rows))


def _precision(paths: Paths) -> list[str]:
    rows = [{"set": "CAMELYON16 test", "positive": C16_TEST_POSITIVE, "negative": C16_TEST_NEGATIVE}]
    counts = _split_counts(paths)
    if counts is not None:
        held = [r for r in counts if r["role"] == "held-out"]
        p, n = _pos_neg(held)
        rows.append({"set": "CAMELYON17 held-out, all centres", "positive": p, "negative": n})
        if (mapping := _rows(paths.docs_data / "hospital-mapping.csv")) is not None:
            new = sorted({int(m["center"]) for m in mapping if m["dataset"] == "c17" and m["in_c16"] == "no"})
            p, n = _pos_neg([r for r in held if int(r["center"]) in new])
            rows.append({"set": f"H2: the new hospitals (centres {', '.join(map(str, new))}), pooled",
                         "positive": p, "negative": n})
        for c in sorted({int(r["center"]) for r in held}):
            p, n = _pos_neg([r for r in held if int(r["center"]) == c])
            rows.append({"set": f"CAMELYON17 held-out, centre {c}", "positive": p, "negative": n})
    for r in rows:
        r["half-width"] = (f"{hanley_mcneil_halfwidth(PLANNING_AUC, r['positive'], r['negative']):.3f}"
                           if r["positive"] and r["negative"] else "–")
    out = [f"The 95 % half-width of an AUC of {PLANNING_AUC} (Hanley–McNeil), for planning. Slides count as positive "
           "with micro- or macrometastases, as negative without tumour or with ITC only:",
           _table(rows, ["set", "positive", "negative", "half-width"]),
           "Hanley–McNeil treats slides as independent. On CAMELYON17 the SAP's bootstrap resamples patients (5 "
           "nodes each), so its intervals will be wider."]
    if counts is None:
        out.append(_not_run("cm split"))
    return out


SECTIONS: tuple[tuple[str, Callable[[Paths], list[str]]], ...] = (
    ("1. Slide integrity (spec §4.5, check 1)", _integrity),
    ("2. Manifest counts (check 2)", _counts),
    ("3. Hospital mapping (check 3)", _hospitals),
    ("4. CAMELYON16/17 overlap (check 4)", _overlap),
    ("5. Tissue detection (check 5)", _tissue),
    ("6. Exclusions (check 6)", _exclusions),
    ("7. The CAMELYON17 split", _split),
    ("8. Precision of the planned estimates", _precision),
)


def build_report(paths: Paths) -> str:
    try:
        head = git_head(paths.root)
    except RuntimeError:
        head = "unknown (not a git repository)"
    parts = ["# Data validation",
             f"Generated by `cm data-report` on {datetime.now(UTC):%Y-%m-%d} at git commit {head}. Do not edit: "
             "rerun the checks and the command."]
    for title, section in SECTIONS:
        parts += [f"## {title}", *section(paths)]
    return parts[0] + "\n" + "\n\n".join(parts[1:]) + "\n"


def write_report(paths: Paths) -> Path:
    out = paths.root / "docs" / "data-validation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(paths))
    return out
