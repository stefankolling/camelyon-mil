"""The graphical abstract, docs/figures/graphical_abstract.png, drawn from the result files.

Run from the repository root after `cm evaluate`, `cm explain-maps` and `cm explain-eval`:

    uv run python docs/notes/graphical_abstract.py

The hypothesis numbers come from runs/results/results.json, the explanation numbers from runs/explain/explain.json,
and the inset is model M's contribution map of test_001 (runs/explain/maps/test_001.png). Only the study design is
typed in.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures" / "graphical_abstract.png"

INK, INK2, RULE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
DEV, ADAPT, EVAL = "#257de0", "#00b894", "#f47230"          # categorical slots 1, 3, 2 of the reference palette
FILL = {DEV: "#eef5fd", ADAPT: "#e8f8f4", EVAL: "#fef1ea"}


def panel(ax, x, y, w, h, colour, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", linewidth=1.2,
                                edgecolor=colour, facecolor=FILL[colour]))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.06), w, 0.06, boxstyle="round,pad=0,rounding_size=0.012",
                                linewidth=0, facecolor=colour))
    ax.text(x + 0.012, y + h - 0.03, title, color=SURFACE, fontsize=12, fontweight="bold", va="center")


def blocks(ax, x, y, items, head=9.6, body=9.0, line=0.027, gap=0.016):
    """Heading lines in ink, body lines in the secondary ink, a small gap after each block."""
    for heading, body_lines in items:
        ax.text(x, y, heading, color=INK, fontsize=head, fontweight="bold", va="top")
        y -= line
        for b in body_lines:
            ax.text(x, y, b, color=INK2, fontsize=body, va="top")
            y -= line
        y -= gap


def main() -> None:
    r = json.loads((ROOT / "runs/results/results.json").read_text())
    e = json.loads((ROOT / "runs/explain/explain.json").read_text())
    h1, h2 = r["h1"], r["h2"]
    loc = e["localisation"]
    drop = e["deletion"]["conditions"]["top1pct"]["median_top_drop"]

    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.03, 0.955, "Detecting breast-cancer metastases in lymph-node whole-slide images", color=INK,
            fontsize=20, fontweight="bold", va="center")
    ax.text(0.03, 0.912, "A weakly supervised model developed on CAMELYON16 and validated in five CAMELYON17 "
            "hospitals, under an analysis plan time-stamped before training", color=INK2, fontsize=12.5, va="center")

    top, h, w, gap = 0.865, 0.50, 0.215, 0.028
    xs = [0.03 + i * (w + gap) for i in range(4)]
    y_text = top - 0.085

    panel(ax, xs[0], top - h, w, h, DEV, "1  Data (public, CC0)")
    blocks(ax, xs[0] + 0.012, y_text, [
        ("CAMELYON16: 2 hospitals", ["270 training slides (111 tumour)", "129 test slides (49 with metastases)"]),
        ("CAMELYON17: 5 hospitals", ["100 patients, 500 lymph-node slides", "25 patients for adaptation",
                                     "75 patients held out", "3 hospitals new to the model (H2)"]),
        ("Blinding", ["test and held-out labels sealed in code", "until stamp 2"]),
    ])

    panel(ax, xs[1], top - h, w, h, DEV, "2  Model")
    blocks(ax, xs[1] + 0.012, y_text, [
        ("Slide → 112 µm tissue tiles", ["12.8 million tiles in all"]),
        ("Frozen foundation model", ["Phikon-v2: one 1,024-d feature per tile"]),
        ("Gated attention MIL (ABMIL)", ["slide labels only, HED colour augmentation", "5-fold ensemble, no tuning"]),
        ("Exact explanation", ["tile contributions sum to the slide logit"]),
        ("Triage threshold", ["95 % sensitivity on training out-of-fold"]),
    ])

    panel(ax, xs[2], top - h, w, h, ADAPT, "3  Protected sequence")
    steps = [("Stamp 1", "plan and split, Bitcoin-anchored", True),
             ("Train", "5-fold CV on CAMELYON16 training", False),
             ("Adapt", "recalibrate or fine-tune on 25 patients", False),
             ("Stamp 2", "every model and prediction frozen", True),
             ("Evaluate once", "labels opened for the first time", False)]
    cx = xs[2] + 0.026
    for i, (step, body, stamp) in enumerate(steps):
        y = top - 0.10 - i * 0.083
        if i < len(steps) - 1:
            ax.plot([cx, cx], [y - 0.012, y - 0.083 - 0.012], color=ADAPT, lw=1.6, zorder=2)
        ax.plot(cx, y - 0.012, "o", ms=13, color=ADAPT if stamp else SURFACE, mec=ADAPT, mew=1.8, zorder=3)
        ax.text(cx + 0.022, y, step, color=INK, fontsize=10.5, fontweight="bold", va="top")
        ax.text(cx + 0.022, y - 0.027, body, color=INK2, fontsize=9.0, va="top")

    panel(ax, xs[3], top - h, w, h, EVAL, "4  Results")
    ax.text(xs[3] + 0.012, y_text, "Slide-level AUC, 95 % CI", color=INK, fontsize=9.6, fontweight="bold", va="top")
    ax.text(xs[3] + 0.012, y_text - 0.027, "dashed: the pathologist anchor (JAMA 2017)", color=INK2, fontsize=8.6,
            va="top")
    sub = fig.add_axes([xs[3] + 0.014, top - 0.335, w - 0.028, 0.20], facecolor=FILL[EVAL])
    rows = [("H2 · 3 new hospitals, 225 slides", h2), ("H1 · CAMELYON16 test, 129 slides", h1)]
    for i, (label, hyp) in enumerate(rows):
        a, y = hyp["auc"], i * 1.6
        sub.text(0.782, y + 0.45, label, color=INK, fontsize=8.6, va="bottom")
        sub.plot([hyp["anchor"]] * 2, [y - 0.25, y + 0.25], color=INK2, lw=1.4, ls=(0, (2, 2)))
        sub.text(hyp["anchor"], y - 0.33, f"{hyp['anchor']:.3f}", color=INK2, fontsize=8, ha="center", va="top")
        sub.plot([a["lo"], a["hi"]], [y, y], color=EVAL, lw=2.4, solid_capstyle="round")
        sub.plot(a["point"], y, "o", color=EVAL, ms=8, mec=SURFACE, mew=1.5, zorder=3)
        sub.text(1.003, y - 0.33, f"{a['point']:.3f} ({a['lo']:.3f}–{a['hi']:.3f})", color=INK, fontsize=8.4,
                 ha="right", va="top")
    sub.set_xlim(0.78, 1.006)
    sub.set_ylim(-0.85, 2.35)
    sub.set_yticks([])
    sub.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    sub.tick_params(labelsize=7.8, colors=INK2, length=2)
    for s in ("top", "right", "left"):
        sub.spines[s].set_visible(False)
    sub.spines["bottom"].set_color(RULE)
    blocks(ax, xs[3] + 0.012, top - 0.365, [
        (f"H1 {'met' if h1['met'] else 'not met'} · H2 {'met' if h2['met'] else 'not met'}",
         ["5 missed slides: micrometastases < 0.4 mm", "recalibration improves calibration;",
          "fine-tuning lowers triage sensitivity"]),
    ], body=8.8, line=0.026)

    for i in range(3):
        ax.add_patch(FancyArrowPatch((xs[i] + w + 0.004, top - h / 2), (xs[i + 1] - 0.004, top - h / 2),
                                     arrowstyle="-|>", mutation_scale=16, linewidth=1.4, color=INK2))

    # Bottom strip: what the explanations show, beside a real contribution map
    by, bh = 0.06, 0.25
    ax.add_patch(FancyBboxPatch((0.03, by), 0.94, bh, boxstyle="round,pad=0,rounding_size=0.012", linewidth=1.0,
                                edgecolor=RULE, facecolor="#fafafa"))
    im = Image.open(ROOT / "runs/explain/maps/test_001.png").convert("RGB").crop((130, 110, 470, 470))
    inset = fig.add_axes([0.042, by + 0.012, 0.12, bh - 0.024])
    inset.imshow(im)
    inset.axis("off")
    blocks(ax, 0.18, by + bh - 0.03, [
        ("Explanations are checked like claims", [
            "Left: model M's contribution map of a CAMELYON16 test slide with a macrometastasis; red tiles push the "
            "score towards tumour.",
            "Localisation: the contributions rank the pathologists' annotated tumour tiles above the others "
            f"(median tile-level AUC {loc['median']:.3f} over {loc['n_scored']} slides).",
            f"Deletion: removing a slide's top 1 % of tiles lowers its logit by a median of {drop:.1f}; "
            "as many random tiles change it by about 0.",
        ]),
    ], head=12, body=10, line=0.036)
    ax.text(0.18, by + 0.035, "Research only, not a medical device. Code, plan, time-stamps and full results: "
            "github.com/stefankolling/camelyon-mil", color=INK, fontsize=10, fontweight="bold", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
