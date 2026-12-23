"""The release (`cm package`): release/model-m/, a self-contained Hugging Face model folder for the main model M.

It holds the five unadapted fold models as safetensors, config.json, the model card (README.md) and a standalone
inference.py. Built locally only; uploading is the owner's decision. The stamp-2 gate (evaluate.check_stamp2) runs
first, so the released weights are the stamped ones. Every number on the card comes from runs/results/results.json,
with its 95 % interval and n; without that file the card says "Not yet evaluated" and states no number."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import evaluate, mil
from .adapt import read_split
from .config import (
    ATTN_DIM,
    DROPOUT,
    HIDDEN_DIM,
    MASK_METHOD,
    MASK_UM_PER_PX,
    MEDIAN_PX,
    MIN_OBJECT_PX,
    MIN_TISSUE_FRACTION,
    PHIKON_REPO,
    PHIKON_REVISION,
    SAT_THRESHOLD,
    TARGET_MPP,
    TILE_PX,
    TILE_UM,
    Paths,
)
from .report import est, h1_anchor_text, h2_anchor_text, n_text

ARM = "M"
INFERENCE_SRC = Path(__file__).with_name("release_inference.py")
CONTRIBUTION = ("A tile's contribution is its attention weight × (the output weights · its hidden vector + the "
                "output bias), so each tile carries its attention share of the output bias; the contributions sum to "
                "the fold model's logit, and the ensemble's are the mean over the fold models (study deviations "
                "entry 11)")
TRIAGE_RULE = ("triage: the highest threshold at which at least 95 % of the CAMELYON16 training tumour slides are "
               "positive, on the out-of-fold scores of the single fold models; flagging: the lowest threshold at "
               "which at least 95 % of the normal training slides are negative (SAP §6.5). A score at or above a "
               "threshold is positive; the thresholds apply to the unrecalibrated ensemble probability.")
AUTHOR = "Stefan Kolling"
REPO_URL = "https://github.com/stefankolling/camelyon-mil"
SPACE_URL = "https://huggingface.co/spaces/stefankolling/camelyon-mil-demo"


def release_dir(paths: Paths) -> Path:
    return paths.root / "release" / "model-m"


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_weights(paths: Paths, out: Path) -> tuple[list[str], str]:
    """fold{k}.safetensors from runs/M/fold{k}.pt; returns the file names and the (single) code commit."""
    files = sorted((paths.runs / ARM).glob("fold[0-9]*.pt"), key=lambda p: int(p.stem[len("fold"):]))
    if not files:
        raise FileNotFoundError(f"no fold models in runs/{ARM}/")
    names, commits = [], set()
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        if ck.get("arm") != ARM or ck.get("fine_tuned"):
            raise ValueError(f"{f.name} is not an unadapted model-{ARM} fold model")
        mil.ABMIL(1024, "attention").load_state_dict(ck["state_dict"])        # the keys and shapes are the arm's
        name = f"{f.stem}.safetensors"
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in ck["state_dict"].items()}, out / name,
                  metadata={"arm": ARM, "fold": str(ck.get("fold", "")), "format": "pt"})
        names.append(name)
        commits.add(ck.get("code_commit") or "")
    if len(commits) != 1 or "" in commits:
        raise ValueError(f"the fold models name no code commit, or different ones: {sorted(commits)}")
    return names, commits.pop()


def _count(d: dict, key: str, file: str) -> int:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"runs/{ARM}/{file} records no {key}")
    return v


def fitted_on(paths: Paths, rc: dict) -> str:
    """What the pooled recalibration was fitted on: the slides used and left out (recal.json: n_used, n_failed, the
    technical failures of SAP §5.6, deviations entry 7) and the adaptation patients and centres of the CAMELYON17
    split (docs/data/c17_split.csv)."""
    n_used, n_failed = _count(rc, "n_used", "recal.json"), _count(rc, "n_failed", "recal.json")
    adapt = [c for c, role in read_split(paths).values() if role == "adaptation"]
    if not adapt:
        raise ValueError("docs/data/c17_split.csv lists no adaptation patient")
    centres = sorted(set(adapt))
    span = f"{centres[0]}–{centres[-1]}" if centres == list(range(centres[0], centres[-1] + 1)) else \
        ", ".join(map(str, centres))
    left = f"; {n_failed} technical failure{'s' if n_failed != 1 else ''} left out" if n_failed else ""
    return (f"{n_used} of the {n_used + n_failed} CAMELYON17 adaptation slides ({len(adapt)} patients, centres "
            f"{span}{left})") if n_failed else (f"{n_used} CAMELYON17 adaptation slides ({len(adapt)} patients, "
                                                f"centres {span})")


def build_config(paths: Paths, weights: list[str], code_commit: str, stamp2_commit: str) -> dict:
    th = _read(paths.runs / ARM / "thresholds.json")
    rc = _read(paths.runs / ARM / "recal.json")
    n_pos, n_neg = _count(th, "n_pos", "thresholds.json"), _count(th, "n_neg", "thresholds.json")
    return {
        "model": "model-m",
        "arm": ARM,
        "architecture": {"type": "abmil", "gated": True, "pooling": "attention", "in_dim": 1024,
                         "hidden_dim": HIDDEN_DIM, "attention_dim": ATTN_DIM, "dropout": DROPOUT,
                         "n_folds": len(weights), "weights": weights},
        "encoder": {"model": PHIKON_REPO, "revision": PHIKON_REVISION, "output": "CLS token", "dim": 1024,
                    "licence": "Owkin's non-commercial licence (https://huggingface.co/owkin/phikon-v2/blob/main/LICENSE.pdf)"},
        "tiles": {"size_um": TILE_UM, "target_mpp": TARGET_MPP, "size_px": TILE_PX,
                  "min_tissue_fraction": MIN_TISSUE_FRACTION, "mask_method": MASK_METHOD,
                  "mask": {"saturation_threshold": round(SAT_THRESHOLD * 255), "median_px": MEDIAN_PX,
                           "min_object_px": MIN_OBJECT_PX, "um_per_px": MASK_UM_PER_PX}},
        "ensemble": {"rule": "mean of the fold logits, then the sigmoid (float64)",
                     "contributions": "mean over the folds of the per-tile contributions; they sum to the mean logit"},
        "thresholds": {"triage": float(th["triage"]), "flagging": float(th["flagging"]), "rule": TRIAGE_RULE,
                       "set_on": {"training_slides": n_pos + n_neg, "tumour": n_pos, "normal": n_neg}},
        "recalibration": {"a": rc["a"], "b": rc["b"], "method": rc["method"], "optional": True,
                          "fitted_on": fitted_on(paths, rc), "n_used": rc["n_used"], "n_failed": rc["n_failed"],
                          "thresholds": {"triage": float(rc["triage"]), "flagging": float(rc["flagging"]),
                                         "rule": "the same two rules, re-derived on the recalibrated "
                                                 "probabilities (SAP §6.6)"}},
        "stamp2_commit": stamp2_commit,
        "code_commit": code_commit,
        "license": "cc-by-nc-4.0",
    }


# --- the model card -------------------------------------------------------------------------------------------------

def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _anchor(h) -> str:
    a = _g(h, "anchor")
    return f"{a:.3f}" if isinstance(a, int | float) and not isinstance(a, bool) else "n/a"


def _itc_text(res: dict | None) -> str:
    base = ("ITC counted negative in the main analysis; a sensitivity analysis with ITC counted positive (SAP §7.4) "
            "is in the repository's results.")
    cell = _g(res, "itc_positive_slide", ARM, "unadapted", "c17-held")
    if isinstance(cell, dict) and isinstance(cell.get("auc"), dict):
        return (f"{base} AUC of model M on CAMELYON17 held-out with ITC positive: {est(cell['auc'])}, "
                f"n = {n_text(cell)}.")
    return base


def _evaluation(res: dict | None) -> list[str]:
    if res is None:
        return ["Not yet evaluated. This folder was built before the evaluation results existed, so the card states "
                "no performance number.", ""]
    h1, h2 = res.get("h1"), res.get("h2")
    met1 = _g(h1, "met")
    lines = []
    if isinstance(met1, bool):
        lines += [f"**H1: {'met' if met1 else 'not met'}.** AUC of model M on the CAMELYON16 test slides: "
                  f"{est(_g(h1, 'auc'))}, n = {n_text(h1)}. The rule (SAP §2.2, §4.2): the lower 95 % bound is "
                  f"above {h1_anchor_text(_anchor(h1))}.", ""]
    else:
        lines += ["**H1:** Not yet evaluated (no decision in the results).", ""]
    status = _g(h2, "status")
    if status == "tested" and isinstance(_g(h2, "met"), bool):
        lines += [f"**H2: {'met' if h2['met'] else 'not met'}.** AUC of model M, unadapted, on the CAMELYON17 "
                  f"hospitals new to the model (centres 1, 3, 4; centre-to-hospital mapping: see Limitations): "
                  f"{est(_g(h2, 'auc'))}, n = {n_text(h2)}. The rule (SAP §4.2): the lower 95 % bound is above "
                  f"{h2_anchor_text(_anchor(h2))}.", ""]
    elif status == "not tested":
        lines += [f"**H2: not tested** (H1 was not met, so the SAP draws no decision). Descriptive AUC on the "
                  f"CAMELYON17 hospitals 1, 3, 4 (centre-to-hospital mapping: see Limitations): {est(_g(h2, 'auc'))}, "
                  f"n = {n_text(h2)}. The anchor is {h2_anchor_text(_anchor(h2))}; no decision is drawn against "
                  "it.", ""]
    else:
        lines += ["**H2:** Not yet evaluated.", ""]
    rows = []
    for label, key in (("CAMELYON16 test", "c16-test"), ("CAMELYON17 held-out, all five hospitals", "c17-held"),
                       ("CAMELYON17 held-out, hospitals 1, 3, 4 (H2 set)", "c17-h2")):
        cell = _g(res, "slide_level", ARM, "unadapted", key)
        rows.append(f"| {label} | {n_text(cell)} | {est(_g(cell, 'auc'))} | {est(_g(cell, 'sens_triage'))} | "
                    f"{est(_g(cell, 'spec_triage'))} |")
    lines += ["Model M, unadapted, slide level; every estimate with its 95 % interval (bootstrap):", "",
              "| Set | n slides | AUC | Sensitivity at triage | Specificity at triage |", "|---|---|---|---|---|",
              *rows, "",
              "CAMELYON17 ITC (isolated tumour cells) slides count as negative. Full results, every analysis and "
              "every deviation from the plan are in the repository's `docs/results.md`.", ""]
    return lines


def build_card(config: dict, res: dict | None) -> str:
    th, rc, enc = config["thresholds"], config["recalibration"], config["encoder"]
    front = ["---", "license: cc-by-nc-4.0", "library_name: pytorch", "tags:", "- pathology", "- histology",
             "- multiple-instance-learning", "- camelyon", "---", ""]
    body = [
        "# Model M: lymph-node metastasis detection in whole-slide images", "",
        "A gated attention multiple-instance-learning model (ABMIL) that scores a whole-slide image of a sentinel "
        "lymph-node section for metastatic breast cancer. It runs on Phikon-v2 tile features, which you compute "
        "yourself (below). It is the main model, \"M\", of a study on CAMELYON16 and CAMELYON17 whose "
        "statistical analysis plan was time-stamped before any test result "
        "(OpenTimestamps; not registered in a trial registry). This "
        f"folder holds the {config['architecture']['n_folds']} fold models of the cross-validated ensemble.",
        "",
        f"Author: {AUTHOR}, a physician, not a pathologist.", "",
        "## Intended use", "",
        "Research only. The intended use is research triage: ranking and flagging slides at 95 % sensitivity. The "
        "95 % sensitivity is set on the training data; the sensitivity on the test sets is in the table below and "
        "may be lower.", "",
        "**This model is not a medical device**, has not been cleared or approved for any clinical use and must not "
        "inform a diagnosis or treatment. The author is a physician, not a pathologist, so no pathological judgement "
        "is offered with it; a clinical use would need a pathologist's review and a regulatory process.", "",
        "## How to use", "",
        "1. Cut the slide into 224 px tiles at 0.5 µm/px (112 µm), keeping tiles with at least "
        f"{MIN_TISSUE_FRACTION:.0%} tissue (mask: `{MASK_METHOD}`).",
        f"2. Compute the Phikon-v2 CLS feature of every tile (`{enc['model']}`, revision `{enc['revision']}`). "
        f"The extraction code is in the study repository ({REPO_URL}): `src/camelyon_mil/extract.py` and "
        "`src/camelyon_mil/encoders.py`.",
        "3. Score the (n, 1024) feature array with `inference.py` (torch, safetensors and numpy only):", "",
        "```python", "from inference import load_model_m, score, triage", "import json", "",
        "models = load_model_m(\".\")",
        "prob, contributions = score(models, features)      # features: (n_tiles, 1024)",
        "flagged = triage(prob, json.load(open(\"config.json\")))", "```", "",
        "`prob` is the sigmoid of the mean fold logit. `contributions` (n,) are per-tile shares of that mean logit "
        f"and sum to it; positive values push towards tumour. {CONTRIBUTION}.", "",
        "The triage threshold in `config.json` is "
        f"{th['triage']:.4g} and the flagging threshold {th['flagging']:.4g} (probability scale). Rule: {th['rule']}",
        "",
        "`config.json` also holds an optional recalibration, `sigmoid(a + b * logit)` with "
        f"a = {rc['a']:.4g}, b = {rc['b']:.4g} ({rc['method']}), fitted on {rc['fitted_on']}. The released weights "
        "are the unadapted ones; the recalibration is optional and the thresholds above do not "
        "apply to recalibrated scores. The recalibrated probabilities have their own thresholds, re-derived on them: "
        f"triage {rc['thresholds']['triage']:.4g}, flagging {rc['thresholds']['flagging']:.4g} "
        "(`config.json`, `recalibration.thresholds`). `inference.py` offers `recalibrate(logit, config)`; get the "
        "logit with `score(..., return_logit=True)`.", "",
        "## Training data", "",
        f"- **Weights:** {th['set_on']['training_slides']} CAMELYON16 training slides ({th['set_on']['normal']} "
        f"normal, {th['set_on']['tumour']} tumour), {config['architecture']['n_folds']}-fold cross-validation, one "
        "model per fold. Only slide-level labels were used (weak supervision). In each epoch, one of 5 versions of "
        "every slide was drawn: the raw tiles, or one of 4 precomputed versions in which the tile images were "
        "perturbed in HED colour space before feature extraction (SAP §6.3, §6.4).",
        "- **Not trained on:** the CAMELYON16 test slides and the CAMELYON17 held-out slides. Their slides were "
        "processed like the others (features extracted, thumbnails checked), but their labels were withheld "
        "from the author and from training until the models and their predictions were frozen and time-stamped "
        "(OpenTimestamps). The one exception is the split code: it read the CAMELYON17 node status to stratify the "
        "split, and only aggregate class counts were shown.",
        f"- **Recalibration only:** {rc['fitted_on']}.",
        "- Source: the CAMELYON open data (CC0; Litjens et al., GigaScience 2018).", "",
        "## Evaluation", "",
        *_evaluation(res),
        "## Limitations", "",
        "- **One seed:** the results are for a single training seed; seed-to-seed variation is not measured.",
        f"- **ITC (isolated tumour cells):** {_itc_text(res)}",
        "- **The hospital mapping is an assumption:** CAMELYON17's centre indices were assigned to hospitals by the "
        "dataset README's order, which no source states outright (it is checked by scanner metadata for two "
        "centres). Per-hospital statements rest on it.",
        "- **No demographics:** the public data carry no age, sex or other patient information, so performance by "
        "subgroup is unknown.",
        "- Scanners and hospitals beyond those in CAMELYON16 and CAMELYON17 are untested.",
        "- Slide-level model for breast-cancer metastases in lymph nodes only; no other organ or tumour type.",
        "- The contribution maps are an explanation of the model, not a pathological finding.", "",
        "## Licences", "",
        "- **These weights and this folder:** CC BY-NC 4.0 (`license: cc-by-nc-4.0`), non-commercial use.",
        f"- **The tile features come from Phikon-v2 ({enc['model']})**, which is under Owkin's own non-commercial "
        "licence. Using the encoder means agreeing to that licence; the model is not gated, "
        "and its weights download from Hugging Face without a token.",
        "- **CAMELYON data:** CC0.", "",
        "## Provenance", "",
        f"Trained with the study code at commit `{config['code_commit']}`; the models were frozen in time-stamp 2 at "
        f"commit `{config['stamp2_commit']}`.", "",
        f"- **Code, analysis plan, time-stamps and full results:** {REPO_URL}",
        f"- **Demo:** {SPACE_URL}", "",
        "## Citation", "",
        "```bibtex", "@misc{kolling2026modelm,",
        f"  author = {{{AUTHOR}}},",
        "  title  = {Slide-level detection of breast-cancer metastases in sentinel lymph-node sections: a weakly "
        "supervised model developed on CAMELYON16, adapted and validated in the CAMELYON17 hospitals},",
        "  year   = {2026},", f"  url    = {{{REPO_URL}}},",
        "  note   = {Model M, statistical analysis plan v1.0}", "}", "```", "",
        "Please also cite: Litjens G, et al. 1399 H&E-stained sentinel lymph node sections of breast cancer "
        "patients: the CAMELYON dataset. GigaScience 2018;7(6):giy065; Filiot A, Jacob P, Mac Kain A, Saillard C. "
        "Phikon-v2, a large and public feature extractor for biomarker prediction. arXiv:2409.09173, 2024; Ilse M, "
        "Tomczak JM, Welling M. Attention-based deep multiple instance learning. ICML 2018.", ""]
    return "\n".join(front + body)


def run(paths: Paths, out: Path | None = None) -> Path:
    """The gate, then the folder, built beside `out` and moved into place only when everything validated, so a
    failure leaves an existing release intact. Returns the folder."""
    gate = evaluate.check_stamp2(paths)
    out = out or release_dir(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        weights, code_commit = _write_weights(paths, tmp)
        config = build_config(paths, weights, code_commit, gate["stamp_commit"])
        (tmp / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
        res = _load_results(paths)
        (tmp / "README.md").write_text(build_card(config, res))
        shutil.copyfile(INFERENCE_SRC, tmp / "inference.py")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = out.with_name(f".{out.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    return out


def _load_results(paths: Paths) -> dict | None:
    rp = paths.runs / "results" / "results.json"
    if not rp.is_file():
        return None
    try:
        loaded = json.loads(rp.read_text())
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None
