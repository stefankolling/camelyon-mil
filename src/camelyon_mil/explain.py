"""Per-tile contributions of the frozen ensemble, contribution maps, tile galleries and morphology clusters (SAP §7.7),
and the label-based checks of them: localisation against the CAMELYON16 test annotations, the deletion test and the
error-review sheets (`cm explain-eval`, after stamp 2 and `cm evaluate`).

The first half is label-free: a map or a gallery carries the slide id and its contributions, nothing else. The
contributions are those of model M's five unadapted fold models on phikon_raw, in eval mode on the CPU. The ABMIL
logit splits exactly into per-tile contributions (mil.ABMIL.contributions): the contribution of tile i is its
attention weight a_i x (output weights . hidden vector h_i + output bias), i.e. it includes the tile's attention share
of the output bias (deviations entry 11). The attention weights sum to 1, so the contributions sum to the slide logit;
the ensemble's contribution is the mean over the fold models, which sums to the mean fold logit. Galleries, the
deletion test and the clusters rank tiles by this contribution. A map shows where the slide's score comes from: red
pushes towards tumour, blue against (matplotlib RdBu_r, symmetric around 0).

A CAMELYON16 test slide that the extraction recorded as a technical failure (SAP §5.6; features.scored_files) has no
feature file and no prediction: every step here leaves it out and reports it.

A level-0 pixel is mpp0 / mask_mpp thumbnail pixels: the thumbnail is stored at the tissue-mask level.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import bucket, evaluate, features, manifest, mil, predict, qc, stats, store
from .config import (
    CLUSTER_EXAMPLES,
    CLUSTER_K,
    CLUSTER_N_INIT,
    CLUSTER_TOP_FRACTION,
    DELETION_RANDOM_DRAWS,
    DELETION_RATIO_MIN_RANDOM,
    DELETION_TOP_FRACTION,
    DELETION_TOP_K,
    ERROR_CATEGORIES,
    EXCLUDED_TILE_FRACTION,
    GALLERY_TILES,
    MAP_ALPHA,
    MASTER_SEED,
    NOT_EXHAUSTIVELY_ANNOTATED,
    TUMOUR_TILE_FRACTION,
    Paths,
)
from .features import feature_files

CONTRIB_LABEL = "contribution to the slide logit (red: towards tumour)"
TEST_SET = "c16-test"
FEATURE = "phikon_raw"
_TEST_ID = re.compile(r"test_\d{3}")


def explain_dir(paths: Paths) -> Path:
    return paths.runs / "explain"


def slide_contributions(models: list[mil.ABMIL], h: Tensor) -> dict:
    """{"contrib" (n,): the ensemble's per-tile contributions, which sum to "logit"; "attn" (n,): the fold models'
    mean attention weights; "logit": the ensemble logit}. A fold model's contribution of tile i is a_i x (w . h_i + b):
    its attention weight times the output weights applied to its hidden vector plus the output bias, so each tile
    carries its attention share of the bias (deviations entry 11); "contrib" is the mean over the fold models. Eval
    mode and no gradients; the models' mode is restored."""
    h = h.float()
    contrib = mil.ensemble_contributions(models, h)
    logit = mil.ensemble_logit(models, h)
    with torch.no_grad():
        was = [m.training for m in models]
        try:
            for m in models:
                m.eval()
            attn = torch.stack([m(h)[1] for m in models]).mean(0)
        finally:
            for m, t in zip(models, was, strict=True):
                m.train(t)
    return {"contrib": contrib.numpy().astype(np.float64), "attn": attn.numpy().astype(np.float64),
            "logit": float(logit)}


def _test_ids(paths: Paths) -> list[str]:
    return sorted(r.slide_id for r in manifest.read_records(paths.manifest)
                  if r.dataset == "c16" and r.subset == "test")


def _contrib_path(paths: Paths, slide_id: str) -> Path:
    return explain_dir(paths) / "contrib" / f"{slide_id}.npz"


def c16_test_feature_files(paths: Paths) -> tuple[dict[str, Path], dict[str, str]]:
    """({slide_id: feature file} of the CAMELYON16 test slides that have one, {slide_id: stage} of those the
    extraction recorded as technical failures): features.scored_files. A test slide with neither raises
    FeatureSetError."""
    return features.scored_files(paths, "c16", _test_ids(paths), TEST_SET)


def write_contributions(paths: Paths, arm: str = "M", set_name: str = TEST_SET) -> list[Path]:
    """runs/explain/contrib/<slide_id>.npz for every CAMELYON16 test slide with a feature file (the recorded technical
    failures have none): coords0, tile_size0, mpp0, mask_mpp, contrib, attn, logit."""
    if set_name != TEST_SET:
        raise ValueError(f"explain covers the set {TEST_SET!r}, not {set_name!r}")
    models = mil.load_fold_models(paths, arm)
    if not models:
        raise FileNotFoundError(f"no fold models in {paths.runs / arm}")
    files, _ = c16_test_feature_files(paths)
    out = []
    for sid, f in files.items():
        coords0, tile_size0 = store.read_coords(f)
        attrs = store.read_attrs(f)
        res = slide_contributions(models, torch.from_numpy(store.read_features(f, FEATURE)))
        path = _contrib_path(paths, sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, coords0=coords0, tile_size0=tile_size0, mpp0=float(attrs["mpp0"]),
                 mask_mpp=float(attrs["mask_mpp"]), contrib=res["contrib"], attn=res["attn"], logit=res["logit"])
        out.append(path)
    return out


def read_contributions(paths: Paths, slide_id: str) -> dict:
    with np.load(_contrib_path(paths, slide_id)) as z:
        return {k: z[k] for k in z.files}


def _load(npz: Path | dict) -> dict:
    if isinstance(npz, dict):
        return npz
    with np.load(npz) as z:
        return {k: z[k] for k in z.files}


def _save(fig, out_png: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    out_png.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(out_png, dpi=fig.dpi)
    return out_png


def contribution_map(h5_path: Path, contrib_npz: Path | dict, out_png: Path) -> Path:
    """The thumbnail with every tile drawn as a filled square at thumbnail scale, coloured by its contribution
    (RdBu_r, symmetric limit max|contrib|, alpha MAP_ALPHA) and a colourbar. The image fills the left 88 % of the
    PNG, one thumbnail pixel being `k` PNG pixels, so a tile's place in the PNG is its place in the thumbnail."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    z = _load(contrib_npz)
    thumb, _ = store.read_mask_and_thumbnail(h5_path)
    height, width = thumb.shape[:2]
    scale = float(z["mpp0"]) / float(z["mask_mpp"])
    size = float(z["tile_size0"]) * scale
    contrib = np.asarray(z["contrib"], np.float64)
    lim = float(np.abs(contrib).max()) or 1.0
    norm = Normalize(-lim, lim)
    k = max(1, round(800 / max(height, width)))
    dpi = 100
    fig = Figure(figsize=(width * k / dpi / 0.88, height * k / dpi), dpi=dpi)
    ax = fig.add_axes((0, 0, 0.88, 1))
    ax.imshow(thumb, interpolation="nearest", extent=(0, width, height, 0))
    boxes = [Rectangle((x * scale, y * scale), size, size) for x, y in np.asarray(z["coords0"], float)]
    pc = PatchCollection(boxes, cmap="RdBu_r", norm=norm, alpha=MAP_ALPHA, linewidths=0)
    pc.set_array(contrib)
    ax.add_collection(pc)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    cax = fig.add_axes((0.91, 0.1, 0.02, 0.8))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax)
    cb.set_label(CONTRIB_LABEL, fontsize=7)
    cb.ax.tick_params(labelsize=6)
    return _save(fig, out_png)


def top_tiles(contrib: np.ndarray, n: int = GALLERY_TILES) -> list[int]:
    """The indices of the n highest contributions, highest first (ties: the lower index first)."""
    order = np.lexsort((np.arange(len(contrib)), -np.asarray(contrib, np.float64)))
    return [int(i) for i in order[:n]]


def _decode(jpeg: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def gallery(h5_path: Path, contrib_npz: Path | dict, out_png: Path, n: int = GALLERY_TILES) -> Path:
    """The n highest-contributing tiles at full resolution, from tiles_jpeg, in a 4-column grid in rank order
    (row by row), each captioned with its rank and contribution."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    z = _load(contrib_npz)
    contrib = np.asarray(z["contrib"], np.float64)
    idx = top_tiles(contrib, n)
    cols = 4
    rows = max(1, math.ceil(len(idx) / cols))
    fig = Figure(figsize=(cols * 2.4, rows * 2.7), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for rank, i in enumerate(idx):
        ax = axes[rank // cols][rank % cols]
        ax.imshow(_decode(store.read_tile_jpeg(h5_path, i)), interpolation="nearest")
        ax.set_title(f"#{rank + 1}  contribution {contrib[i]:+.3f}", fontsize=8)
    fig.tight_layout()
    return _save(fig, out_png)


def _top_count(n_tiles: int) -> int:
    return max(1, math.ceil(CLUSTER_TOP_FRACTION * n_tiles))


def clusters(paths: Paths, out_png: Path, out_csv: Path) -> dict:
    """k-means (KMeans(CLUSTER_K, n_init=CLUSTER_N_INIT, random_state=MASTER_SEED)) on the phikon_raw vectors of the
    top ceil(1 %) contributing tiles of every CAMELYON16 test slide with a feature file. out_csv: cluster, slide_id,
    tile_index, distance (to the cluster's centre), sorted by cluster then distance. out_png: CLUSTER_EXAMPLES tiles
    per cluster, the closest to its centre, one row per cluster. Returns {"n_tiles", "sizes", "rows"}."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from sklearn.cluster import KMeans

    files, _ = c16_test_feature_files(paths)
    owner: list[tuple[str, int]] = []
    vectors = []
    for sid, f in files.items():
        contrib = read_contributions(paths, sid)["contrib"]
        pick = top_tiles(contrib, _top_count(len(contrib)))
        feats = store.read_features(f, FEATURE)
        vectors.append(feats[pick].astype(np.float32))
        owner += [(sid, i) for i in pick]
    x = np.concatenate(vectors)
    if len(x) < CLUSTER_K:
        raise ValueError(f"{len(x)} top tiles are too few for {CLUSTER_K} clusters")
    km = KMeans(n_clusters=CLUSTER_K, n_init=CLUSTER_N_INIT, random_state=MASTER_SEED).fit(x)
    dist = np.linalg.norm(x - km.cluster_centers_[km.labels_], axis=1)
    rows = [{"cluster": int(c), "slide_id": s, "tile_index": i, "distance": float(d)}
            for (s, i), c, d in zip(owner, km.labels_, dist, strict=True)]
    rows.sort(key=lambda r: (r["cluster"], r["distance"], r["slide_id"], r["tile_index"]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cluster", "slide_id", "tile_index", "distance"])
        w.writeheader()
        w.writerows(rows)
    fig = Figure(figsize=(CLUSTER_EXAMPLES * 1.8, CLUSTER_K * 1.9), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(CLUSTER_K, CLUSTER_EXAMPLES, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for c in range(CLUSTER_K):
        members = [r for r in rows if r["cluster"] == c][:CLUSTER_EXAMPLES]
        for j, r in enumerate(members):
            ax = axes[c][j]
            ax.imshow(_decode(store.read_tile_jpeg(files[r["slide_id"]], r["tile_index"])), interpolation="nearest")
            if j == 0:
                ax.set_title(f"cluster {c} (n = {int((km.labels_ == c).sum())})", fontsize=8, loc="left")
    fig.tight_layout()
    _save(fig, out_png)
    return {"n_tiles": len(x), "sizes": [int((km.labels_ == c).sum()) for c in range(CLUSTER_K)], "rows": rows}


def run(paths: Paths, arm: str = "M") -> dict:
    """The contributions, then a map and a gallery per slide, then the clusters. Returns the counts, with the number
    of test slides left out as recorded technical failures."""
    base = explain_dir(paths)
    files, failed = c16_test_feature_files(paths)
    written = write_contributions(paths, arm)
    for sid, f in files.items():
        npz = _contrib_path(paths, sid)
        contribution_map(f, npz, base / "maps" / f"{sid}.png")
        gallery(f, npz, base / "galleries" / f"{sid}.png")
    res = clusters(paths, base / "clusters.png", base / "clusters.csv")
    return {"slides": len(written), "technical_failures": len(failed), "cluster_tiles": res["n_tiles"],
            "cluster_sizes": res["sizes"]}


# --- the label-based checks (after stamp 2) -----------------------------------------------------------------------

def test_annotation_dir(paths: Paths) -> Path:
    return paths.qc / "annotations_test"


def c16_test_annotation_key(slide_id: str) -> str:
    """The bucket key of a CAMELYON16 test slide's annotation; only test_NNN ids (qc.AnnotationRefused otherwise)."""
    if not _TEST_ID.fullmatch(slide_id):
        raise qc.AnnotationRefused(f"{slide_id!r}: not a CAMELYON16 test slide id (test_NNN)")
    return f"CAMELYON16/annotations/{slide_id}.xml"


def read_test_annotation(paths: Paths, xml_path: Path) -> qc.Annotation:
    """A test slide's ASAP annotation. The stamp-2 gate comes first (EvaluationError), then the file name must be
    test_NNN.xml, and only then is the file opened."""
    evaluate.check_stamp2(paths)
    c16_test_annotation_key(Path(xml_path).stem)
    return qc._parse_asap(Path(xml_path))


def tile_tumour_fractions(ann: qc.Annotation, coords0: np.ndarray, tile_size0: float, mpp0: float,
                          raster_um: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """(tumour fraction, exclusion fraction) of every tile: the share of its box inside the tumour polygons with the
    exclusions subtracted, and inside the exclusion polygons. The polygons are rasterised once at raster_um µm/px
    (pixel centres decide membership) and each tile's box is summed from an integral image."""
    coords = np.asarray(coords0, float).reshape(-1, 2)
    if not len(coords):
        return np.zeros(0), np.zeros(0)
    scale = mpp0 / raster_um                                  # raster pixels per level-0 pixel
    box = np.stack([np.round(coords[:, 0] * scale), np.round(coords[:, 1] * scale),
                    np.round((coords[:, 0] + tile_size0) * scale), np.round((coords[:, 1] + tile_size0) * scale)],
                   1).astype(np.int64)
    box[:, 2] = np.maximum(box[:, 2], box[:, 0] + 1)
    box[:, 3] = np.maximum(box[:, 3], box[:, 1] + 1)
    size = (int(box[:, 2].max()), int(box[:, 3].max()))
    shift = np.array([0.5, 0.5])                              # PIL fills a pixel's whole square at its integer corner
    tumour_px = [p * scale - shift for p in ann.tumour]
    exclusion_px = [p * scale - shift for p in ann.exclusion]
    out = []
    for raster in (qc._raster(tumour_px, size, (0, 0), exclusion_px), qc._raster(exclusion_px, size, (0, 0))):
        integral = np.zeros((size[1] + 1, size[0] + 1), np.int64)
        integral[1:, 1:] = raster.astype(np.int64).cumsum(0).cumsum(1)
        x0, y0, x1, y1 = box.T
        area = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        out.append(area / ((x1 - x0) * (y1 - y0)))
    return out[0], out[1]


def _contrib(paths: Paths, slide_id: str) -> dict:
    try:
        return read_contributions(paths, slide_id)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"no contributions for {slide_id}: run `cm explain-maps` first") from e


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def _positives(paths: Paths) -> list[str]:
    """The CAMELYON16 test slides with a tumour deposit (micro or macro), sorted."""
    return sorted(s for s, (y, _, _) in evaluate.read_c16_test_labels(paths).items() if y == 1)


SEPARATE_NOTE = "not exhaustively annotated: reported separately, outside the median (deviations entry 12)"


def localisation(paths: Paths, out_csv: Path) -> dict:
    """Per positive CAMELYON16 test slide: the tile-level AUC (stats.auc) of the contributions against 'tumour tile'
    (tumour fraction >= TUMOUR_TILE_FRACTION), the tiles at least EXCLUDED_TILE_FRACTION inside exclusions left out.
    A slide whose annotation is not on disk is listed under annotation_missing; one whose annotation cannot be read
    (qc.AnnotationError: an unknown group, not XML, ...) under annotation_unreadable, with the reason; a technical
    failure the extraction recorded (no feature file, so no contributions) under technical_failure; one with no
    tumour tile is reported as such and has no AUC. A slide of NOT_EXHAUSTIVELY_ANNOTATED with an AUC is reported
    under "separate" and left out of the median and the interquartile range (deviations entry 12). out_csv:
    slide_id, class, n_tiles, n_tumour, n_excluded, auc, note. Returns {"n_positive", "n_scored" (in the median),
    "median", "q1", "q3", "separate" {slide_id: auc}, "no_tumour_tile", "annotation_missing",
    "annotation_unreadable" {slide_id: reason}, "technical_failure"}."""
    evaluate.check_stamp2(paths)
    labels = evaluate.read_c16_test_labels(paths)
    _, recorded = c16_test_feature_files(paths)
    failed = set(recorded)
    positives = _positives(paths)
    rows, aucs, missing, no_tumour, unreadable, separate = [], [], [], [], {}, {}
    for sid in positives:
        if sid in failed:
            continue
        xml = test_annotation_dir(paths) / f"{sid}.xml"
        if not xml.is_file():
            missing.append(sid)
            continue
        try:
            ann = read_test_annotation(paths, xml)
        except qc.AnnotationError as e:
            unreadable[sid] = " ".join(str(e).split())
            continue
        z = _contrib(paths, sid)
        tum, exc = tile_tumour_fractions(ann, z["coords0"], float(z["tile_size0"]), float(z["mpp0"]))
        keep = exc < EXCLUDED_TILE_FRACTION
        is_tumour = (tum >= TUMOUR_TILE_FRACTION) & keep
        row = {"slide_id": sid, "class": labels[sid][1], "n_tiles": len(tum), "n_tumour": int(is_tumour.sum()),
               "n_excluded": int((~keep).sum()), "auc": "", "note": ""}
        notes = [SEPARATE_NOTE] if sid in NOT_EXHAUSTIVELY_ANNOTATED else []
        if not is_tumour.any():
            notes.append("no tumour tile")
            no_tumour.append(sid)
        else:
            auc = stats.auc(is_tumour[keep].astype(int), np.asarray(z["contrib"], float)[keep])
            if math.isnan(auc):
                notes.append("no tile outside the tumour")
            else:
                row["auc"] = repr(float(auc))
                if sid in NOT_EXHAUSTIVELY_ANNOTATED:
                    separate[sid] = float(auc)
                else:
                    aucs.append(float(auc))
        row["note"] = "; ".join(notes)
        rows.append(row)
    _write_csv(out_csv, ["slide_id", "class", "n_tiles", "n_tumour", "n_excluded", "auc", "note"], rows)
    q1, med, q3 = (float(v) for v in np.percentile(aucs, [25, 50, 75])) if aucs else (math.nan,) * 3
    return {"n_positive": len(positives), "n_scored": len(aucs), "median": med, "q1": q1, "q3": q3,
            "separate": separate, "no_tumour_tile": no_tumour, "annotation_missing": missing,
            "annotation_unreadable": unreadable, "technical_failure": sorted(failed & set(positives))}


class _Removal:
    """The ensemble logit of one slide after any set of tiles is removed, without re-running the models on the bag.
    The tile embeddings do not depend on the other tiles, and the attention softmax renormalises over the kept tiles,
    so the logit is exactly mil.ensemble_logit on h[keep]. The kept weights come from the attention scores by a
    log-sum-exp over the kept tiles, so no kept subset can underflow to 0/0."""

    def __init__(self, models: list[mil.ABMIL], h: Tensor):
        h = h.float()
        self.a, self.s, self.bias = [], [], []
        with torch.no_grad():
            was = [m.training for m in models]
            try:
                for m in models:
                    m.eval()
                    x = m.fc(h)
                    if m.pooling == "mean":
                        a = torch.zeros(len(h))
                    else:
                        a = m.attention_c(m.attention_a(x) * m.attention_b(x)).squeeze(-1)
                    self.a.append(a.double().numpy())
                    self.s.append((x @ m.classifier.weight.T).squeeze(-1).double().numpy())
                    self.bias.append(float(m.classifier.bias.squeeze()))
            finally:
                for m, t in zip(models, was, strict=True):
                    m.train(t)

    def logit(self, keep: np.ndarray) -> float:
        out = []
        for a, s, b in zip(self.a, self.s, self.bias, strict=True):
            ak = a[keep]
            w = np.exp(ak - (ak.max() + np.log(np.exp(ak - ak.max()).sum())))      # softmax via log-sum-exp
            out.append(float((w * s[keep]).sum()) + b)
        return float(np.mean(out))


def _conditions(n: int) -> list[tuple[str, int]]:
    """(name, tiles removed) of the deletion test for a slide of n tiles."""
    return ([(f"top{k}", k) for k in DELETION_TOP_K]
            + [(f"top{round(f * 100)}pct", math.ceil(f * n)) for f in DELETION_TOP_FRACTION])


def _predictions(paths: Paths) -> dict[str, float]:
    """slide_id -> probability of model M on CAMELYON16 test, unadapted."""
    with open(paths.runs / "predictions" / "M.csv", newline="") as f:
        return {r["slide_id"]: float(r["prob"]) for r in csv.DictReader(f)
                if r["set"] == TEST_SET and r["stage"] == "unadapted"}


def _triage(paths: Paths) -> float:
    return float(json.loads((paths.runs / "M" / "thresholds.json").read_text())["triage"])


def recorded_test_failures(paths: Paths) -> int | None:
    """The number of CAMELYON16 test slides the frozen predictions record as technical failures: runs/predictions/
    M.json (the companion `cm predict` writes), else runs/results/results.json (technical_failures); None if neither
    file holds the count. A file that is not JSON, or a count that is not a number, raises EvaluationError."""
    for path, keys in ((predict.companion_path(paths, "M"), ("sets", TEST_SET, "failed")),
                       (paths.runs / "results" / "results.json", ("technical_failures", TEST_SET, "failed"))):
        if not path.is_file():
            continue
        rel = path.relative_to(paths.root).as_posix()
        try:
            d = json.loads(path.read_text())
        except ValueError:
            raise evaluate.EvaluationError(f"{rel}: not valid JSON") from None
        for k in keys:
            d = d.get(k) if isinstance(d, dict) else None
        if d is None:
            continue
        if isinstance(d, bool) or not isinstance(d, int):
            raise evaluate.EvaluationError(f"{rel}: the count of c16-test technical failures is not a number")
        return d
    return None


def technical_failures(paths: Paths, labels: dict, prob: dict[str, float]) -> list[str]:
    """The CAMELYON16 test slides without a prediction of model M, sorted: the technical failures (SAP §5.6). Their
    number must be the one the predictions record (recorded_test_failures), and every prediction must be of a test
    slide; EvaluationError otherwise."""
    without, stray = sorted(set(labels) - set(prob)), set(prob) - set(labels)
    recorded = recorded_test_failures(paths)
    if stray or len(without) != (recorded or 0):
        raise evaluate.EvaluationError(
            f"runs/predictions/M.csv ({len(prob)} c16-test slides) and the test labels ({len(labels)}) do not cover "
            f"the same slides: {len(without)} without a prediction, {len(stray)} without a label, and "
            + ("no record of a technical failure" if recorded is None else
               f"{recorded} technical failure(s) recorded in runs/predictions/M.json or results.json"))
    return without


def _errors(paths: Paths) -> dict[str, list[str]]:
    """Model M at its triage threshold on CAMELYON16 test (positive = prob >= triage, as stats.sens_spec):
    the true positives, false negatives and false positives among the scored slides, and the recorded technical
    failures ("failed"), each sorted."""
    labels, prob, t = evaluate.read_c16_test_labels(paths), _predictions(paths), _triage(paths)
    out: dict[str, list[str]] = {"TP": [], "FN": [], "FP": [], "failed": technical_failures(paths, labels, prob)}
    for sid in sorted(prob):
        y = labels[sid][0]
        if y == 1:
            out["TP" if prob[sid] >= t else "FN"].append(sid)
        elif prob[sid] >= t:
            out["FP"].append(sid)
    return out


DELETION_COLUMNS = ["slide_id", "condition", "n_tiles", "k", "top_drop", "random_drop", "difference", "note"]
RATIO_NOT_DEFINED = "not defined (random drop ≈ 0)"


def deletion_summary(rows: list[dict]) -> dict[str, dict]:
    """Per condition (deviations entry 10): n_slides, n_skipped, the median top drop, the median random drop, their
    difference (median top - median random) and the ratio median top / median random, which is given only when the
    median random drop exceeds DELETION_RATIO_MIN_RANDOM; otherwise ratio is None and ratio_note says why."""
    out = {}
    for name in [name for name, _ in _conditions(1)]:
        mine = [r for r in rows if r["condition"] == name]
        done = [r for r in mine if not r["note"]]
        top = float(np.median([float(r["top_drop"]) for r in done])) if done else math.nan
        rand = float(np.median([float(r["random_drop"]) for r in done])) if done else math.nan
        defined = bool(done) and rand > DELETION_RATIO_MIN_RANDOM
        out[name] = {"n_slides": len(done), "n_skipped": len(mine) - len(done), "median_top_drop": top,
                     "median_random_drop": rand, "difference": top - rand if done else math.nan,
                     "ratio": top / rand if defined else None,
                     "ratio_note": "" if defined or not done else RATIO_NOT_DEFINED}
    return out


def deletion_test(paths: Paths, out_csv: Path) -> dict:
    """The true-positive slides at model M's triage threshold: the ensemble logit minus its logit with tiles removed,
    for the top 1, 5, 20 tiles and the top 1 % and 5 % (ceil) by contribution, against the mean drop over
    DELETION_RANDOM_DRAWS random removals of as many tiles (default_rng([MASTER_SEED, index in the sorted true
    positives]), without replacement). k >= n tiles is recorded and skipped. out_csv: DELETION_COLUMNS, difference
    being top_drop - random_drop. Returns {"n_slides", "min_random_for_ratio", "conditions": deletion_summary}."""
    evaluate.check_stamp2(paths)
    models = mil.load_fold_models(paths, "M")
    if not models:
        raise FileNotFoundError(f"no fold models in {paths.runs / 'M'}")
    tp = _errors(paths)["TP"]
    files = feature_files(paths, "c16", tp)
    rows = []
    for index, sid in enumerate(tp):
        h = torch.from_numpy(store.read_features(files[sid], FEATURE))
        n = len(h)
        contrib = slide_contributions(models, h)["contrib"]
        removal = _Removal(models, h)
        full = removal.logit(np.ones(n, bool))
        rng = np.random.default_rng([MASTER_SEED, index])
        for name, k in _conditions(n):
            row = {"slide_id": sid, "condition": name, "n_tiles": n, "k": k, "top_drop": "", "random_drop": "",
                   "difference": "", "note": ""}
            if k >= n:
                row["note"] = "k >= n tiles: skipped"
            else:
                keep = np.ones(n, bool)
                keep[top_tiles(contrib, k)] = False
                top = full - removal.logit(keep)
                drops = []
                for _ in range(DELETION_RANDOM_DRAWS):
                    keep = np.ones(n, bool)
                    keep[rng.choice(n, size=k, replace=False)] = False
                    drops.append(full - removal.logit(keep))
                rand = float(np.mean(drops))
                row.update(top_drop=repr(top), random_drop=repr(rand), difference=repr(top - rand))
            rows.append(row)
    _write_csv(out_csv, DELETION_COLUMNS, rows)
    return {"n_slides": len(tp), "min_random_for_ratio": DELETION_RATIO_MIN_RANDOM,
            "conditions": deletion_summary(rows)}


def _sheet(h5_path: Path, npz: dict, title: str, out_png: Path) -> Path:
    """The thumbnail, the contribution map and the top tiles of one slide, stacked under a title."""
    import tempfile

    from PIL import Image, ImageDraw

    thumb, _ = store.read_mask_and_thumbnail(h5_path)
    with tempfile.TemporaryDirectory() as tmp:
        m = Image.open(contribution_map(h5_path, npz, Path(tmp) / "map.png")).convert("RGB")
        g = Image.open(gallery(h5_path, npz, Path(tmp) / "gallery.png")).convert("RGB")
        m.load()
        g.load()
    t = Image.fromarray(np.asarray(thumb)).convert("RGB")
    width = 1000
    panels = [im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS) for im in (t, m, g)]
    sheet = Image.new("RGB", (width, 30 + sum(p.height for p in panels)), "white")
    ImageDraw.Draw(sheet).text((8, 8), title, fill="black")
    y = 30
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def error_review_sheets(paths: Paths, out_dir: Path) -> Path:
    """One PNG per false negative and false positive of model M at its triage threshold on CAMELYON16 test (thumbnail,
    contribution map, the GALLERY_TILES top tiles), and out_dir/error_review.csv: slide_id, error (FN/FP), category,
    note. The author fills category with one of ERROR_CATEGORIES; a rerun keeps what is already filled in."""
    evaluate.check_stamp2(paths)
    err = _errors(paths)
    todo = sorted([(s, "FN") for s in err["FN"]] + [(s, "FP") for s in err["FP"]])
    files = feature_files(paths, "c16", [s for s, _ in todo])
    csv_path = out_dir / "error_review.csv"
    kept: dict[str, dict] = {}
    if csv_path.is_file():
        with open(csv_path, newline="") as f:
            kept = {r["slide_id"]: r for r in csv.DictReader(f)}
        for r in kept.values():
            if r["category"] and r["category"] not in ERROR_CATEGORIES:
                raise ValueError(f"{csv_path.name}: {r['category']!r} is not one of {list(ERROR_CATEGORIES)}")
    rows = []
    for sid, kind in todo:
        _sheet(files[sid], _contrib(paths, sid), f"{sid}: {'false negative' if kind == 'FN' else 'false positive'}",
               out_dir / f"{sid}.png")
        old = kept.get(sid, {})
        rows.append({"slide_id": sid, "error": kind, "category": old.get("category", ""), "note": old.get("note", "")})
    stale = "no longer an error at this threshold; "
    now = {sid for sid, _ in todo}
    for sid, old in sorted(kept.items()):
        if sid not in now and old["category"]:
            note = old["note"] if old["note"].startswith(stale) else stale + old["note"]
            rows.append({"slide_id": sid, "error": old["error"], "category": old["category"], "note": note})
    _write_csv(csv_path, ["slide_id", "error", "category", "note"], rows)
    return out_dir


ABSENT_STATUS = (403, 404)      # a public bucket answers 403 as well as 404 for a key that is not there


def download_test_annotations(paths: Paths, urlopen=urllib.request.urlopen) -> dict[str, int]:
    """The annotations of the positive CAMELYON16 test slides, into data/qc/annotations_test/; a file already there
    is kept, a 404 or 403 is recorded with its status and the slide skipped, any other HTTP error aborts. Behind the
    gate. Returns {slide_id: status} of the slides the bucket has none for."""
    evaluate.check_stamp2(paths)
    missing: dict[str, int] = {}
    for sid in _positives(paths):
        dest = test_annotation_dir(paths) / f"{sid}.xml"
        if dest.is_file():
            continue
        try:
            bucket.download_small(c16_test_annotation_key(sid), dest, urlopen)
        except urllib.error.HTTPError as e:
            if e.code not in ABSENT_STATUS:
                raise
            missing[sid] = e.code
    return missing


def _clean(x):
    """JSON-safe: nan and inf become null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def run_eval(paths: Paths, urlopen=urllib.request.urlopen) -> dict:
    """The gate, the annotation download, then localisation, the deletion test and the error-review sheets. Writes
    runs/explain/{localisation.csv, deletion.csv, error_review/, explain.json} and returns the summary."""
    evaluate.check_stamp2(paths)
    statuses = download_test_annotations(paths, urlopen)
    base = explain_dir(paths)
    files, _ = c16_test_feature_files(paths)
    if any(not _contrib_path(paths, s).is_file() for s in files):
        write_contributions(paths)
    loc = localisation(paths, base / "localisation.csv")
    dele = deletion_test(paths, base / "deletion.csv")
    err = _errors(paths)
    error_review_sheets(paths, base / "error_review")
    summary = {"localisation": loc, "deletion": dele,
               "error_review": {"false_negatives": len(err["FN"]), "false_positives": len(err["FP"])},
               "technical_failures": err["failed"],          # c16-test slides without a prediction (SAP §5.6)
               "not_exhaustively_annotated": list(NOT_EXHAUSTIVELY_ANNOTATED),     # deviations entry 12
               "annotation_missing": loc["annotation_missing"],
               "annotation_unreadable": loc["annotation_unreadable"],
               "annotation_http_status": statuses,          # this run's 403/404 answers, by slide
               "no_tumour_tile": loc["no_tumour_tile"]}
    summary = _clean(summary)
    (base / "explain.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
