"""Per-tile contributions of the frozen ensemble, contribution maps, tile galleries and morphology clusters (SAP §7.7).

Everything here is label-free: a map or a gallery carries the slide id and its contributions, nothing else. The
contributions are those of model M's five unadapted fold models on phikon_raw, in eval mode on the CPU. The ABMIL
logit splits exactly into per-tile contributions (mil.ABMIL.contributions), so a map shows where the slide's score
comes from: red pushes towards tumour, blue against (matplotlib RdBu_r, symmetric around 0).

A level-0 pixel is mpp0 / mask_mpp thumbnail pixels: the thumbnail is stored at the tissue-mask level.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import manifest, mil, store
from .config import (
    CLUSTER_EXAMPLES,
    CLUSTER_K,
    CLUSTER_N_INIT,
    CLUSTER_TOP_FRACTION,
    GALLERY_TILES,
    MAP_ALPHA,
    MASTER_SEED,
    Paths,
)
from .features import feature_files

CONTRIB_LABEL = "contribution to the slide logit (red: towards tumour)"
TEST_SET = "c16-test"
FEATURE = "phikon_raw"


def explain_dir(paths: Paths) -> Path:
    return paths.runs / "explain"


def slide_contributions(models: list[mil.ABMIL], h: Tensor) -> dict:
    """{"contrib" (n,): the ensemble's per-tile contributions, which sum to "logit"; "attn" (n,): the fold models'
    mean attention weights; "logit": the ensemble logit}. Eval mode and no gradients; the models' mode is restored."""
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


def write_contributions(paths: Paths, arm: str = "M", set_name: str = TEST_SET) -> list[Path]:
    """runs/explain/contrib/<slide_id>.npz for every CAMELYON16 test slide: coords0, tile_size0, mpp0, mask_mpp,
    contrib, attn, logit."""
    if set_name != TEST_SET:
        raise ValueError(f"explain covers the set {TEST_SET!r}, not {set_name!r}")
    models = mil.load_fold_models(paths, arm)
    if not models:
        raise FileNotFoundError(f"no fold models in {paths.runs / arm}")
    files = feature_files(paths, "c16", _test_ids(paths))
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
    top ceil(1 %) contributing tiles of every CAMELYON16 test slide. out_csv: cluster, slide_id, tile_index, distance
    (to the cluster's centre), sorted by cluster then distance. out_png: CLUSTER_EXAMPLES tiles per cluster, the closest
    to its centre, one row per cluster. Returns {"n_tiles", "sizes", "rows"}."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from sklearn.cluster import KMeans

    files = feature_files(paths, "c16", _test_ids(paths))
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
    """The contributions, then a map and a gallery per slide, then the clusters. Returns the counts."""
    base = explain_dir(paths)
    files = feature_files(paths, "c16", _test_ids(paths))
    written = write_contributions(paths, arm)
    for sid, f in files.items():
        npz = _contrib_path(paths, sid)
        contribution_map(f, npz, base / "maps" / f"{sid}.png")
        gallery(f, npz, base / "galleries" / f"{sid}.png")
    res = clusters(paths, base / "clusters.png", base / "clusters.csv")
    return {"slides": len(written), "cluster_tiles": res["n_tiles"], "cluster_sizes": res["sizes"]}
