"""Re-run tifflayout.map_levels on every probe JSON (data/qc/probe/<set>/*.json), without the network or any slide.

A probe JSON keeps each TIFF page's size, tiling and compression and the OpenSlide levels' sizes: all that map_levels
looks at, except the tile offsets, whose number it checks against the tile grid (rebuilt here as zeros of that length).
It counts, per dataset and vendor: slides mapped by size (every level has exactly one page of its size, or for Philips
one of its padded size), slides mapped by file order only (the size match failed or was ambiguous), slides where both
rules apply and agree, slides where both apply and disagree (map_levels refuses those), and other errors.

Usage, from the repo root:  uv run python docs/notes/layout_check.py"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from camelyon_mil import tifflayout
from camelyon_mil.tifflayout import PageLayout, SparseLayoutError, TiffLayout

ROOT = Path(__file__).resolve().parents[2]


def layout_of(info: dict) -> TiffLayout:
    pages = []
    for p in info["pages"]:
        tw, th = p["tile"] if p.get("tiled") and p.get("tile") else (0, 0)
        n = (-(-p["width"] // tw) * -(-p["height"] // th)) if tw and th else 1
        pages.append(PageLayout(p["width"], p["height"], bool(p["tiled"]), tw, th, np.zeros(n, np.int64),
                                np.ones(n, np.int64), p["compression"]))
    return TiffLayout(0, bool(info.get("bigtiff")), tuple(pages), ())


def classify(info: dict) -> list[str]:
    dims = [tuple(d) for d in info["level_dimensions"]]
    vendor = info["metadata"].get("vendor", "")
    layout = layout_of(info)
    tiled = [p for p in layout.pages if p.tiled]
    try:
        tifflayout._match_levels(dims, tiled, vendor)
        by_size = True
    except SparseLayoutError:
        by_size = False
    order_applies = vendor == "philips" and not tifflayout._order_rule_failure(dims, tiled)
    try:
        tifflayout.map_levels(dims, layout, vendor)
    except SparseLayoutError as e:
        return ["disagreed" if "disagree" in str(e) else "error"]
    tags = ["mapped by size"] if by_size else ["mapped by order"]
    if by_size and order_applies:
        tags.append("agreed")
    return tags


def main() -> None:
    counts: dict[tuple[str, str], Counter] = {}
    for dataset in ("c16", "c17"):
        for j in sorted((ROOT / "data/qc/probe" / dataset).glob("*.json")):
            info = json.loads(j.read_text())
            if not info.get("level_dimensions") or not info.get("pages"):
                key, tags = (dataset, "unopened"), ["no layout (open_error)"]
            else:
                key, tags = (dataset, info["metadata"].get("vendor", "") or "none"), classify(info)
            c = counts.setdefault(key, Counter())
            c["slides"] += 1
            c.update(tags)
    cols = ("slides", "mapped by size", "mapped by order", "agreed", "disagreed", "error", "no layout (open_error)")
    for (dataset, vendor), c in sorted(counts.items()):
        print(f"{dataset} {vendor}: " + ", ".join(f"{k} {c[k]}" for k in cols if k == "slides" or c[k]))


if __name__ == "__main__":
    main()
