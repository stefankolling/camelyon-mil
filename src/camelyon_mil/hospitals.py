"""Which CAMELYON17 centre is which hospital (spec §4.5, check 3): the evidence, from each slide's scanner metadata.

The CAMELYON17 README lists the five hospitals but not which `center` index (0–4) is which. CAMELYON16's indices are
known: 0 = Radboud UMC, 1 = UMC Utrecht (its README's slide-ID ranges agree with the center column of its reference
file). A slide's signature, from its probe (probe.py): the scanner's manufacturer, the µm/px, the converter's
software and settings, and the tiling, compression and JPEG tables of the full-resolution page. A centre's signature
is each field's most common value, with the share of slides that have it. A CAMELYON17 centre whose signature equals
a CAMELYON16 centre's on every field most likely holds the same hospital's scans; centres that match none are new.
The decision (the mapping, and so the three new hospitals of H2) is the owner's: docs/data/hospital-mapping.csv."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .cases import CASE_NUMBER
from .config import Paths
from .probe import probe_dir

FIELDS = ("vendor", "manufacturer", "mpp", "software", "tiff_software", "derivation", "compression_ratio",
          "tile", "compression", "jpegtables", "levels")
MPP_REL_TOL = 0.01        # two centres' µm/px count as equal within 1 %


# the key, then up to 6 separator characters that are not letters or digits (as cases.CASE_PATTERN accepts; a quote
# may be among them)
_KEY = re.compile(r"sourceFilename(?P<sep>[^A-Za-z0-9]{0,6})")
_UNQUOTED = re.compile(r"[^\s,\"']*")
_LEFTOVER_CASE = re.compile(rf"(?<![A-Za-z0-9])(?:{CASE_NUMBER})(?![A-Za-z0-9])")
CASE_TOKEN = "<case>"


def _without_source_filename(value: str) -> str:
    """Removes each `sourceFilename` key's value: if a quote opened it (in the separator), up to the closing quote or
    the end of the text (a cut-off value); else up to the next space, comma or quote."""
    out, pos = [], 0
    for m in _KEY.finditer(value):
        if m.start() < pos:
            continue
        out.append(value[pos:m.start()])
        if any(q in m["sep"] for q in "\"'"):
            close = re.search(r"[\"']", value[m.end():])
            pos = m.end() + close.end() if close else len(value)
        else:
            pos = _UNQUOTED.match(value, m.end()).end()
    return "".join(out) + value[pos:]


def _derivation(value: str) -> str:
    """The converter's derivation text without the slide's own file name: the value of the `sourceFilename` key
    (quoted in any form, unquoted or cut off) is removed; any other quoted value, such as a version, stays. The name is
    unique per slide and holds a pathology case number (an accession number, which does not belong in data/qc or the
    report). As a backstop, any text left that looks like a case number (cases.CASE_NUMBER) becomes CASE_TOKEN, so two
    slides that differ only in it agree. What stays is the converter and its settings."""
    value = _LEFTOVER_CASE.sub(CASE_TOKEN, _without_source_filename(value))
    return re.sub(r"\s+", " ", value).strip(" ,;-")


def signature(info: dict) -> dict[str, str]:
    m = info.get("metadata") or {}
    p0 = (info.get("pages") or [{}])[0]
    mpp = info.get("mpp0")
    return {
        "vendor": m.get("vendor", ""),
        "manufacturer": m.get("manufacturer", ""),
        "mpp": f"{mpp:.4f}" if mpp else "",
        "software": m.get("philips.DICOM_SOFTWARE_VERSIONS", ""),
        "tiff_software": m.get("tiff.Software", ""),
        "derivation": _derivation(m.get("philips.DICOM_DERIVATION_DESCRIPTION", "")),
        "compression_ratio": m.get("philips.DICOM_LOSSY_IMAGE_COMPRESSION_RATIO", ""),
        "tile": "x".join(str(v) for v in p0["tile"]) if p0.get("tile") else "",
        "compression": str(p0["compression"]) if "compression" in p0 else "",
        "jpegtables": p0.get("jpegtables") or "",
        "levels": str(len(info["level_dimensions"])) if info.get("level_dimensions") else "",
    }


def slide_rows(paths: Paths) -> list[dict]:
    rows = []
    for dataset in ("c16", "c17"):
        for j in sorted(probe_dir(paths, dataset).glob("*.json")):
            info = json.loads(j.read_text())
            rows.append({"dataset": dataset, "center": int(info["center"]), "slide_id": info["slide_id"],
                         **signature(info)})
    return rows


def centre_table(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["center"])].append(r)
    out = []
    for (dataset, center), rs in sorted(groups.items()):
        row: dict = {"dataset": dataset, "center": center, "slides": len(rs)}
        for f in FIELDS:
            value, n = Counter(r[f] for r in rs).most_common(1)[0]
            row[f], row[f + "_share"] = value, n / len(rs)
        out.append(row)
    return out


def _same(field: str, a: str, b: str) -> bool:
    if field == "mpp" and a and b:
        return abs(float(a) - float(b)) <= MPP_REL_TOL * float(b)
    return a == b


def match_centres(centres: list[dict]) -> list[dict]:
    c16 = [c for c in centres if c["dataset"] == "c16"]
    out = []
    for a in (c for c in centres if c["dataset"] == "c17"):
        for b in c16:
            differ = [f for f in FIELDS if not _same(f, a[f], b[f])]
            out.append({"c17_center": a["center"], "c16_center": b["center"],
                        "fields_equal": len(FIELDS) - len(differ), "differ": " ".join(differ)})
    return out


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dataset"])
        w.writeheader()
        w.writerows(rows)


def run(paths: Paths) -> tuple[list[dict], list[dict], list[dict]]:
    slides = slide_rows(paths)
    centres = centre_table(slides)
    matches = match_centres(centres)
    _write(paths.qc / "hospital_slides.csv", slides)
    _write(paths.qc / "hospital_centres.csv", centres)
    _write(paths.qc / "hospital_matches.csv", matches)
    return slides, centres, matches
