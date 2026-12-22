"""One table of all slides, built from the bucket listing and the official label files.

Test labels never enter the manifest or data/meta/. The CAMELYON16 reference file is read from
data/sealed/raw/, and the test labels are written to data/sealed/ (read only by the evaluation, plan 3).
CAMELYON17 labels go to data/sealed/c17_labels.csv, used only by the patient split (split.py), which passes on the
adaptation patients' labels; check_written also opens the file, for the class totals only."""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .config import Paths


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    dataset: str      # "c16" | "c17"
    subset: str       # c16: "train" | "test"; c17: "labelled"
    center: int
    patient_id: str   # c16: no patient IDs are published, so = slide_id; c17: "patient_004"
    key: str
    size: int
    md5: str
    label: str        # c16 train only: negative | micro | macro; otherwise ""


def parse_checksums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        md5, name = line.split(maxsplit=1)
        out[name.strip().lstrip("*")] = md5
    return out


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build(listing_csv: Path, reference_csv: Path, stages_csv: Path, c16_md5: Path, c17_md5: Path):
    sizes = {r["key"]: int(r["size"]) for r in _read_csv(listing_csv)}
    md5_16 = parse_checksums(Path(c16_md5).read_text())
    md5_17 = parse_checksums(Path(c17_md5).read_text())
    records: list[SlideRecord] = []
    sealed: list[dict[str, str]] = []
    c17_labels: list[dict[str, str]] = []
    for r in _read_csv(reference_csv):
        sid = r["image"].removesuffix(".tif")
        key = f"CAMELYON16/images/{sid}.tif"
        subset = "test" if sid.startswith("test_") else "train"
        if subset == "test":
            sealed.append({"slide_id": sid, "class": r["class"], "center": r["center"]})
        records.append(SlideRecord(sid, "c16", subset, int(r["center"]), sid, key, sizes[key],
                                   md5_16[f"images/{sid}.tif"], r["class"] if subset == "train" else ""))
    for r in _read_csv(stages_csv):
        name = r["patient"]
        if not name.endswith(".tif"):
            c17_labels.append({"slide_id": name.removesuffix(".zip"), "level": "patient",
                               "stage": r["stage"], "center": r["center"]})
            continue
        sid = name.removesuffix(".tif")
        m = re.fullmatch(r"(patient_\d{3})_node_\d", sid)
        if m is None:
            raise ValueError(f"unexpected CAMELYON17 slide name: {name}")
        key = f"CAMELYON17/images/{name}"
        records.append(SlideRecord(sid, "c17", "labelled", int(r["center"]), m.group(1), key, sizes[key],
                                   md5_17[f"images/{name}"], ""))
        c17_labels.append({"slide_id": sid, "level": "slide", "stage": r["stage"], "center": r["center"]})
    return records, sealed, c17_labels


def write_records(path: Path, records: list[SlideRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[fl.name for fl in fields(SlideRecord)])
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def read_records(path: Path) -> list[SlideRecord]:
    out = []
    for r in _read_csv(path):
        r["center"] = int(r["center"])
        r["size"] = int(r["size"])
        out.append(SlideRecord(**r))
    return out


def write_dicts(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["slide_id"])
        w.writeheader()
        w.writerows(rows)


def check_counts(records: list[SlideRecord], c17_labels: list[dict[str, str]]) -> list[str]:
    """Compare with the counts documented in the READMEs and in Ehteshami Bejnordi et al. 2017."""
    problems: list[str] = []
    c16 = [r for r in records if r.dataset == "c16"]
    train = Counter(r.label for r in c16 if r.subset == "train")
    for label, want in {"negative": 159, "micro": 53, "macro": 58}.items():
        if train[label] != want:
            problems.append(f"c16 train {label}: {train[label]} != {want}")
    n_test = sum(r.subset == "test" for r in c16)
    if n_test != 129:
        problems.append(f"c16 test: {n_test} != 129")
    ids = {r.slide_id for r in c16}
    if "test_049" in ids:
        problems.append("test_049 (removed duplicate) is present")
    if "tumor_111" not in ids:
        problems.append("tumor_111 (renamed normal_86) is missing")
    c17 = [r for r in records if r.dataset == "c17"]
    if len(c17) != 500:
        problems.append(f"c17 slides: {len(c17)} != 500")
    stages = Counter(d["stage"] for d in c17_labels if d["level"] == "slide")
    for label, want in {"negative": 318, "itc": 36, "micro": 59, "macro": 87}.items():
        if stages[label] != want:
            problems.append(f"c17 {label}: {stages[label]} != {want}")
    if sorted(Counter(r.center for r in c17).values()) != [100] * 5:
        problems.append("c17: not 100 slides in each of 5 centres")
    per_patient = Counter(r.patient_id for r in c17)
    if len(per_patient) != 100 or set(per_patient.values()) != {5}:
        problems.append("c17: not 100 patients with 5 nodes each")
    return problems


STALE_REFERENCE = "CAMELYON16_evaluation_reference.csv"   # lived in meta/raw/ before the seal
STAGES = "CAMELYON17_stages.csv"                           # lived in meta/raw/ before Plan 2 sealed it
C17_LABELS = "c17_labels.csv"                              # lived in meta/ before Plan 2 sealed it


def build_and_write(paths: Paths) -> list[str]:
    raw = paths.meta / "raw"
    for stale in (raw / STALE_REFERENCE, raw / STAGES, paths.meta / C17_LABELS):
        stale.unlink(missing_ok=True)                     # stale open copies of labels: deleted, never read
    records, sealed, c17 = build(paths.meta / "bucket.csv", paths.sealed / "raw" / STALE_REFERENCE,
                                 paths.sealed / "raw" / STAGES, raw / "CAMELYON16_checksums.md5",
                                 raw / "CAMELYON17_checksums.md5")
    write_records(paths.manifest, records)
    write_dicts(paths.sealed / "c16_test_labels.csv", sealed)
    write_dicts(paths.sealed / C17_LABELS, c17)
    return check_counts(records, c17)


def check_written(paths: Paths) -> list[str]:
    """check_counts on the manifest and CAMELYON17 labels that build_and_write wrote (for the data-validation
    report, which must not open the labels itself)."""
    return check_counts(read_records(paths.manifest), _read_csv(paths.sealed / C17_LABELS))
