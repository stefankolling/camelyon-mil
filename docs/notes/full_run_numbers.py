"""The full CAMELYON16 run's numbers in docs/pilot-report.md, from the HDF5 attrs and the manifest (no sealed data).

Usage, from the repo root:  uv run python docs/notes/full_run_numbers.py [PAUSE_S=2369]

tumor_020 was stopped by hand (SIGSTOP) mid-extraction; its `seconds` attr includes PAUSE_S of that pause (the
monotonic clock runs while a process is stopped), estimated as its seconds minus its tiles at 43 tiles/s."""
import csv
import statistics as st
import sys
from pathlib import Path

from camelyon_mil import store

ROOT = Path(__file__).resolve().parents[2]
PAUSE = {"tumor_020": float(sys.argv[1]) if len(sys.argv) > 1 else 2369.0}
man = {r["slide_id"]: r for r in csv.DictReader(open(ROOT / "data/meta/manifest.csv"))}


def centre(sid: str) -> str:
    """CAMELYON16 train slides: normal_001–100 and tumor_001–070 are Radboud, the rest Utrecht."""
    kind, n = sid.split("_")
    if kind == "test":
        return "test"
    return "Radboud" if int(n) <= (100 if kind == "normal" else 70) else "Utrecht"


rows = []
for p in sorted((ROOT / "data/features/c16").glob("*.h5")):
    a = store.read_attrs(p)
    sid = p.stem
    rows.append(dict(id=sid, kind=sid.split("_")[0], c=centre(sid), tiles=int(a["n_tiles"]),
                     s=float(a["seconds"]) - PAUSE.get(sid, 0.0),
                     fetched=int(a.get("bytes_fetched", man[sid]["size"])),    # tumor_108: fetched whole
                     size=int(man[sid]["size"]), h5=p.stat().st_size, mf=a.get("mask_fraction")))


def line(name: str, k: list[dict]) -> None:
    tiles, secs = sum(r["tiles"] for r in k), sum(r["s"] for r in k)
    print(f"{name:16} n={len(k):3d}  tiles median {st.median(r['tiles'] for r in k):6.0f} sum {tiles:9d}  "
          f"hours {secs / 3600:5.1f}  tiles/s {tiles / secs:5.1f}  "
          f"fetched {100 * sum(r['fetched'] for r in k) / sum(r['size'] for r in k):4.1f}% of "
          f"{sum(r['size'] for r in k) / 1e9:6.1f} GB  h5 {sum(r['h5'] for r in k) / 1e9:5.1f} GB  "
          f"mask_fraction median {st.median(float(r['mf']) for r in k if r['mf'] is not None):.2f}")


for kind in ("normal", "tumor", "test"):
    for c in ("Radboud", "Utrecht", "test"):
        if k := [r for r in rows if r["kind"] == kind and r["c"] == c]:
            line(f"{kind}/{c}", k)
line("all", rows)
print("mask_fraction > 0.6:", sorted((r["id"], round(float(r["mf"]), 2)) for r in rows if r["mf"] and r["mf"] > 0.6))
print("most tiles:", max((r["tiles"], r["id"]) for r in rows), " fewest:", min((r["tiles"], r["id"]) for r in rows))
