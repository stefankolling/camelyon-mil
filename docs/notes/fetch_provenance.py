"""Count how the feature files of one set were fetched: the numbers behind spec §4.5 check 1.

Reads the HDF5 attrs of data/features/<set>/*.h5 (not recursively: superseded files are not features), read-only,
and the sidecars data/slides/*.fetch.json if any are left (the runner deletes them with the slides). Prints:
- fetch (range, whole, unknown) and md5_verified (true, false);
- every fallback_reason (a slide that went whole after the sparse fetch refused its layout);
- the mask methods, and whether each file's md5 attr is the manifest MD5 of its slide;
- the form of the recorded ETags: a plain 32-hex ETag is S3's MD5 of a single-part upload, so it is compared with
  the manifest MD5; a multipart one ("<hex>-N") is an MD5 of the N parts' MD5s and proves nothing about the file.

Needs data/meta/manifest.csv (only its slide_id and md5 columns are read). Writes nothing.
Run: uv run python docs/notes/fetch_provenance.py [--set c16]
"""

import argparse
import csv
import json
import re
from collections import Counter

from camelyon_mil import config, store

PLAIN = re.compile(r"[0-9a-f]{32}")
MULTIPART = re.compile(r"[0-9a-f]{32}-(\d+)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="c16")
    args = ap.parse_args()
    paths = config.project_paths()
    with open(paths.manifest, newline="") as f:
        md5 = {r["slide_id"]: r["md5"].lower() for r in csv.DictReader(f)}
    files = sorted((paths.features / args.set).glob("*.h5"))
    attrs = {p.stem: store.read_attrs(p) for p in files}
    print(f"{len(attrs)} feature files in {paths.features / args.set} (not recursive)")
    print("fetch:", dict(Counter(a.get("fetch", "none recorded") for a in attrs.values())))
    print("md5_verified:", dict(Counter(str(a.get("md5_verified", "none recorded")) for a in attrs.values())))
    print("whole and verified:", sorted(s for s, a in attrs.items() if a.get("fetch") == "whole"
                                         and a.get("md5_verified") is True))
    print("mask_method:", dict(Counter(a.get("mask_method", "none recorded") for a in attrs.values())))
    print("md5 attr = manifest MD5:", dict(Counter(str(a.get("md5", "").lower() == md5.get(s)) for s, a in
                                                    attrs.items())))
    reasons = {s: a["fallback_reason"] for s, a in attrs.items() if "fallback_reason" in a}
    for side in sorted(paths.slides.glob("*.fetch.json")):
        info = json.loads(side.read_text())
        if "fallback_reason" in info:
            reasons.setdefault(side.name.split(".")[0], info["fallback_reason"])
    print(f"fallback_reason: {len(reasons)}" + "".join(f"\n  {s}: {r}" for s, r in sorted(reasons.items())))
    print(f"sidecars left in {paths.slides}: {len(list(paths.slides.glob('*.fetch.json')))}")

    ranged = {s: a for s, a in attrs.items() if a.get("fetch") == "range"}
    etags = {s: str(a["etag"]).strip('"').lower() for s, a in ranged.items() if "etag" in a}
    plain = {s: e for s, e in etags.items() if PLAIN.fullmatch(e)}
    parts = {s: int(m.group(1)) for s, e in etags.items() if (m := MULTIPART.fullmatch(e))}
    other = sorted(set(etags) - set(plain) - set(parts))
    print(f"range-fetched: {len(ranged)}; with an etag: {len(etags)}; plain 32-hex: {len(plain)}; "
          f"multipart: {len(parts)}; other: {other}")
    if parts:
        n = sorted(parts.values())
        print(f"  parts per multipart ETag: min {n[0]}, median {n[len(n) // 2]}, max {n[-1]}")
    if plain:
        match = sorted(s for s, e in plain.items() if e == md5.get(s))
        print(f"  plain ETag = manifest MD5: {len(match)} match, {len(plain) - len(match)} mismatch: "
              f"{sorted(set(plain) - set(match))}")


if __name__ == "__main__":
    main()
