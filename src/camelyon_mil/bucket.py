"""Read the public CAMELYON bucket: the object listing and the small metadata files.

The labels are sealed on disk. data/meta/ holds only what the pipeline may see before the evaluation: the `*/images/*`
part of the listing, the checksums of the images and the READMEs. The full listing (whose annotation keys show which
test slides and which CAMELYON17 slides hold tumour), the full checksum files, CAMELYON16's evaluation/reference.csv
and CAMELYON17's stages.csv go to data/sealed/ only. CAMELYON17's labels are sealed since Plan 2: the patient split
(split.py) is the only module that uses them, and passes on only the adaptation patients' labels; the manifest check
(manifest.check_written) opens the file too, for the class totals only."""
from __future__ import annotations

import csv
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .config import BUCKET_URL, Paths

_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

METADATA_KEYS: tuple[str, ...] = (
    "CAMELYON16/README.md",
    "CAMELYON16/checksums.md5",
    "CAMELYON16/evaluation/reference.csv",
    "CAMELYON17/README.md",
    "CAMELYON17/checksums.md5",
    "CAMELYON17/stages.csv",
)

SEALED_KEYS = frozenset({"CAMELYON16/evaluation/reference.csv",   # the CAMELYON16 test labels
                         "CAMELYON17/stages.csv"})                 # every CAMELYON17 label (split.py passes on some)
CHECKSUM_KEYS = frozenset({"CAMELYON16/checksums.md5", "CAMELYON17/checksums.md5"})  # full copy sealed

Opener = Callable[..., object]


def object_url(key: str) -> str:
    return BUCKET_URL + urllib.parse.quote(key)


def list_objects(prefix: str, urlopen: Opener = urllib.request.urlopen) -> Iterator[tuple[str, int]]:
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        with urlopen(BUCKET_URL + "?" + urllib.parse.urlencode(query), timeout=60) as resp:
            root = ET.fromstring(resp.read())
        for item in root.findall("s:Contents", _NS):
            yield item.find("s:Key", _NS).text, int(item.find("s:Size", _NS).text)
        if root.find("s:IsTruncated", _NS).text != "true":
            return
        token = root.find("s:NextContinuationToken", _NS).text


def write_listing(path: Path, rows: Iterable[tuple[str, int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "size"])
        for key, size in rows:
            w.writerow([key, size])
            n += 1
    return n


def is_image_key(key: str) -> bool:
    parts = key.split("/")
    return len(parts) >= 3 and parts[1] == "images"


def image_checksums(text: str) -> str:
    """Only the `images/...` lines of a checksums.md5 file."""
    keep = []
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].strip().lstrip("*").startswith("images/"):
            keep.append(line)
    return "".join(f"{line}\n" for line in keep)


def local_name(key: str) -> str:
    return key.replace("/", "_")


def download_small(key: str, dest: Path, urlopen: Opener = urllib.request.urlopen) -> Path:
    with urlopen(object_url(key), timeout=120) as resp:
        data = resp.read()
    return _write_atomic(dest, data)


def _write_atomic(dest: Path, data: bytes) -> Path:
    """Write via `<dest>.part`, renamed into place; a failed write leaves neither dest nor the `.part` behind."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        part.write_bytes(data)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def fetch_metadata(paths: Paths, urlopen: Opener = urllib.request.urlopen) -> Path:
    """The listing and the metadata files, split into meta/ (open) and sealed/ (test labels). Returns
    meta/bucket.csv."""
    rows = [row for prefix in ("CAMELYON16/", "CAMELYON17/") for row in list_objects(prefix, urlopen)]
    write_listing(paths.sealed / "bucket_full.csv", rows)
    listing = paths.meta / "bucket.csv"
    write_listing(listing, [(key, size) for key, size in rows if is_image_key(key)])
    for key in METADATA_KEYS:
        name = local_name(key)
        if key in SEALED_KEYS:
            download_small(key, paths.sealed / "raw" / name, urlopen)
        elif key in CHECKSUM_KEYS:
            full = download_small(key, paths.sealed / "raw" / name, urlopen)
            _write_atomic(paths.meta / "raw" / name, image_checksums(full.read_text()).encode())
        else:
            download_small(key, paths.meta / "raw" / name, urlopen)
    return listing
