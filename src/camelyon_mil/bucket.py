"""Read the public CAMELYON bucket: the object listing and the small metadata files."""
from __future__ import annotations

import csv
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .config import BUCKET_URL

_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

METADATA_KEYS: tuple[str, ...] = (
    "CAMELYON16/README.md",
    "CAMELYON16/checksums.md5",
    "CAMELYON16/evaluation/reference.csv",
    "CAMELYON17/README.md",
    "CAMELYON17/checksums.md5",
    "CAMELYON17/stages.csv",
)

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


def local_name(key: str) -> str:
    return key.replace("/", "_")


def download_small(key: str, dest: Path, urlopen: Opener = urllib.request.urlopen) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(object_url(key), timeout=120) as resp:
        data = resp.read()
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return dest


def fetch_metadata(meta_dir: Path, urlopen: Opener = urllib.request.urlopen) -> Path:
    listing = meta_dir / "bucket.csv"
    rows = [row for prefix in ("CAMELYON16/", "CAMELYON17/") for row in list_objects(prefix, urlopen)]
    write_listing(listing, rows)
    for key in METADATA_KEYS:
        download_small(key, meta_dir / "raw" / local_name(key), urlopen)
    return listing
