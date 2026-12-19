import errno
from pathlib import Path

import pytest
from helpers import FakeResp, fake_bucket

from camelyon_mil import bucket, config

PAGE1 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>true</IsTruncated><NextContinuationToken>tok1</NextContinuationToken>
<Contents><Key>CAMELYON16/images/normal_001.tif</Key><Size>100</Size></Contents>
</ListBucketResult>"""
PAGE2 = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>false</IsTruncated>
<Contents><Key>CAMELYON16/images/tumor_001.tif</Key><Size>200</Size></Contents>
</ListBucketResult>"""


def test_list_objects_follows_continuation_token():
    calls = []

    def fake(url, timeout):
        calls.append(url)
        return FakeResp(PAGE2 if "continuation-token=tok1" in url else PAGE1)

    got = list(bucket.list_objects("CAMELYON16/", fake))
    assert got == [("CAMELYON16/images/normal_001.tif", 100), ("CAMELYON16/images/tumor_001.tif", 200)]
    assert len(calls) == 2


def test_object_url_quotes_the_key():
    assert bucket.object_url("CAMELYON16/a b.tif").endswith("/CAMELYON16/a%20b.tif")


def test_local_name_flattens_the_key():
    assert bucket.local_name("CAMELYON16/evaluation/reference.csv") == "CAMELYON16_evaluation_reference.csv"


C16_CHECKSUMS = b"aa *images/test_001.tif\nbb *annotations/test_001.xml\ncc *masks/test_001_mask.tif\n"


def test_fetch_metadata_writes_each_file_from_its_own_key(tmp_path):
    paths = config.project_paths(tmp_path)
    payloads = {k: f"contents of {k}\n".encode() for k in bucket.METADATA_KEYS}
    payloads["CAMELYON16/checksums.md5"] = C16_CHECKSUMS
    assert bucket.fetch_metadata(paths, fake_bucket([], payloads)) == paths.meta / "bucket.csv"
    for key, data in payloads.items():
        name = bucket.local_name(key)
        if key in bucket.SEALED_KEYS:
            assert (paths.sealed / "raw" / name).read_bytes() == data
            assert not (paths.meta / "raw" / name).exists()
        elif key in bucket.CHECKSUM_KEYS:
            assert (paths.sealed / "raw" / name).read_bytes() == data
            assert (paths.meta / "raw" / name).read_text() == bucket.image_checksums(data.decode())
        else:
            assert (paths.meta / "raw" / name).read_bytes() == data
    assert (paths.meta / "raw" / "CAMELYON16_checksums.md5").read_text() == "aa *images/test_001.tif\n"


def test_meta_keeps_only_the_image_keys_of_the_listing(tmp_path):
    paths = config.project_paths(tmp_path)
    keys = ["CAMELYON16/images/test_001.tif", "CAMELYON16/annotations/test_001.xml",
            "CAMELYON16/masks/test_001_mask.tif", "CAMELYON16/evaluation/reference.csv",
            "CAMELYON17/images/patient_000_node_0.tif", "CAMELYON17/annotations/patient_000_node_0.xml"]
    payloads = {k: b"x" for k in bucket.METADATA_KEYS}
    bucket.fetch_metadata(paths, fake_bucket(keys, payloads))
    meta = (paths.meta / "bucket.csv").read_text().splitlines()
    assert meta == ["key,size", "CAMELYON16/images/test_001.tif,1", "CAMELYON17/images/patient_000_node_0.tif,1"]
    full = (paths.sealed / "bucket_full.csv").read_text().splitlines()
    assert [line.split(",")[0] for line in full[1:]] == keys


def test_image_checksums_keeps_only_image_lines():
    assert bucket.image_checksums("aa *images/x.tif\n\nbb  annotations/x.xml\ncc images/y.tif\n") == (
        "aa *images/x.tif\ncc images/y.tif\n")


@pytest.mark.network
def test_the_real_bucket_lists_the_reference_file():
    keys = dict(bucket.list_objects("CAMELYON16/evaluation/"))
    assert keys["CAMELYON16/evaluation/reference.csv"] == 12182


def _failing_write(monkeypatch):
    """Path.write_bytes writes half of the data, then fails like a full disk."""
    real = Path.write_bytes

    def half(self, data):
        real(self, data[:len(data) // 2])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", half)


def test_a_failed_atomic_write_leaves_no_part(tmp_path, monkeypatch):
    _failing_write(monkeypatch)
    with pytest.raises(OSError):
        bucket._write_atomic(tmp_path / "m" / "x_tissue.tif", b"0123456789")
    assert list((tmp_path / "m").iterdir()) == []


def test_a_failed_download_small_leaves_no_part(tmp_path, monkeypatch):
    dest = tmp_path / "m" / "normal_001_tissue.tif"

    class Dropped(FakeResp):
        def read(self):
            raise ConnectionResetError("connection reset by peer")

    with pytest.raises(ConnectionResetError):
        bucket.download_small("CAMELYON16/masks/normal_001_tissue.tif", dest, lambda url, timeout: Dropped(b""))
    _failing_write(monkeypatch)
    with pytest.raises(OSError):
        bucket.download_small("CAMELYON16/masks/normal_001_tissue.tif", dest,
                              lambda url, timeout: FakeResp(b"0123456789"))
    assert list(dest.parent.iterdir()) == []
