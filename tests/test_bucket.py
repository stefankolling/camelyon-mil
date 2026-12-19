import pytest

from camelyon_mil import bucket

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


class FakeResp:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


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


def test_fetch_metadata_writes_listing_and_raw_files(tmp_path):
    def fake(url, timeout):
        if "list-type=2" in url:
            return FakeResp(PAGE2)
        return FakeResp(b"payload:" + url.encode())

    listing = bucket.fetch_metadata(tmp_path, fake)
    lines = listing.read_text().splitlines()
    assert lines[0] == "key,size"
    assert len(lines) == 3  # one object per prefix
    for key in bucket.METADATA_KEYS:
        assert (tmp_path / "raw" / bucket.local_name(key)).read_bytes().startswith(b"payload:")


@pytest.mark.network
def test_the_real_bucket_lists_the_reference_file():
    keys = dict(bucket.list_objects("CAMELYON16/evaluation/"))
    assert keys["CAMELYON16/evaluation/reference.csv"] == 12182
