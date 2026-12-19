"""Synthetic slides and a fake bucket for tests."""
import urllib.parse

import numpy as np
from scipy.ndimage import gaussian_filter

from camelyon_mil import config

HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])


def synthetic_he(h: int, w: int, seed: int = 0, he: np.ndarray | None = None,
                 max_c: tuple[float, float] = (1.9705, 1.0308)) -> np.ndarray:
    """An H&E-like ellipse on white. Nuclei are pure haematoxylin, stroma is pure eosin, the edges mix.
    Optical density = he @ concentrations (Beer–Lambert, Io = 240), so Macenko can recover `he`."""
    he = HE_REF if he is None else np.asarray(he, float)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2) / (w * 0.35)) ** 2 + ((yy - h / 2) / (h * 0.35)) ** 2 <= 1
    nuclei = np.clip(gaussian_filter((rng.random((h, w)) < 0.01).astype(float), 1.5) / 0.035, 0, 1)
    texture = gaussian_filter(rng.random((h, w)), 3)
    texture = (texture - texture.min()) / (texture.max() - texture.min())
    conc = np.stack([nuclei * max_c[0], (1 - nuclei) * (0.75 + 0.25 * texture) * max_c[1]]) * inside
    rgb = 240.0 * np.exp(-np.einsum("ck,khw->chw", he, conc)) - 1
    rgb[:, ~inside] = 255
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).transpose(1, 2, 0)


class FakeResp:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _page(keys):
    items = "".join(f"<Contents><Key>{k}</Key><Size>{i + 1}</Size></Contents>" for i, k in enumerate(keys))
    return (b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            b"<IsTruncated>false</IsTruncated>" + items.encode() + b"</ListBucketResult>")


def fake_bucket(keys, payloads):
    """An opener for a whole fake bucket: the listing of `keys`, and each metadata key's own payload."""
    def fake(url, timeout):
        if "list-type=2" in url:
            prefix = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["prefix"][0]
            return FakeResp(_page([k for k in keys if k.startswith(prefix)]))
        return FakeResp(payloads[urllib.parse.unquote(url.removeprefix(config.BUCKET_URL))])
    return fake
