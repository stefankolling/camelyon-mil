"""Synthetic slides for tests."""
import numpy as np
from scipy.ndimage import gaussian_filter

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
