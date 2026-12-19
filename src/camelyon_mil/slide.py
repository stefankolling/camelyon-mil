"""Uniform access to a whole-slide image: real files through OpenSlide, arrays in tests."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


class SlideReader(Protocol):
    mpp0: float                 # µm per level-0 pixel, horizontally
    mpp0_y: float               # and vertically
    level_downsamples: Sequence[float]
    level_dimensions: Sequence[tuple[int, int]]

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray: ...

    def metadata(self) -> dict[str, str]: ...


def level_mpp(reader: SlideReader, level: int) -> float:
    return reader.mpp0 * reader.level_downsamples[level]


def pick_level(reader: SlideReader, target_mpp: float, tolerance: float = 1.05) -> int:
    """The coarsest level that is at least as fine as target_mpp (with 5% slack), so we only downsample."""
    ok = [i for i in range(len(reader.level_downsamples)) if level_mpp(reader, i) <= target_mpp * tolerance]
    return max(ok) if ok else 0


class OpenSlideReader:
    _META_KEYS = {"vendor": "openslide.vendor", "manufacturer": "philips.DICOM_MANUFACTURER",
                  "mpp_x": "openslide.mpp-x", "mpp_y": "openslide.mpp-y"}
    _META_PREFIXES = ("philips.DICOM_", "tiff.")   # scanner details for the hospital mapping (plan 2)

    def __init__(self, path: Path):
        import openslide

        self._s = openslide.OpenSlide(str(path))
        try:
            props = self._s.properties
            mpp_x, mpp_y = props.get(openslide.PROPERTY_NAME_MPP_X), props.get(openslide.PROPERTY_NAME_MPP_Y)
            if mpp_x is None or mpp_y is None:
                raise ValueError(f"{Path(path).name}: no µm/px in the slide metadata")
            self.mpp0, self.mpp0_y = float(mpp_x), float(mpp_y)
            self.level_downsamples = tuple(float(d) for d in self._s.level_downsamples)
            self.level_dimensions = tuple(tuple(d) for d in self._s.level_dimensions)
        except Exception:
            self._s.close()                   # a refused slide does not keep its file handle
            raise

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray:
        rgba = self._s.read_region((int(x0), int(y0)), level, (int(w), int(h)))
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.split()[3])
        return np.asarray(white)

    def metadata(self) -> dict[str, str]:
        props = self._s.properties
        out = {k: props.get(v, "") for k, v in self._META_KEYS.items()}
        out["manufacturer"] = out["manufacturer"] or props.get("tiff.Make", "")
        out.update({k: str(v)[:200] for k, v in props.items() if k.startswith(self._META_PREFIXES)})
        return out

    def close(self) -> None:
        self._s.close()


def open_slide(path: Path | str) -> OpenSlideReader:
    return OpenSlideReader(Path(path))


class ArrayReader:
    """An in-memory pyramid with 2× steps, for tests."""

    def __init__(self, image: np.ndarray, mpp0: float, n_levels: int = 4, meta: dict[str, str] | None = None,
                 mpp0_y: float | None = None):
        self.mpp0 = mpp0
        self.mpp0_y = mpp0 if mpp0_y is None else mpp0_y
        self._levels = [np.ascontiguousarray(image)]
        for _ in range(1, n_levels):
            prev = self._levels[-1]
            h, w = prev.shape[:2]
            self._levels.append(np.asarray(Image.fromarray(prev).resize((max(1, w // 2), max(1, h // 2)),
                                                                       Image.BOX)))
        self.level_dimensions = tuple((a.shape[1], a.shape[0]) for a in self._levels)
        self.level_downsamples = tuple(self.level_dimensions[0][0] / d[0] for d in self.level_dimensions)
        self._meta = meta or {"vendor": "array", "manufacturer": "test", "mpp_x": str(mpp0),
                                "mpp_y": str(self.mpp0_y)}

    def read_region(self, x0: int, y0: int, level: int, w: int, h: int) -> np.ndarray:
        ds = self.level_downsamples[level]
        arr = self._levels[level]
        out = np.full((h, w, 3), 255, np.uint8)
        x, y = int(np.floor(x0 / ds)), int(np.floor(y0 / ds))
        xs, ys = max(x, 0), max(y, 0)
        xe, ye = min(x + w, arr.shape[1]), min(y + h, arr.shape[0])
        if xe > xs and ye > ys:
            out[ys - y:ye - y, xs - x:xe - x] = arr[ys:ye, xs:xe]
        return out

    def metadata(self) -> dict[str, str]:
        return dict(self._meta)
