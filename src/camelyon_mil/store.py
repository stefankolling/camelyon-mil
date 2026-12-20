"""One HDF5 file per slide. A file counts as complete only once `complete` is set, which happens last."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np


def tmp_path_for(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serialisable: {type(o)}")


RESERVED_ATTRS = frozenset({"complete", "mpp0", "tile_size0"})   # written by write_slide itself


def _check_slide(coords0: np.ndarray, features: dict[str, np.ndarray], attrs: dict,
                 tiles_jpeg: list[bytes] | None) -> dict[str, np.ndarray]:
    """The file's invariants; returns the features cast to fp16. Raises ValueError before anything is written."""
    if coords0.ndim != 2 or coords0.shape[1] != 2:
        raise ValueError(f"coords0 must be (N, 2), got {coords0.shape}")
    n = len(coords0)
    if clash := RESERVED_ATTRS & set(attrs):
        raise ValueError(f"attrs use reserved keys {sorted(clash)}")
    if tiles_jpeg is not None and len(tiles_jpeg) != n:
        raise ValueError(f"{len(tiles_jpeg)} JPEG tiles for {n} coordinates")
    out = {}
    for name, arr in features.items():
        with np.errstate(over="ignore"):
            a = np.asarray(arr, np.float16)
        if a.ndim not in (2, 3) or a.shape[-2] != n:       # (N, D), or (views, N, D)
            raise ValueError(f"feature {name}: shape {a.shape} does not have {n} tiles on its tile axis")
        if not np.isfinite(a).all():
            raise ValueError(f"feature {name}: {int((~np.isfinite(a)).sum())} non-finite values after the fp16 cast")
        out[name] = a
    return out


def write_slide(path: Path, *, coords0: np.ndarray, tile_size0: float, mpp0: float,
                features: dict[str, np.ndarray], thumbnail: np.ndarray, tissue_mask: np.ndarray, attrs: dict,
                tiles_jpeg: list[bytes] | None = None) -> None:
    """Every feature has one row per coordinate (axis -2), as has tiles_jpeg; features are finite in fp16."""
    coords0 = np.asarray(coords0)
    features = _check_slide(coords0, features, attrs, tiles_jpeg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path_for(path)
    with h5py.File(tmp, "w") as f:
        f.create_dataset("coords0", data=np.asarray(coords0, np.int64))
        f.create_dataset("coords_um", data=(np.asarray(coords0, np.float64) * mpp0).astype(np.float32))
        g = f.create_group("features")
        for name, arr in features.items():
            g.create_dataset(name, data=arr, chunks=True, compression="lzf")
        f.create_dataset("thumbnail", data=thumbnail, compression="lzf")
        f.create_dataset("tissue_mask", data=np.asarray(tissue_mask, bool), compression="lzf")
        if tiles_jpeg is not None:
            ds = f.create_dataset("tiles_jpeg", (len(tiles_jpeg),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for i, b in enumerate(tiles_jpeg):
                ds[i] = np.frombuffer(b, np.uint8)
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v, default=_json_default)
        f.attrs["tile_size0"] = float(tile_size0)
        f.attrs["mpp0"] = float(mpp0)
        f.attrs["complete"] = True
    os.replace(tmp, path)


def is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            return bool(f.attrs.get("complete", False))
    except OSError:
        return False


def _decode(v):
    return json.loads(v) if isinstance(v, str) else (v.item() if isinstance(v, np.generic) else v)


def read_attrs(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {k: _decode(v) for k, v in f.attrs.items()}


def read_attr(path: Path, key: str, default=None):
    """One attr, decoded as read_attrs does, or default if the file does not have it."""
    with h5py.File(path, "r") as f:
        return _decode(f.attrs[key]) if key in f.attrs else default


def read_coords(path: Path) -> tuple[np.ndarray, float]:
    with h5py.File(path, "r") as f:
        return f["coords0"][()], float(f.attrs["tile_size0"])


def read_coords_um(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["coords_um"][()]


def read_features(path: Path, name: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["features"][name][()]


def feature_names(path: Path) -> list[str]:
    with h5py.File(path, "r") as f:
        return sorted(f["features"].keys())


def read_tile_jpeg(path: Path, i: int) -> bytes:
    with h5py.File(path, "r") as f:
        return f["tiles_jpeg"][i].tobytes()


def read_mask_and_thumbnail(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        return f["thumbnail"][()], f["tissue_mask"][()]
