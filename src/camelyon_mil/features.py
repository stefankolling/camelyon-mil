"""The feature files a consumer reads (spec §4.5, *Reading the features*).

Every consumer of the feature files (the data checks, mil, adapt, explain) reads them through feature_files: the
files directly in data/features/<set>/, each complete and made with config.MASK_METHOD. data/features/superseded/
holds the files of earlier tissue masks and is never read. A file that breaks the rule is an error, not skipped: a
run that mixed two masks, or read a half-written file, would be wrong without a sign."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .config import MASK_METHOD, Paths
from .store import is_complete, read_attr


class FeatureSetError(RuntimeError):
    """data/features/<set>/ is not a set a consumer may read; the message names every offending file."""


def feature_files(paths: Paths, dataset: str, ids: Iterable[str] | None = None) -> dict[str, Path]:
    """slide_id → data/features/<dataset>/<slide_id>.h5, sorted by slide_id.

    Raises FeatureSetError if any file there is incomplete or was made with a tissue mask other than
    config.MASK_METHOD (every file is checked, also with ids), or, with ids, if one of those slides has no file. With
    ids the result holds exactly those slides."""
    folder = paths.features / dataset
    files = {p.stem: p for p in sorted(folder.glob("*.h5"))}     # not recursive: superseded/ and smoke/ stay out
    problems = []
    for p in files.values():
        if not is_complete(p):
            problems.append(f"{p.name}: incomplete")
        elif (method := read_attr(p, "mask_method")) != MASK_METHOD:
            problems.append(f"{p.name}: tissue mask {method or 'not recorded'}, not {MASK_METHOD}")
    if ids is not None:
        want = sorted(set(ids))
        problems += [f"{sid}.h5: missing" for sid in want if sid not in files]
        files = {sid: files[sid] for sid in want if sid in files}
    if problems:
        raise FeatureSetError(f"{folder}: " + "; ".join(problems))
    return files
