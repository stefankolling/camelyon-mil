"""Time stamps by OpenTimestamps (spec decision 7, §5 *Protocol*).

`cm stamp <name> <file>...` writes stamps/<name>/MANIFEST.txt, the SHA-256 of each file and the git commit, then
`ots stamp` sends that file's SHA-256 (only that) to the public OpenTimestamps calendars and saves their proof as
MANIFEST.txt.ots. Within hours the calendars anchor it in a Bitcoin block; `cm stamp-upgrade <name>` then fetches
the complete proof. Anyone can check that the files existed, unchanged, at that time: recompute the hashes (`cm
stamp-verify <name>`) and verify the proof (`ots verify`, or opentimestamps.org). The git commit in the manifest
fixes the whole code tree, since a commit's hash covers every tracked file. A stamp is never overwritten."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .gitinfo import git_head, is_tracked, tracked_changes

STAMPS = "stamps"
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")


class StampError(RuntimeError):
    """The stamp cannot be made, or does not match its files."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ots_command() -> list[str]:
    exe = Path(sys.executable).with_name("ots")
    return [str(exe)] if exe.exists() else ["ots"]


def _stamp_dir(root: Path, name: str) -> Path:
    if not _NAME.fullmatch(name):
        raise StampError(f"stamp name {name!r}: lower-case letters, digits and hyphens only")
    return root / STAMPS / name


def _relative(root: Path, f: Path | str) -> str:
    p = Path(f)
    p = (p if p.is_absolute() else root / p).resolve()
    try:
        rel = p.relative_to(root.resolve())
    except ValueError:
        raise StampError(f"{f} is outside the repository {root}") from None
    if not p.is_file():
        raise StampError(f"{rel} is not a file")
    return rel.as_posix()


def parse_manifest(text: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    header, entries = {}, []
    for line in text.splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition(": ")
            header[key] = value
        elif line.strip():
            hexd, rel = line.split("  ", 1)
            entries.append((hexd, rel))
    return header, entries


def create(root: Path, name: str, files: list[Path | str], *, run_ots: bool = True,
           runner: Callable[..., subprocess.CompletedProcess] = subprocess.run, now: datetime | None = None) -> Path:
    d = _stamp_dir(root, name)
    if d.exists():
        raise StampError(f"{d} exists: a stamp is never overwritten")
    if changes := tracked_changes(root):
        raise StampError("uncommitted changes to tracked files; commit first, so the git commit describes the code:\n"
                         + "\n".join(changes))
    rels = [_relative(root, f) for f in files]
    if len(set(rels)) != len(rels):
        raise StampError("a file is listed twice")
    if bad := [r for r in rels if "\n" in r or "\r" in r]:
        raise StampError(f"a path with a newline cannot be written to a manifest: {bad[0]!r}")
    untracked = [r for r in rels if not is_tracked(root, r)]
    when = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"# stamp: {name}", f"# created: {when}", f"# git commit: {git_head(root)}",
             "# format: the SHA-256 of each file, two spaces, its path from the repository root"]
    lines += [f"# not in git: {r}" for r in untracked]
    lines += [f"{digest(root / r)}  {r}" for r in rels]
    d.mkdir(parents=True)
    manifest = d / "MANIFEST.txt"
    manifest.write_text("\n".join(lines) + "\n")
    if run_ots:
        cmd = [*ots_command(), "stamp", str(manifest)]
        hint = f"the manifest stays: run `{' '.join(cmd)}` again by hand"
        try:
            runner(cmd, check=True)
        except (subprocess.CalledProcessError, OSError) as e:
            first = (str(e).splitlines() or [type(e).__name__])[0]
            raise StampError(f"ots stamp {manifest} failed ({first}); {hint}") from e
        if not manifest.with_name(manifest.name + ".ots").exists():
            raise StampError(f"ots wrote no proof next to {manifest}; {hint}")
    return manifest


def verify(root: Path, name: str) -> list[str]:
    manifest = _stamp_dir(root, name) / "MANIFEST.txt"
    if not manifest.exists():
        raise StampError(f"no stamp {name}")
    problems = []
    root_resolved = root.resolve()
    for hexd, rel in parse_manifest(manifest.read_text())[1]:
        p = (root / rel).resolve()
        if not p.is_relative_to(root_resolved):
            problems.append(f"{rel}: outside the repository")
        elif not p.is_file():
            problems.append(f"{rel}: missing")
        elif digest(p) != hexd:
            problems.append(f"{rel}: changed since the stamp")
    return problems


def _ots_file(root: Path, name: str) -> Path:
    ots = _stamp_dir(root, name) / "MANIFEST.txt.ots"
    if not ots.exists():
        raise StampError(f"{ots} does not exist: the stamp was made without OpenTimestamps")
    return ots


def _run_ots(what: str, cmd: list[str], runner: Callable[..., subprocess.CompletedProcess],
             **kwargs) -> subprocess.CompletedProcess:
    try:
        return runner(cmd, **kwargs)
    except OSError as e:                      # e.g. `ots` is not installed: one line, not a traceback
        raise StampError(f"ots {what} failed ({(str(e).splitlines() or [type(e).__name__])[0]}); is `ots` installed "
                         "(`uv sync`)?") from e


def upgrade(root: Path, name: str, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    return _run_ots("upgrade", [*ots_command(), "upgrade", str(_ots_file(root, name))], runner).returncode


def info(root: Path, name: str, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    r = _run_ots("info", [*ots_command(), "info", str(_ots_file(root, name))], runner, capture_output=True, text=True)
    return r.stdout or r.stderr
