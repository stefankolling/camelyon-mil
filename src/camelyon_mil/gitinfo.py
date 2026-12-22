"""The git state a report or a stamp records."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def git_head(root: Path) -> str:
    r = _git(root, "rev-parse", "HEAD")
    if r.returncode:
        raise RuntimeError(f"git rev-parse HEAD in {root}: {r.stderr.strip()}")
    return r.stdout.strip()


def tracked_changes(root: Path) -> list[str]:
    """`git status --porcelain` lines for tracked files that differ from HEAD (untracked files are not listed)."""
    r = _git(root, "status", "--porcelain", "--untracked-files=no")
    if r.returncode:
        raise RuntimeError(f"git status in {root}: {r.stderr.strip()}")
    return [line for line in r.stdout.splitlines() if line.strip()]


def is_tracked(root: Path, rel: str) -> bool:
    return _git(root, "ls-files", "--error-unmatch", rel).returncode == 0
