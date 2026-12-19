"""Parallel ranged downloads with MD5 verification, and a prefetching iterator."""
from __future__ import annotations

import hashlib
import threading
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


class ChecksumError(RuntimeError):
    pass


class DownloadCancelled(RuntimeError):
    pass


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _content_length(url: str, timeout: float) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def _fetch_range(url: str, part: Path, start: int, end: int, timeout: float, retries: int, chunk: int,
                 stops: tuple[threading.Event, ...]) -> None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "r+b") as f:
                f.seek(start)
                got = 0
                while block := r.read(chunk):
                    if any(e.is_set() for e in stops):
                        raise DownloadCancelled(f"{part.name}: cancelled")
                    f.write(block)
                    got += len(block)
            if got != end - start + 1:
                raise OSError(f"short read: {got} of {end - start + 1} bytes")
            return
        except OSError:
            if attempt == retries - 1:
                raise


def download(url: str, dest: Path, *, expected_md5: str | None = None, n_streams: int = 8,
             timeout: float = 300, retries: int = 3, chunk: int = 1 << 20,
             cancel: threading.Event | None = None) -> Path:
    if dest.exists() and (expected_md5 is None or md5_file(dest) == expected_md5):
        return dest
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled(dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _content_length(url, timeout)
    part = dest.with_name(dest.name + ".part")
    with open(part, "wb") as f:
        f.truncate(size)
    step = max(1, -(-size // n_streams))
    ranges = [(a, min(size, a + step) - 1) for a in range(0, size, step)]
    failed = threading.Event()                     # stops sibling ranges when one fails
    stops = (failed,) if cancel is None else (failed, cancel)
    try:
        with ThreadPoolExecutor(max_workers=n_streams) as ex:
            futures = [ex.submit(_fetch_range, url, part, a, b, timeout, retries, chunk, stops) for a, b in ranges]
            try:
                for fut in futures:
                    fut.result()
            except BaseException:
                failed.set()
                raise
        if expected_md5 is not None and (got := md5_file(part)) != expected_md5:
            raise ChecksumError(f"{dest.name}: md5 {got} != {expected_md5}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


@dataclass(frozen=True)
class FetchItem:
    url: str
    dest: Path
    md5: str | None


class Prefetcher:
    """Yields (item, path or exception) in input order, with up to n_ahead downloads running.

    Closing or abandoning the iterator cancels running downloads within one chunk.
    """

    def __init__(self, items: Iterable[FetchItem], n_ahead: int = 2,
                 download_fn: Callable[..., Path] = download):
        self.items = list(items)
        self.n_ahead = n_ahead
        self.download_fn = download_fn

    def __iter__(self) -> Iterator[tuple[FetchItem, Path | BaseException]]:
        it = iter(self.items)
        window: deque[tuple[FetchItem, Future]] = deque()
        cancel = threading.Event()
        with ThreadPoolExecutor(max_workers=self.n_ahead) as ex:
            def submit_next() -> None:
                item = next(it, None)
                if item is not None:
                    window.append((item, ex.submit(self.download_fn, item.url, item.dest,
                                                   expected_md5=item.md5, cancel=cancel)))
            try:
                for _ in range(self.n_ahead):
                    submit_next()
                while window:
                    item, fut = window.popleft()
                    try:
                        result: Path | BaseException = fut.result()
                    except Exception as e:  # reported to the caller, which records the failure
                        result = e
                    submit_next()
                    yield item, result
            finally:
                cancel.set()
                for _, fut in window:
                    fut.cancel()
