"""Parallel ranged downloads that ride out network outages, with MD5 verification, and a prefetching iterator.

Network policy (NetPolicy; the defaults are in config.py):
- Every connect and every read has a socket timeout of NET_TIMEOUT_S (60 s).
- A transient error is retried: a DNS failure, a refused, reset or timed-out connection, a TLS error,
  a short read, HTTP 5xx, 408 or 429. The wait before attempt n+1 is min(cap, base · 2^n) s, so
  2, 4, 8, 16, 32, 60, 60, ... s. A range resumes at the byte where it stopped, and every block received
  resets both the wait and the outage timer.
- After NET_MAX_OUTAGE_S (30 min) of errors without a single byte, NetworkUnavailable is raised. The runner
  then stops the whole run, and the same command resumes it: nothing is lost.
- Everything else fails at once, without a retry: HTTP 4xx, a server that ignores the Range header,
  a missing Content-Length, a Content-Range whose total is not the size the HEAD gave (the object was replaced),
  and errors on the local `.part` file (LocalFileError, e.g. a full disk).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import hashlib
import http.client
import logging
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .config import NET_BACKOFF_BASE_S, NET_BACKOFF_CAP_S, NET_MAX_OUTAGE_S, NET_TIMEOUT_S

log = logging.getLogger(__name__)

# Replaceable in tests: a fake clock whose sleep advances it, and a fake opener.
_clock: Callable[[], float] = time.monotonic
_sleep: Callable[[float], None] = time.sleep
_urlopen = urllib.request.urlopen

_WAIT_SLICE_S = 0.25          # a cancel is seen within this long during a backoff wait


class ChecksumError(RuntimeError):
    pass


class DownloadCancelled(RuntimeError):
    pass


class NetworkUnavailable(ConnectionError):
    """No byte arrived for NetPolicy.max_outage_s: the network is down, not the slide."""


class ShortRead(ConnectionError):
    """The connection closed before the requested range was complete (transient: the range resumes)."""


class BadResponse(RuntimeError):
    """The server answered, but not with what was asked for (not retried)."""


class LocalFileError(RuntimeError):
    """Opening or writing the local `.part` file failed, e.g. a full disk (not retried)."""


@dataclass(frozen=True)
class NetPolicy:
    timeout_s: float = NET_TIMEOUT_S
    max_outage_s: float = NET_MAX_OUTAGE_S
    backoff_base_s: float = NET_BACKOFF_BASE_S
    backoff_cap_s: float = NET_BACKOFF_CAP_S

    def backoff(self, n: int) -> float:
        """The wait after the n-th consecutive failure (n = 0, 1, ...)."""
        return min(self.backoff_cap_s, self.backoff_base_s * 2 ** n)


# "Network is down / unreachable" mid-read arrives as a plain OSError, not a ConnectionError. Local file errors
# never reach _is_transient as OSError: _fetch_range re-raises them as LocalFileError first.
_NET_ERRNOS = frozenset({errno.ENETDOWN, errno.ENETUNREACH, errno.ENETRESET, errno.EHOSTDOWN, errno.EHOSTUNREACH})


def _is_transient(e: BaseException) -> bool:
    if isinstance(e, urllib.error.HTTPError):          # before URLError: HTTPError is a subclass
        return e.code >= 500 or e.code in (408, 429)
    if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError, socket.gaierror, ssl.SSLError,
                      http.client.HTTPException)):
        return True
    return type(e) is OSError and e.errno in _NET_ERRNOS


def _stopped(stops: tuple[threading.Event, ...]) -> bool:
    return any(e.is_set() for e in stops)


def _wait(stops: tuple[threading.Event, ...], s: float) -> None:
    """Sleep s seconds in slices of at most 0.25 s; raise DownloadCancelled as soon as a stop is set."""
    end = _clock() + s
    while True:
        if _stopped(stops):
            raise DownloadCancelled("cancelled during a backoff wait")
        left = end - _clock()
        if left <= 0:
            return
        _sleep(min(_WAIT_SLICE_S, left))


class _Outage:
    """Backoff and outage budget for one retry loop. Generic: any loop that can tell progress from failure."""

    def __init__(self, policy: NetPolicy, stops: tuple[threading.Event, ...], what: str):
        self.policy, self.stops, self.what = policy, stops, what
        self.start: float | None = None
        self.n = 0

    def failed(self, e: BaseException) -> None:
        """Wait before the next attempt, or raise NetworkUnavailable once the outage is over budget."""
        now = _clock()
        if self.start is None:
            self.start, self.n = now, 0
            log.warning("%s: network error (%r); retrying for up to %.0f min", self.what, e,
                        self.policy.max_outage_s / 60)
        if now - self.start >= self.policy.max_outage_s:
            raise NetworkUnavailable(f"{self.what}: no data for {now - self.start:.0f} s ({e!r})") from e
        _wait(self.stops, self.policy.backoff(self.n))
        self.n += 1

    def progress(self) -> None:
        if self.start is not None:
            log.info("%s: network back after %.0f s", self.what, _clock() - self.start)
            self.start, self.n = None, 0


def _close_http_error(e: BaseException) -> None:
    if isinstance(e, urllib.error.HTTPError):
        e.close()                                      # it holds the open response


@contextlib.contextmanager
def _local(part: Path, what: str):
    """Local file errors are never transient: re-raise them as LocalFileError, so ENOSPC is not retried."""
    try:
        yield
    except OSError as e:
        raise LocalFileError(f"{part.name}: {what}: {e}") from e


def _write_at(fd: int, offset: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offset)
        view, offset = view[n:], offset + n


_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")


def _check_partial(r, pos: int, size: int | None = None) -> None:
    """A 206 whose Content-Range starts at pos and, when `size` is known (the HEAD's), gives it as the total: a
    total "*" (unknown) passes. Without an ETag to send in If-Match, the total is what shows that the object was
    replaced since the HEAD."""
    if r.status != 206:
        raise BadResponse(f"asked for bytes from {pos}, got HTTP {r.status} instead of 206")
    m = _CONTENT_RANGE.fullmatch(r.headers.get("Content-Range", "").strip())
    if m is None or int(m.group(1)) != pos:
        raise BadResponse(f"asked for bytes from {pos}, got Content-Range {r.headers.get('Content-Range')!r}")
    if size is not None and m.group(3) != "*" and int(m.group(3)) != size:
        raise BadResponse(f"asked for bytes from {pos} of {size}, got Content-Range "
                          f"{r.headers.get('Content-Range')!r}: the object changed after the HEAD")


def _head(url: str, policy: NetPolicy, stops: tuple[threading.Event, ...]) -> tuple[int, str | None]:
    """Size and ETag of url, retried under the same policy as the ranges."""
    outage = _Outage(policy, stops, f"HEAD {url.rsplit('/', 1)[-1]}")
    while True:
        if _stopped(stops):
            raise DownloadCancelled(f"HEAD {url}: cancelled")
        try:
            with _urlopen(urllib.request.Request(url, method="HEAD"), timeout=policy.timeout_s) as r:
                length, etag = r.headers.get("Content-Length"), r.headers.get("ETag")
            break
        except Exception as e:
            _close_http_error(e)
            if not _is_transient(e):
                raise
            outage.failed(e)
    outage.progress()
    if length is None:
        raise BadResponse(f"HEAD {url}: no Content-Length")
    return int(length), etag


def _fetch_range(url: str, part: Path, start: int, end: int, policy: NetPolicy, chunk: int,
                 stops: tuple[threading.Event, ...], headers: dict[str, str] | None = None,
                 size: int | None = None) -> None:
    """Write bytes start..end (inclusive) of url into the existing file `part`, at their own offsets.

    Resumes after transient errors at the first byte not yet written (see the module docstring).
    `headers` go into every request (e.g. If-Match). `size`, the object's size from the HEAD, must be the total of
    every Content-Range (_check_partial). Checks `stops` before every attempt and every block."""
    pos = start
    outage = _Outage(policy, stops, f"{part.name} bytes {start}-{end}")
    while pos <= end:
        if _stopped(stops):
            raise DownloadCancelled(f"{part.name}: cancelled")
        try:
            req = urllib.request.Request(url, headers={**(headers or {}), "Range": f"bytes={pos}-{end}"})
            with _urlopen(req, timeout=policy.timeout_s) as r:
                _check_partial(r, pos, size)
                with _local(part, "open"):
                    fd = os.open(part, os.O_WRONLY)
                try:
                    while pos <= end and (block := r.read(min(chunk, end - pos + 1))):
                        if _stopped(stops):
                            raise DownloadCancelled(f"{part.name}: cancelled")
                        with _local(part, "write"):
                            _write_at(fd, pos, block)
                        pos += len(block)
                        outage.progress()
                finally:
                    with _local(part, "close"):
                        os.close(fd)
            if pos <= end:
                raise ShortRead(f"{part.name}: connection closed at byte {pos} of {start}-{end}")
        except Exception as e:
            _close_http_error(e)
            if not _is_transient(e):
                raise
            outage.failed(e)


def download(url: str, dest: Path, *, expected_md5: str | None = None, expected_size: int | None = None,
             n_streams: int = 8, chunk: int = 1 << 20, cancel: threading.Event | None = None,
             policy: NetPolicy | None = None) -> Path:
    """Download url to dest in n_streams parallel ranges, then check the MD5 (case-insensitive).

    expected_size (the manifest's size) must equal the server's Content-Length; a mismatch raises ValueError
    before any byte is fetched (not retried: the object is not the one the manifest names).

    Retry policy: see the module docstring; `policy` defaults to NetPolicy() from config.py. A range that fails
    for good stops its siblings, whatever its position. An outage of more than policy.max_outage_s raises
    NetworkUnavailable. The MD5 stays the end-to-end check, including on ranges resumed after an error.

    Stop latency after `cancel` is set (or a sibling fails): one block, or 0.25 s during a backoff wait. In the
    worst case a read blocked on a stalled socket waits for its timeout (about 60 s), and a DNS lookup, which
    cannot be interrupted, for the resolver's own timeout (about 30 s on macOS). Leaves no `.part` behind."""
    policy = policy or NetPolicy()
    want = None if expected_md5 is None else expected_md5.lower()
    if dest.exists() and (want is None or md5_file(dest) == want):
        return dest
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled(dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    failed = threading.Event()                     # stops sibling ranges when one fails
    stops = (failed,) if cancel is None else (failed, cancel)
    size, _ = _head(url, policy, stops)
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{dest.name}: the server has {size} bytes, the manifest {expected_size}")
    part = dest.with_name(dest.name + ".part")
    step = max(1, -(-size // n_streams))
    ranges = [(a, min(size, a + step) - 1) for a in range(0, size, step)]
    try:
        with open(part, "wb") as f:
            f.truncate(size)
        with ThreadPoolExecutor(max_workers=n_streams) as ex:
            futures = [ex.submit(_fetch_range, url, part, a, b, policy, chunk, stops, size=size) for a, b in ranges]
            try:
                done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_EXCEPTION)
            except BaseException:                  # e.g. Ctrl-C in the waiting thread
                failed.set()
                raise
            errors = [e for fut in futures if fut in done and (e := fut.exception()) is not None]
            if errors:
                failed.set()                       # the executor then waits for the siblings to stop
                raise errors[0]
        if want is not None and (got := md5_file(part)) != want:
            raise ChecksumError(f"{dest.name}: md5 {got} != {want}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class FetchItem:
    url: str
    dest: Path
    md5: str | None
    size: int | None = None       # bytes, from the manifest: passed on as expected_size
    options: Mapping[str, object] = field(default_factory=dict, hash=False)   # more keywords for the download_fn


class Prefetcher:
    """Yields (item, path or exception) in input order, with up to n_ahead downloads running.

    Closing or abandoning the iterator cancels running downloads (see download() for the latency)."""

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
                    window.append((item, ex.submit(self.download_fn, item.url, item.dest, expected_md5=item.md5,
                                                   expected_size=item.size, cancel=cancel, **item.options)))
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
