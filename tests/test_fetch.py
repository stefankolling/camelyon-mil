import errno
import hashlib
import http.server
import logging
import os
import socket
import threading
import time
import urllib.error
from types import SimpleNamespace

import pytest

from camelyon_mil import fetch


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves `payload` with Range support. `st` holds the test's knobs and what the server saw."""
    payload = b""
    st: SimpleNamespace

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        st = self.st
        with st.lock:
            st.heads += 1
            n = st.heads
        if n <= st.fail_heads:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        st = self.st
        rng = self.headers.get("Range")
        with st.lock:
            st.ranges.append(rng)
            st.gets += 1
            n = st.gets
            st.active += 1
        try:
            self._get(st, rng, n)
        finally:
            with st.lock:
                st.active -= 1

    def _get(self, st, rng, n):
        if n <= st.fail_gets:
            self.send_error(503)
            return
        a, b = (int(v) for v in rng.removeprefix("bytes=").split("-"))
        if st.not_found(a, b):
            self.send_error(404)
            return
        if st.ignore_range:
            data = self.payload
            self.send_response(200)
        else:
            data = self.payload[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.payload)}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if n <= st.truncate_gets:
            data = data[:len(data) // 2]           # then the connection closes: a dropped link
        try:
            for i in range(0, len(data), st.write_chunk):
                if st.slow_s:
                    time.sleep(st.slow_s)
                self.wfile.write(data[i:i + st.write_chunk])
                with st.lock:
                    st.served += len(data[i:i + st.write_chunk])
        except (BrokenPipeError, ConnectionResetError):
            pass                                   # the client stopped reading


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 64       # the default backlog of 5 resets some of 8 simultaneous connects


@pytest.fixture
def server():
    payload = os.urandom(3_000_017)
    st = SimpleNamespace(lock=threading.Lock(), heads=0, gets=0, ranges=[], served=0, active=0,
                         fail_heads=0, fail_gets=0, truncate_gets=0, ignore_range=False,
                         not_found=lambda a, b: False, slow_s=0.0, write_chunk=1 << 16)
    handler = type("H", (RangeHandler,), {"payload": payload, "st": st})
    srv = _Server(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{srv.server_port}/slide.tif", payload=payload, st=st,
                          md5=hashlib.md5(payload).hexdigest())
    deadline = time.monotonic() + 5
    while st.active and time.monotonic() < deadline:   # let slow handlers notice the closed connection
        time.sleep(0.01)
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def fake_time(monkeypatch):
    """A fake clock: _sleep advances _clock. `waits` records each backoff wait as requested."""
    lock = threading.Lock()
    t = SimpleNamespace(now=0.0, waits=[])

    def clock():
        with lock:
            return t.now

    def sleep(s):
        with lock:
            t.now += s

    def advance(s):
        sleep(s)

    real_wait = fetch._wait

    def wait(stops, s):
        t.waits.append(s)
        real_wait(stops, s)

    t.advance = advance
    monkeypatch.setattr(fetch, "_clock", clock)
    monkeypatch.setattr(fetch, "_sleep", sleep)
    monkeypatch.setattr(fetch, "_wait", wait)
    return t


def _failing_gets(monkeypatch, n_failures, advance=None, exc=None):
    """Wrap the opener: the next n_failures range requests fail with a DNS error (gaierror 8)."""
    real = fetch._urlopen
    left = [n_failures]

    def opener(req, timeout):
        if req.get_method() == "GET" and left[0] > 0:
            left[0] -= 1
            if advance:
                advance()
            raise exc or urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided, or not known"))
        return real(req, timeout=timeout)

    monkeypatch.setattr(fetch, "_urlopen", opener)
    return left


def test_download_reassembles_parallel_ranges(server, tmp_path):
    out = fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=7)
    assert out.read_bytes() == server.payload
    assert not (tmp_path / "s.tif.part").exists()


def test_download_rejects_a_bad_checksum_and_leaves_nothing(server, tmp_path):
    with pytest.raises(fetch.ChecksumError):
        fetch.download(server.url, tmp_path / "s.tif", expected_md5="0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_the_md5_compare_ignores_case(server, tmp_path):
    out = fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5.upper(), n_streams=2)
    assert out.read_bytes() == server.payload
    assert fetch.download("http://invalid.invalid/s.tif", out, expected_md5=server.md5.upper()) == out


def test_download_skips_an_existing_good_file(tmp_path):
    f = tmp_path / "s.tif"
    f.write_bytes(b"abc")
    assert fetch.download("http://invalid.invalid/s.tif", f, expected_md5=hashlib.md5(b"abc").hexdigest()) == f


def test_a_dns_outage_is_ridden_out_with_doubling_waits_up_to_the_cap(server, tmp_path, fake_time, monkeypatch,
                                                                      caplog):
    left = _failing_gets(monkeypatch, 5)
    policy = fetch.NetPolicy(backoff_base_s=1, backoff_cap_s=4)
    with caplog.at_level(logging.INFO, logger="camelyon_mil.fetch"):
        out = fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=1, policy=policy)
    assert left == [0]
    assert fetch.md5_file(out) == server.md5
    assert fake_time.waits == [1, 2, 4, 4, 4]
    levels = [r.levelno for r in caplog.records]
    assert levels == [logging.WARNING, logging.INFO]           # one line at the start, one at recovery
    assert "network back" in caplog.records[-1].getMessage()


def test_a_failing_head_is_retried(server, tmp_path, fake_time):
    server.st.fail_heads = 2
    fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=1)
    assert server.st.heads == 3 and fake_time.waits == [2, 4]


def test_a_503_on_a_range_is_retried(server, tmp_path, fake_time):
    server.st.fail_gets = 2
    fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=1)
    assert server.st.gets == 3 and fake_time.waits == [2, 4]
    assert len(set(server.st.ranges)) == 1                 # nothing arrived, so the retries ask for the same bytes


def test_a_dropped_connection_resumes_at_its_offset(server, tmp_path, fake_time):
    server.st.truncate_gets = 2                    # two drops, each after some progress
    fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=1)
    starts = [int(r.removeprefix("bytes=").split("-")[0]) for r in server.st.ranges]
    assert len(starts) == 3 and starts[0] == 0 < starts[1] < starts[2]
    assert fake_time.waits == [2, 2]               # the bytes received reset the backoff


def test_an_outage_past_the_budget_raises_network_unavailable_and_leaves_nothing(server, tmp_path, fake_time,
                                                                                 monkeypatch):
    _failing_gets(monkeypatch, 10**9, advance=lambda: fake_time.advance(30))   # every DNS lookup takes 30 s
    with pytest.raises(fetch.NetworkUnavailable) as e:
        fetch.download(server.url, tmp_path / "s.tif", expected_md5=server.md5, n_streams=1)
    assert isinstance(e.value.__cause__, urllib.error.URLError)
    assert fetch.NET_MAX_OUTAGE_S <= fake_time.now < fetch.NET_MAX_OUTAGE_S + 60 + 30
    assert list(tmp_path.iterdir()) == []


def test_a_cancel_during_a_backoff_wait_stops_within_a_second(server, tmp_path, monkeypatch):
    _failing_gets(monkeypatch, 10**9)               # real time: the first wait is 2 s
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(fetch.DownloadCancelled):
        fetch.download(server.url, tmp_path / "s.tif", n_streams=1, cancel=cancel)
    assert time.monotonic() - t0 < 1
    assert list(tmp_path.iterdir()) == []


def test_404_is_not_retried(server, tmp_path, fake_time):
    server.st.not_found = lambda a, b: True
    with pytest.raises(urllib.error.HTTPError) as e:
        fetch.download(server.url, tmp_path / "s.tif", n_streams=1)
    assert e.value.code == 404 and server.st.gets == 1 and fake_time.waits == []
    assert list(tmp_path.iterdir()) == []


def test_a_200_answer_to_a_range_is_refused(server, tmp_path, fake_time):
    server.st.ignore_range = True
    with pytest.raises(fetch.BadResponse):
        fetch.download(server.url, tmp_path / "s.tif", n_streams=2)
    assert fake_time.waits == []
    assert list(tmp_path.iterdir()) == []


def test_a_failed_range_stops_its_slow_siblings(server, tmp_path):
    size = len(server.payload)
    server.st.not_found = lambda a, b: b == size - 1       # the LAST range fails; the others are slow
    server.st.slow_s = 0.05
    t0 = time.monotonic()
    with pytest.raises(urllib.error.HTTPError):
        fetch.download(server.url, tmp_path / "s.tif", n_streams=4, chunk=1 << 14)
    assert time.monotonic() - t0 < 1.5                      # serving the three slow ranges takes 0.6 s each
    assert server.st.served < size // 2
    assert list(tmp_path.iterdir()) == []


def test_a_full_disk_is_not_retried(server, tmp_path, fake_time, monkeypatch):
    def full(fd, offset, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(fetch, "_write_at", full)
    with pytest.raises(fetch.LocalFileError) as e:
        fetch.download(server.url, tmp_path / "s.tif", n_streams=1)
    assert isinstance(e.value, RuntimeError) and e.value.__cause__.errno == errno.ENOSPC
    assert server.st.gets == 1 and fake_time.waits == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("exc, transient", [
    (urllib.error.HTTPError("u", 503, "x", None, None), True),
    (urllib.error.HTTPError("u", 429, "x", None, None), True),
    (urllib.error.HTTPError("u", 408, "x", None, None), True),
    (urllib.error.HTTPError("u", 404, "x", None, None), False),
    (urllib.error.HTTPError("u", 403, "x", None, None), False),
    (urllib.error.URLError(socket.gaierror(8, "dns")), True),
    (TimeoutError(), True),
    (ConnectionResetError(), True),
    (fetch.ShortRead(), True),
    (OSError(errno.ENETDOWN, "Network is down"), True),
    (OSError(errno.ENOSPC, "No space left on device"), False),
    (fetch.LocalFileError(), False),
    (fetch.BadResponse(), False),
    (fetch.DownloadCancelled(), False),
])
def test_is_transient(exc, transient):
    assert fetch._is_transient(exc) is transient


def test_the_policy_backoff_doubles_up_to_the_cap():
    p = fetch.NetPolicy()
    assert (p.timeout_s, p.max_outage_s) == (60, 1800)
    assert [p.backoff(n) for n in range(7)] == [2, 4, 8, 16, 32, 60, 60]


def test_prefetcher_keeps_order_reports_errors_and_limits_concurrency(tmp_path):
    lock, active, peak = threading.Lock(), [0], [0]

    def fake(url, dest, expected_md5=None, cancel=None):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        if url == "u3":
            raise OSError("boom")
        return dest

    items = [fetch.FetchItem(f"u{i}", tmp_path / f"{i}.tif", None) for i in range(6)]
    out = list(fetch.Prefetcher(items, n_ahead=2, download_fn=fake))
    assert [item.url for item, _ in out] == [f"u{i}" for i in range(6)]
    assert isinstance(out[3][1], OSError)
    assert out[0][1] == tmp_path / "0.tif"
    assert peak[0] == 2


def test_download_stops_on_cancel_and_leaves_nothing(server, tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(fetch.DownloadCancelled):
        fetch.download(server.url, tmp_path / "s.tif", cancel=cancel)
    assert list(tmp_path.iterdir()) == []


def test_closing_the_prefetcher_cancels_running_downloads(tmp_path):
    seen_cancel, started = [], []

    def slow(url, dest, expected_md5=None, cancel=None):
        if url == "u0":
            return dest
        started.append(url)
        while not cancel.is_set():
            time.sleep(0.01)
        seen_cancel.append(url)
        raise fetch.DownloadCancelled(url)

    items = [fetch.FetchItem(f"u{i}", tmp_path / f"{i}.tif", None) for i in range(4)]
    it = iter(fetch.Prefetcher(items, n_ahead=2, download_fn=slow))
    assert next(it)[0].url == "u0"
    deadline = time.monotonic() + 2
    while len(started) < 2 and time.monotonic() < deadline:   # u1 and u2 are both running
        time.sleep(0.01)
    t0 = time.monotonic()
    it.close()
    assert time.monotonic() - t0 < 2
    assert set(seen_cancel) == {"u1", "u2"}        # both running downloads saw the signal; u3 never started
