import hashlib
import http.server
import os
import threading
import time

import pytest

from camelyon_mil import fetch


class RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        data = self.payload
        rng = self.headers.get("Range")
        if rng:
            a, b = (int(v) for v in rng.removeprefix("bytes=").split("-"))
            data = self.payload[a:b + 1]
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    payload = os.urandom(3_000_017)
    handler = type("H", (RangeHandler,), {"payload": payload})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/slide.tif", payload
    srv.shutdown()


def test_download_reassembles_parallel_ranges(server, tmp_path):
    url, payload = server
    out = fetch.download(url, tmp_path / "s.tif", expected_md5=hashlib.md5(payload).hexdigest(), n_streams=7)
    assert out.read_bytes() == payload
    assert not (tmp_path / "s.tif.part").exists()


def test_download_rejects_a_bad_checksum_and_leaves_nothing(server, tmp_path):
    url, _ = server
    with pytest.raises(fetch.ChecksumError):
        fetch.download(url, tmp_path / "s.tif", expected_md5="0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_download_skips_an_existing_good_file(tmp_path):
    f = tmp_path / "s.tif"
    f.write_bytes(b"abc")
    assert fetch.download("http://invalid.invalid/s.tif", f, expected_md5=hashlib.md5(b"abc").hexdigest()) == f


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
    url, _ = server
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(fetch.DownloadCancelled):
        fetch.download(url, tmp_path / "s.tif", cancel=cancel)
    assert list(tmp_path.iterdir()) == []


def test_closing_the_prefetcher_cancels_running_downloads(tmp_path):
    seen_cancel = []

    def slow(url, dest, expected_md5=None, cancel=None):
        if url == "u0":
            return dest
        while not cancel.is_set():
            time.sleep(0.01)
        seen_cancel.append(url)
        raise fetch.DownloadCancelled(url)

    items = [fetch.FetchItem(f"u{i}", tmp_path / f"{i}.tif", None) for i in range(4)]
    it = iter(fetch.Prefetcher(items, n_ahead=2, download_fn=slow))
    assert next(it)[0].url == "u0"
    t0 = time.monotonic()
    it.close()
    assert time.monotonic() - t0 < 2
    assert seen_cancel                       # the running download saw the signal
