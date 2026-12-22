"""Synthetic slides, a fake bucket, a local Range-capable HTTP server and a synthetic root for the evaluation,
for tests."""
import contextlib
import csv
import http.server
import json
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile
import torch
from scipy.ndimage import gaussian_filter

from camelyon_mil import config, evaluate, mil, stamp
from camelyon_mil.config import project_paths
from camelyon_mil.predict import HEADER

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


class StubEncoder:
    """Mean and standard deviation per colour channel: cheap, and sensitive to every pixel."""
    name = "stub"
    dim = 6
    revision = "stub-revision"

    def __call__(self, x_uint8):
        x = x_uint8.float().cpu() / 255
        return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], 1)


class FakeResp:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _page(keys):
    items = "".join(f"<Contents><Key>{k}</Key><Size>{i + 1}</Size></Contents>" for i, k in enumerate(keys))
    return (b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            b"<IsTruncated>false</IsTruncated>" + items.encode() + b"</ListBucketResult>")


def fake_bucket(keys, payloads):
    """An opener for a whole fake bucket: the listing of `keys`, and each metadata key's own payload."""
    def fake(url, timeout):
        if "list-type=2" in url:
            prefix = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["prefix"][0]
            return FakeResp(_page([k for k in keys if k.startswith(prefix)]))
        return FakeResp(payloads[urllib.parse.unquote(url.removeprefix(config.BUCKET_URL))])
    return fake


def write_pyramid_tiff(path, img: np.ndarray, mpp0: float | None, levels: int = 4, tile: int = 256,
                       bigtiff: bool = True, compression: str | None = "jpeg"):
    """A tiled pyramid (JPEG by default) with 2× steps that OpenSlide reads as "generic-tiff", at mpp0 µm/px.
    mpp0=None writes no resolution, so OpenSlide reports no µm/px."""
    from PIL import Image

    with tifffile.TiffWriter(path, bigtiff=bigtiff) as tw:
        level = img
        for k in range(levels):
            res = {} if mpp0 is None else {"resolution": (1e4 / (mpp0 * 2 ** k), 1e4 / (mpp0 * 2 ** k)),
                                           "resolutionunit": "CENTIMETER"}
            tw.write(level, tile=(tile, tile), compression=compression, photometric="rgb",
                     subfiletype=0 if k == 0 else 1, **res)
            level = np.asarray(Image.fromarray(level).resize((level.shape[1] // 2, level.shape[0] // 2), Image.BOX))
    return path


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves `source` (bytes, or a file streamed from disk) with Range support. `st` holds the test's knobs and
    what the server saw: see serve()."""
    source: bytes | Path
    st: SimpleNamespace

    def log_message(self, *args):
        pass

    def _size(self) -> int:
        return len(self.source) if isinstance(self.source, bytes) else self.source.stat().st_size

    def _chunks(self, a: int, n: int):
        if isinstance(self.source, bytes):
            for i in range(a, a + n, self.st.write_chunk):
                yield self.source[i:min(i + self.st.write_chunk, a + n)]
            return
        with open(self.source, "rb") as f:
            f.seek(a)
            while n > 0 and (block := f.read(min(self.st.write_chunk, n))):
                n -= len(block)
                yield block

    def do_HEAD(self):
        st = self.st
        with st.lock:
            st.heads += 1
            n = st.heads
        if n <= st.fail_heads:
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(self._size()))
        if st.etag is not None:
            self.send_header("ETag", st.etag)
        self.end_headers()

    def do_GET(self):
        st = self.st
        rng = self.headers.get("Range")
        with st.lock:
            st.ranges.append(rng)
            st.if_match.append(self.headers.get("If-Match"))
            st.gets += 1
            n = st.gets
            st.active += 1
            fail_next = st.fail_next_gets > 0
            if fail_next:
                st.fail_next_gets -= 1
        try:
            self._get(st, rng, n, fail_next)
        finally:
            with st.lock:
                st.active -= 1

    def _get(self, st, rng, n, fail_next):
        if n <= st.fail_gets or fail_next:
            self.send_error(503)
            return
        want = self.headers.get("If-Match")
        if want is not None and want != st.etag:
            self.send_error(412)                   # the object changed since its ETag was read
            return
        size = self._size()
        a, b = (int(v) for v in rng.removeprefix("bytes=").split("-"))
        if st.not_found(a, b):
            self.send_error(404)
            return
        if st.ignore_range:
            a, b = 0, size - 1
            self.send_response(200)
        else:
            b = min(b, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size if st.total is None else st.total}")
        n_bytes = b - a + 1
        self.send_header("Content-Length", str(n_bytes))
        self.end_headers()
        if n <= st.truncate_gets:
            n_bytes //= 2                          # then the connection closes: a dropped link
        try:
            for block in self._chunks(a, n_bytes):
                if st.slow_s:
                    time.sleep(st.slow_s)
                self.wfile.write(block)
                with st.lock:
                    st.served += len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass                                   # the client stopped reading


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 64       # the default backlog of 5 resets some of 8 simultaneous connects


@contextlib.contextmanager
def serve(source: bytes | Path, name: str = "slide.tif", **knobs):
    """A local HTTP server for `source`, yielding (url, state). The knobs, all settable mid-test on `state`:
    - fail_heads / fail_gets: the first N HEADs / GETs (counted from the start) are answered 503;
    - fail_next_gets: the next N GETs are answered 503;
    - truncate_gets: the first N GETs send half their bytes, then close;
    - ignore_range: answer 200 with the whole object; not_found(a, b): answer 404;
    - slow_s: sleep before each written block of write_chunk bytes;
    - etag: sent on HEAD (None: no ETag); a GET whose If-Match differs is answered 412;
    - total: the total each Content-Range gives (None: the real size; "*": unknown).
    What it saw: heads, gets, ranges (the Range headers), if_match, served (bytes), active (handlers running)."""
    st = SimpleNamespace(lock=threading.Lock(), heads=0, gets=0, ranges=[], if_match=[], served=0, active=0,
                         fail_heads=0, fail_gets=0, fail_next_gets=0, truncate_gets=0, ignore_range=False,
                         not_found=lambda a, b: False, slow_s=0.0, write_chunk=1 << 16, etag=None, total=None)
    for k, v in knobs.items():
        if not hasattr(st, k):
            raise TypeError(f"unknown server knob {k!r}")
        setattr(st, k, v)
    handler = type("H", (RangeHandler,), {"source": source, "st": st})
    srv = _Server(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/{name}", st
    finally:
        deadline = time.monotonic() + 5
        while st.active and time.monotonic() < deadline:   # let slow handlers notice the closed connection
            time.sleep(0.01)
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def serve_file(path, etag: str | None = '"etag-1"', **knobs):
    """serve() for a file on disk, streamed (so it works for a 2 GB slide), with an ETag by default."""
    path = Path(path)
    return serve(path, name=path.name, etag=etag, **knobs)


# --- a synthetic project root for the evaluation (evaluate.py, `cm frozen-files`, `cm evaluate`) --------------------

GIT = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]
ARMS = list(mil.ARMS)
DEVIATIONS = ("date,sap_section,change,reason,decided_before,consequence\n"
              "2026-12-22,§6.6 (2) and (3),Firth's fit,a separated fit,stamp 2,none\n")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *GIT, *args], check=True, capture_output=True, text=True)


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _stages_of(patient_kind: str) -> list[str]:
    if patient_kind == "pos":
        return ["macro", "micro", "negative", "itc", "negative"]
    if patient_kind == "itc":
        return ["negative", "itc", "negative", "negative", "negative"]
    return ["negative"] * 5


def _pn(stages: list[str]) -> str:
    if "macro" in stages:
        return "pN1"
    if "micro" in stages:
        return "pN1mi"
    return "pN0(i+)" if "itc" in stages else "pN0"


def c16_labels(seed=0):
    """CAMELYON16 test: 129 slides (test_049 removed), 80 negative, 27 micro, 22 macro, centres 0 and 1; and the rng
    that evaluation_root() goes on drawing scores from."""
    rng = np.random.default_rng(seed)
    ids16 = [f"test_{i:03d}" for i in range(1, 131) if i != 49]
    classes = list(rng.permutation(["negative"] * 80 + ["micro"] * 27 + ["macro"] * 22))
    return {sid: (str(cls), i % 2) for i, (sid, cls) in enumerate(zip(ids16, classes, strict=True))}, rng


def evaluation_root(tmp_path, *, c16_strength=6.0, c17_strength=3.0, invert=(0, 2), n_held=3, drop=(), arms=None,
          make_stamp=True, labels=True, seed=0):
    """A synthetic project root: the running evaluation code (a byte copy of every EVAL_CODE module) committed in git,
    the split, the deviations table, the test labels, every arm's frozen files and predictions, and stamp 2 (no ots,
    a dummy proof). Centres in `invert` get scores that rank the classes the wrong way, so a statistic on C17-H2
    differs from one that includes them. `drop`: slide ids with no prediction in any arm (technical failures)."""
    c16, rng = c16_labels(seed)
    root = tmp_path / "repo"
    paths = project_paths(root)
    for rel in evaluate.EVAL_CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(evaluate.running_file(rel), root / rel)
    (root / "docs" / "data").mkdir(parents=True)
    (root / "docs" / "data" / "deviations.csv").write_text(DEVIATIONS)
    # CAMELYON17: per centre n_held held-out patients and one adaptation patient, 5 nodes each
    split_rows, c17_slides, c17_patients = [], {}, {}
    kinds = ["pos", "neg", "itc", "pos", "neg"]
    for c in range(5):
        for j in range(n_held + 1):
            pid = f"patient_{c * 20 + j:03d}"
            role = "held-out" if j < n_held else "adaptation"
            split_rows.append([pid, c, role, ""])
            st = _stages_of(kinds[(c + j) % len(kinds)])
            c17_patients[pid] = (_pn(st), c)
            for n, s in enumerate(st):
                c17_slides[f"{pid}_node_{n}"] = (s, c)
    _write_csv(paths.docs_data / "c17_split.csv", ["patient_id", "center", "role", "note"], split_rows)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "code")
    if labels:
        _write_csv(paths.sealed / "c16_test_labels.csv", ["slide_id", "class", "center"],
                   [[s, cls, c] for s, (cls, c) in c16.items()])
        _write_csv(paths.sealed / "c17_labels.csv", ["slide_id", "level", "stage", "center"],
                   [[s, "slide", st, c] for s, (st, c) in c17_slides.items()]
                   + [[p, "patient", st, c] for p, (st, c) in c17_patients.items()])
    role = {r[0]: r[2] for r in split_rows}
    for k, arm in enumerate(arms or ARMS):
        d = paths.runs / arm
        d.mkdir(parents=True)
        for f in range(5):
            (d / f"fold{f}.pt").write_bytes(f"{arm} fold {f}".encode())
            (d / f"ft_fold{f}.pt").write_bytes(f"{arm} ft fold {f}".encode())
        a, b, a_ft, b_ft = 0.2 + 0.05 * k, 0.8, -0.1, 1.1
        (d / "thresholds.json").write_text(json.dumps({"arm": arm, "triage": 0.3, "flagging": 0.7, "n_pos": 111,
                                                       "n_neg": 159, "per_fold": [], "code_commit": "x", "seed": 1}))
        (d / "recal.json").write_text(json.dumps({"a": a, "b": b, "method": "ml", "triage": 0.35, "flagging": 0.6,
                                                  "n_pos": 34, "n_neg": 91}))
        (d / "ft_recal.json").write_text(json.dumps({"a": a_ft, "b": b_ft, "method": "firth" if k == 0 else "ml",
                                                     "triage": 0.4, "flagging": 0.65, "n_pos": 34, "n_neg": 91}))
        per_h = {"recalibrated": {str(c): {"a": a + 0.1 * c, "b": b, "fallback": c == 2} for c in range(5)},
                 "fine_tuned": {str(c): {"a": a_ft, "b": b_ft + 0.1 * c, "fallback": c == 4} for c in range(5)}}
        (d / "recal_per_hospital.json").write_text(json.dumps(per_h))
        (d / "oof.csv").write_text("slide_id,fold,logit,prob\nnormal_001,0,-1.0,0.27\n")
        rows = []
        for sid, (cls, _) in c16.items():
            if sid in drop:
                continue
            z = c16_strength * ((cls != "negative") - 0.5) + rng.normal()
            rows.append([sid, "c16-test", "unadapted", repr(z), repr(mil.prob_from_logit(z)), ";".join([repr(z)] * 5)])
        for sid, (st, c) in c17_slides.items():
            if sid in drop:
                continue
            sign = -1.0 if c in invert else 1.0
            z = sign * c17_strength * ((st in ("micro", "macro")) - 0.5) + rng.normal()
            z_ft = z + 0.3 + 0.5 * rng.normal()
            s = "c17-held" if role[sid[:11]] == "held-out" else "c17-adapt"
            rows.append([sid, s, "unadapted", repr(z), repr(mil.prob_from_logit(z)), ""])
            rows.append([sid, s, "recalibrated", repr(z), repr(mil.prob_from_logit(a + b * z)), ""])
            rows.append([sid, s, "fine-tuned", repr(z_ft), repr(mil.prob_from_logit(a_ft + b_ft * z_ft)), ""])
        rows.sort(key=lambda r: (r[1], r[2], r[0]))
        _write_csv(paths.runs / "predictions" / f"{arm}.csv", HEADER, rows)
    if make_stamp:
        make_stamp2(paths)
    return paths


def make_stamp2(paths):
    """stamp.create(..., run_ots=False) and a dummy proof. stamp.create asks git once per file whether it is tracked;
    here one `git ls-files` answers for all of them (same manifest, a second instead of 85 git calls)."""
    out = subprocess.run(["git", "-C", str(paths.root), "ls-files", "-z"], check=True, capture_output=True, text=True)
    tracked = set(out.stdout.split("\0"))
    real = stamp.is_tracked
    stamp.is_tracked = lambda root, rel: rel in tracked
    try:
        m = stamp.create(paths.root, evaluate.STAMP2, evaluate.frozen_files(paths), run_ots=False)
    finally:
        stamp.is_tracked = real
    m.with_name(m.name + ".ots").write_bytes(b"dummy proof")
    return m
