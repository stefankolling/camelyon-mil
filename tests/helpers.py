"""Synthetic slides, a fake bucket, a local Range-capable HTTP server and a synthetic root for the evaluation,
for tests."""
import contextlib
import csv
import http.server
import json
import os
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

from camelyon_mil import adapt, config, evaluate, features, manifest, mil, predict, stamp, stats, store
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


def _base_root(tmp_path, c16, n_held, n_adapt, labels):
    """The parts every evaluation root shares: the running evaluation code (a byte copy of every EVAL_CODE module)
    committed in git, the deviations table, the CAMELYON17 split (per centre n_held held-out patients, then n_adapt
    adaptation patients, 5 nodes each) and, with labels, the test labels. Returns (paths, c17 slides {id: (stage,
    centre)}, c17 patients {id: (pN, centre)}, role by patient)."""
    root = tmp_path / "repo"
    paths = project_paths(root)
    for rel in evaluate.EVAL_CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(evaluate.running_file(rel), root / rel)
    (root / "docs" / "data").mkdir(parents=True)
    (root / "docs" / "data" / "deviations.csv").write_text(DEVIATIONS)
    split_rows, c17_slides, c17_patients = [], {}, {}
    kinds = ["pos", "neg", "itc", "pos", "neg"]
    for c in range(5):
        for j in range(n_held + n_adapt):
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
    return paths, c17_slides, c17_patients, {r[0]: r[2] for r in split_rows}


def _companion(arm, rows, slides, failed, fallback):
    """runs/predictions/<arm>.json as predict_arm writes it, for synthetic predictions: per set, the slides expected,
    scored and failed (failed: {slide_id: stage}) and the Macenko fallbacks."""
    out = {}
    for s, ids in slides.items():
        scored = {r[0] for r in rows if r[1] == s and r[2] == "unadapted"}
        f = {sid: st for sid, st in failed.items() if sid in ids}
        out[s] = {"slides": len(ids), "scored": len(scored), "failed": len(f),
                  "failed_by_stage": features.stage_counts(f), "macenko_fallback": fallback.get(s, 0)}
    return {"arm": arm, "device": "cpu", "torch": torch.__version__, "sets": out}


def evaluation_root(tmp_path, *, c16_strength=6.0, c17_strength=3.0, invert=(0, 2), n_held=3, drop=(), arms=None,
          make_stamp=True, labels=True, seed=0, macenko_fallback=None):
    """A synthetic project root: the running evaluation code (a byte copy of every EVAL_CODE module) committed in git,
    the split, the deviations table, the test labels, every arm's frozen files and predictions (synthetic scores, the
    models dummy bytes; for the analyses, not for the frozen-chain check: chain_root) with their companions, and
    stamp 2 (no ots, a dummy proof). Centres in `invert` get scores that rank the classes the wrong way, so a statistic
    on C17-H2 differs from one that includes them. `drop`: slide ids with no prediction in any arm (technical
    failures, recorded at the extract stage; a dict gives each its stage). macenko_fallback: {set: n} for A-mac's
    companion."""
    c16, rng = c16_labels(seed)
    paths, c17_slides, _, role = _base_root(tmp_path, c16, n_held, 1, labels)
    failed = dict(drop) if isinstance(drop, dict) else dict.fromkeys(drop, "extract")
    slides = {"c16-test": set(c16),
              **{s: {sid for sid in c17_slides if predict.ROLE_SET[role[sid[:11]]] == s}
                 for s in ("c17-held", "c17-adapt")}}
    adapt_failed = {sid: st for sid, st in failed.items() if sid in slides["c17-adapt"]}
    for k, arm in enumerate(arms or ARMS):
        d = paths.runs / arm
        d.mkdir(parents=True)
        for f in range(5):
            (d / f"fold{f}.pt").write_bytes(f"{arm} fold {f}".encode())
            (d / f"ft_fold{f}.pt").write_bytes(f"{arm} ft fold {f}".encode())
        a, b, a_ft, b_ft = 0.2 + 0.05 * k, 0.8, -0.1, 1.1
        fallback = (macenko_fallback or {}) if mil.ARMS[arm].infer_feature == mil.MACENKO_FEATURE else {}
        per_fold = [{"fold": f, "sensitivity": round(0.93 + 0.01 * f, 4), "specificity": round(0.6 + 0.02 * f, 4)}
                    for f in range(5)]
        (d / "thresholds.json").write_text(json.dumps({"arm": arm, "triage": 0.3, "flagging": 0.7, "n_pos": 111,
                                                       "n_neg": 159, "per_fold": per_fold, "code_commit": "x",
                                                       "seed": 1}))
        counts = {"n_used": len(slides["c17-adapt"]) - len(adapt_failed), "n_failed": len(adapt_failed),
                  "failed_by_stage": features.stage_counts(adapt_failed),
                  "macenko_fallback": fallback.get("c17-adapt", 0)}       # as adapt_arm records them
        (d / "recal.json").write_text(json.dumps({"a": a, "b": b, "method": "ml", "triage": 0.35, "flagging": 0.6,
                                                  "n_pos": 34, "n_neg": 91, **counts}))
        (d / "ft_recal.json").write_text(json.dumps({"a": a_ft, "b": b_ft, "method": "firth" if k == 0 else "ml",
                                                     "triage": 0.4, "flagging": 0.65, "n_pos": 34, "n_neg": 91,
                                                     **counts}))
        per_h = {"recalibrated": {str(c): {"a": a + 0.1 * c, "b": b, "fallback": c == 2} for c in range(5)},
                 "fine_tuned": {str(c): {"a": a_ft, "b": b_ft + 0.1 * c, "fallback": c == 4} for c in range(5)}}
        (d / "recal_per_hospital.json").write_text(json.dumps(per_h))
        (d / "oof.csv").write_text("slide_id,fold,logit,prob\nnormal_001,0,-1.0,0.27\n")
        rows = []
        for sid, (cls, _) in c16.items():
            if sid in failed:
                continue
            z = c16_strength * ((cls != "negative") - 0.5) + rng.normal()
            rows.append([sid, "c16-test", "unadapted", repr(z), repr(mil.prob_from_logit(z)), ";".join([repr(z)] * 5)])
        for sid, (st, c) in c17_slides.items():
            if sid in failed:
                continue
            sign = -1.0 if c in invert else 1.0
            z = sign * c17_strength * ((st in ("micro", "macro")) - 0.5) + rng.normal()
            z_ft = z + 0.3 + 0.5 * rng.normal()
            s = predict.ROLE_SET[role[sid[:11]]]
            rows.append([sid, s, "unadapted", repr(z), repr(mil.prob_from_logit(z)), ""])
            rows.append([sid, s, "recalibrated", repr(z), repr(mil.prob_from_logit(a + b * z)), ""])
            rows.append([sid, s, "fine-tuned", repr(z_ft), repr(mil.prob_from_logit(a_ft + b_ft * z_ft)), ""])
        rows.sort(key=lambda r: (r[1], r[2], r[0]))
        _write_csv(paths.runs / "predictions" / f"{arm}.csv", HEADER, rows)
        predict.companion_path(paths, arm).write_text(json.dumps(_companion(arm, rows, slides, failed, fallback)))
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


# --- a real frozen chain: train, adapt and predict run on a synthetic root (check_frozen, the full pipeline) ---------

def write_feature_file(paths, dataset, sid, rng, *, y=0, n_tiles=4, hed=False, macenko="ok", dim=1024, shift=0.5):
    """A feature file as extract.py writes it, with random features shifted by shift * y: phikon_raw, resnet50_raw,
    phikon_macenko and, with hed, phikon_hed (4, n, dim). macenko "ok": its own features; "failed": macenko_failed
    true and phikon_macenko the raw copy (extract.py); "failed-no-dataset": macenko_failed true and no phikon_macenko;
    "absent": no phikon_macenko and no macenko_failed."""
    raw = rng.normal(size=(n_tiles, dim)) + shift * y
    feats = {"phikon_raw": raw, "resnet50_raw": rng.normal(size=(n_tiles, dim)) + shift * y}
    if macenko == "ok":
        feats["phikon_macenko"] = rng.normal(size=(n_tiles, dim)) + shift * y
    elif macenko == "failed":
        feats["phikon_macenko"] = raw
    if hed:
        feats["phikon_hed"] = rng.normal(size=(4, n_tiles, dim)) + shift * y
    attrs = {"mask_method": config.MASK_METHOD}
    if macenko != "absent":
        attrs["macenko_failed"] = macenko != "ok"
    store.write_slide(paths.features / dataset / f"{sid}.h5", coords0=np.arange(2 * n_tiles).reshape(n_tiles, 2),
                      tile_size0=224.0, mpp0=0.5, features=feats, thumbnail=np.zeros((4, 4, 3), np.uint8),
                      tissue_mask=np.ones((4, 4), bool), attrs=attrs)


def record_failure(paths, dataset, sid, stage):
    """A row of data/logs/failures-<dataset>.csv, as runner._record_failure writes it."""
    path = features.failures_csv(paths, dataset)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["slide_id", "stage", "error", "time"])
        w.writerow([sid, stage, "OSError('synthetic')", "2026-12-22T00:00:00+00:00"])


def untrained_arm(paths, arm, labels, seed=0):
    """runs/<arm>/fold{k}.pt of 5 untrained models (seeded), oof.csv (slide i of the sorted training slides in fold
    i % 5, scored by that fold's model on the CPU) and thresholds.json derived from it as mil.train_arm derives it:
    a cheap stand-in for training, for the chain tests (tests/test_train.py runs the real train_arm)."""
    a = mil.ARMS[arm]
    d = paths.runs / arm
    d.mkdir(parents=True, exist_ok=True)
    models = []
    for k in range(5):
        torch.manual_seed(seed * 100 + k)
        models.append(mil.ABMIL(a.in_dim, a.pooling).eval())
        torch.save({"state_dict": models[k].state_dict(), "arm": arm, "fold": k, "best_epoch": 0, "epochs_run": 1,
                    "code_commit": "x", "torch": torch.__version__, "seed": 1}, d / f"fold{k}.pt")
    files = features.feature_files(paths, "c16", sorted(labels))
    oof = []
    for i, sid in enumerate(sorted(labels)):
        logit = mil.slide_logits([models[i % 5]], torch.from_numpy(mil.infer_features(a, files[sid])[0]))[0]
        oof.append((sid, i % 5, logit, mil.prob_from_logit(logit)))
    _write_csv(d / "oof.csv", ["slide_id", "fold", "logit", "prob"], oof)
    y = np.array([labels[r[0]] for r in oof])
    fold_of, p = np.array([r[1] for r in oof]), np.array([r[3] for r in oof])
    triage = stats.triage_threshold(y, p)
    per_fold = [{"fold": k, **dict(zip(("sensitivity", "specificity"),
                                       stats.sens_spec(y[fold_of == k], p[fold_of == k], triage), strict=True))}
                for k in range(5)]
    (d / "thresholds.json").write_text(json.dumps(
        {"arm": arm, "triage": triage, "flagging": stats.flagging_threshold(y, p), "n_pos": int((y == 1).sum()),
         "n_neg": int((y == 0).sum()), "per_fold": per_fold, "code_commit": "x", "seed": 1}, indent=2))


def chain_root(tmp_path, *, n_test=12, n_train=20, n_held=1, n_adapt=1, failures=None, unrecorded=(),
               macenko=None, train_epochs=None, ft_epochs=1, labels=True, make_stamp=False, seed=0, n_tiles=4,
               stop_after=None, shift=0.5):
    """A real frozen chain on a synthetic root, made by the pipeline's own code: _base_root, a manifest (n_train
    CAMELYON16 training slides with labels, half tumour, centres 0 and 1; n_test test slides; the CAMELYON17 slides),
    the adaptation labels in data/meta, a feature file per slide (write_feature_file), then the fold models
    (mil.train_arms for train_epochs epochs; by default untrained_arm, which is quicker), adapt.adapt_arm (ft_epochs)
    and predict.predict_arm for every arm on the CPU, and with make_stamp stamp 2. failures: {slide_id: stage},
    slides without a feature file recorded in data/logs/failures-<set>.csv; unrecorded: slides without a feature
    file or record; macenko: {slide_id: write_feature_file's macenko}; shift: write_feature_file's. stop_after
    "train" or "adapt" stops there."""
    failures, macenko = dict(failures or {}), dict(macenko or {})
    c16_all, _ = c16_labels(seed)
    c16 = dict(list(c16_all.items())[:n_test]) if n_test else c16_all
    assert {cls == "negative" for cls, _ in c16.values()} == {True, False}
    paths, c17_slides, c17_patients, role = _base_root(tmp_path, c16, n_held, n_adapt, labels)
    rng = np.random.default_rng(seed + 1)
    train = {f"{'tumor' if i % 2 else 'normal'}_{i:03d}": ("macro" if i % 4 == 1 else "micro" if i % 2 else "negative",
                                                           (i // 2) % 2) for i in range(n_train)}
    recs = [manifest.SlideRecord(sid, "c16", "train", c, sid, f"k/{sid}", 1, "x", lab)
            for sid, (lab, c) in train.items()]
    recs += [manifest.SlideRecord(sid, "c16", "test", c, sid, f"k/{sid}", 1, "x", "") for sid, (_, c) in c16.items()]
    recs += [manifest.SlideRecord(sid, "c17", "labelled", c, sid[:11], f"k/{sid}", 1, "x", "")
             for sid, (_, c) in c17_slides.items()]
    manifest.write_records(paths.manifest, recs)
    _write_csv(paths.meta / "c17_adaptation_labels.csv", ["slide_id", "patient_id", "center", "stage", "patient_stage"],
               [[sid, sid[:11], c, st, c17_patients[sid[:11]][0]] for sid, (st, c) in c17_slides.items()
                if role[sid[:11]] == "adaptation"])
    for r in recs:
        if r.slide_id in failures:
            record_failure(paths, r.dataset, r.slide_id, failures[r.slide_id])
            continue
        if r.slide_id in unrecorded:
            continue
        y = int(r.label in ("micro", "macro")) if r.subset == "train" else int(
            (c16.get(r.slide_id) or c17_slides.get(r.slide_id))[0] in ("micro", "macro"))
        write_feature_file(paths, r.dataset, r.slide_id, rng, y=y, n_tiles=n_tiles, hed=r.subset == "train",
                           macenko=macenko.get(r.slide_id, "ok"), shift=shift)
    cpu = torch.device("cpu")
    quiet = lambda s: None  # noqa: E731
    if train_epochs:
        mil.train_arms(paths, ARMS, cpu, max_epochs=train_epochs, log=quiet)
    else:
        train_labels = mil.c16_train_labels(paths)
        for k, arm in enumerate(ARMS):
            untrained_arm(paths, arm, train_labels, seed + k)
    if stop_after == "train":
        return paths
    for arm in ARMS:
        adapt.adapt_arm(paths, mil.ARMS[arm], cpu, log=quiet, epochs=ft_epochs)
    if stop_after == "adapt":
        return paths
    for arm in ARMS:
        predict.predict_arm(paths, mil.ARMS[arm], log=quiet)
    if make_stamp:
        make_stamp2(paths)
    return paths


def copy_root(src, dst):
    """A copy of a synthetic root for one test to change: the models and feature files hard-linked (never written by a
    test), every other file copied."""
    def copy(a, b):
        if a.endswith((".pt", ".h5")):
            os.link(a, b)
        else:
            shutil.copy2(a, b)
    shutil.copytree(src, dst, copy_function=copy, symlinks=True)
    return project_paths(Path(dst))
