import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from camelyon_mil import fetch

ROOT = Path(__file__).resolve().parents[1]
TUMOR_108 = ROOT / "data" / "slides" / "tumor_108.tif"


@pytest.fixture
def tumor_108() -> Path:
    if not TUMOR_108.exists():
        pytest.skip("data/slides/tumor_108.tif not present")
    return TUMOR_108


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


CHAIN_FAILURES = {"test_002": "download", "patient_000_node_2": "extract", "patient_021_node_0": "extract"}
CHAIN_MACENKO = {"test_001": "failed", "patient_000_node_0": "failed-no-dataset", "patient_001_node_0": "failed",
                 "patient_040_node_1": "failed"}


@pytest.fixture(scope="session")
def frozen_chain(tmp_path_factory):
    """One real frozen chain (helpers.chain_root), stamped, shared read-only: a recorded technical failure in every
    set (c16-test at the download stage), Macenko fallbacks in every set (the first slide of each set among them, so
    the spot re-score meets them) and a failed adaptation slide. A test that changes it works on helpers.copy_root."""
    from helpers import chain_root
    return chain_root(tmp_path_factory.mktemp("chain"), failures=CHAIN_FAILURES, macenko=CHAIN_MACENKO,
                      make_stamp=True)
