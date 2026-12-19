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
