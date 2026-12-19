from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUMOR_108 = ROOT / "data" / "slides" / "tumor_108.tif"


@pytest.fixture
def tumor_108() -> Path:
    if not TUMOR_108.exists():
        pytest.skip("data/slides/tumor_108.tif not present")
    return TUMOR_108
