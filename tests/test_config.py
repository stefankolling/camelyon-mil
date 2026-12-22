from pathlib import Path

from camelyon_mil import config


def test_tile_geometry_is_consistent():
    assert config.TILE_UM / config.TARGET_MPP == config.TILE_PX


def test_paths_hang_off_root(tmp_path):
    p = config.project_paths(tmp_path)
    assert p.manifest == tmp_path / "data" / "meta" / "manifest.csv"
    assert p.sealed == tmp_path / "data" / "sealed"
    assert p.features.parent == p.data


def test_find_root_walks_up_to_pyproject(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.delenv("CM_ROOT", raising=False)
    assert config.find_root(sub) == tmp_path.resolve()


def test_find_root_prefers_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    assert config.find_root(Path("/")) == tmp_path


def test_find_root_resolves_cm_root(tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    monkeypatch.setenv("CM_ROOT", "../sub/..")
    assert config.find_root() == tmp_path.resolve()


def test_docs_data_is_under_docs(tmp_path):
    assert config.project_paths(tmp_path).docs_data == tmp_path / "docs" / "data"


def test_the_plan4_explainability_constants_cite_their_sap_sections_and_deviations():
    from camelyon_mil import config
    assert config.DELETION_RATIO_MIN_RANDOM == 0.01
    assert config.NOT_EXHAUSTIVELY_ANNOTATED == ("test_114",)
    src = Path(config.__file__).read_text().splitlines()
    for name, entry in (("DELETION_RATIO_MIN_RANDOM", "entry 10"), ("NOT_EXHAUSTIVELY_ANNOTATED", "entry 12")):
        line = next(ln for ln in src if ln.startswith(f"{name} ="))
        assert "§7.7" in line and entry in line, name
