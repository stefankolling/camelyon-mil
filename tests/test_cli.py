import logging
from pathlib import Path

import pytest

from camelyon_mil import cli, config, extract, manifest, runner


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    assert "extract" in capsys.readouterr().out


def test_extract_requires_a_set():
    with pytest.raises(SystemExit) as e:
        cli.main(["extract"])
    assert e.value.code == 2


def test_parser_accepts_the_pilot_flag():
    args = cli.build_parser().parse_args(["extract", "--set", "c16", "--pilot", "--workers", "3"])
    assert args.set == "c16" and args.pilot and args.workers == 3


@pytest.mark.parametrize("argv", [["extract", "--set", "c16", "--only"], ["qc-tissue", "--only"]])
def test_an_empty_only_is_refused(argv):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(argv)
    assert e.value.code == 2


def test_a_stopped_run_exits_with_3_and_package_logs_reach_the_run_log(tmp_path, monkeypatch):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    rec = manifest.SlideRecord("tumor_001", "c16", "train", 0, "tumor_001", "CAMELYON16/images/tumor_001.tif",
                               1, "m", "micro")
    monkeypatch.setattr(manifest, "read_records", lambda path: [rec])
    monkeypatch.setattr(cli, "_encoders", lambda: {})

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids):
        assert [j.slide_id for j in jobs] == ["tumor_001"]
        logging.getLogger("camelyon_mil.fetch").warning("tumor_001.tif.part: network error, retrying")
        raise runner.RunStopped("the network has been down")

    monkeypatch.setattr(runner, "run_jobs", fake_run)
    assert cli.main(["extract", "--set", "c16"]) == 3
    text = (tmp_path / "data" / "logs" / "extract-c16.log").read_text()
    assert "warning: tumor_001.tif.part: network error, retrying" in text
    assert not logging.getLogger("camelyon_mil").handlers  # the forwarder is removed after the run


def _one_record(monkeypatch, tmp_path):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    rec = manifest.SlideRecord("tumor_001", "c16", "train", 0, "tumor_001", "CAMELYON16/images/tumor_001.tif",
                               1, "m", "micro")
    monkeypatch.setattr(manifest, "read_records", lambda path: [rec])


def test_pilot_is_only_for_c16(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["extract", "--set", "c17", "--pilot"])
    assert e.value.code == 2 and "--set c16" in capsys.readouterr().err


def test_pilot_and_only_exclude_each_other():
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(["extract", "--set", "c16", "--pilot", "--only", "tumor_001"])
    assert e.value.code == 2


def test_unknown_only_ids_are_listed(tmp_path, monkeypatch, capsys):
    _one_record(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(["extract", "--set", "c16", "--only", "tumor_001", "tumor_99", "normal_0"])
    assert e.value.code == 2 and "unknown c16 slide IDs: normal_0, tumor_99" in capsys.readouterr().err


def test_qc_tissue_lists_only_ids_without_features(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        cli.main(["qc-tissue", "--only", "tumor_001"])
    assert e.value.code == 2 and "no complete CAMELYON16 feature file for: tumor_001" in capsys.readouterr().err


def test_smoke_stamps_the_benchmark_md5(tmp_path, monkeypatch):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "_encoders", lambda: {})
    seen = {}

    def fake_extract(path, slide_id, out, encoders, opts, extra_attrs=None):
        seen.update(slide_id=slide_id, extra_attrs=extra_attrs)
        return {}

    monkeypatch.setattr(extract, "extract_slide", fake_extract)
    assert cli.main(["smoke"]) == 0
    assert seen == {"slide_id": "tumor_108", "extra_attrs": {"md5": config.TUMOR_108_MD5}}


def test_the_benchmark_md5_literal_lives_only_in_config():
    src = Path(config.__file__).parent
    assert [p.name for p in src.glob("*.py") if config.TUMOR_108_MD5 in p.read_text()] == ["config.py"]
