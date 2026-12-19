import logging

import pytest

from camelyon_mil import cli, manifest, runner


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
