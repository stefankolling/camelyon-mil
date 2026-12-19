import functools
import logging
import socket
import urllib.error
from pathlib import Path

import numpy as np
import pytest
import tifffile

from camelyon_mil import bucket, cli, config, extract, fetch, manifest, runner, sparse, store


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

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids, prefetch_fn):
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


def test_qc_tissue_without_complete_slides_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    assert cli.main(["qc-tissue"]) == 1
    assert "no complete slides" in capsys.readouterr().out
    assert not (tmp_path / "data" / "qc" / "contact_sheet_c16.png").exists()


def test_qc_tissue_skips_and_reports_slides_whose_mask_download_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    mask = np.zeros((40, 60), bool)
    mask[10:30, 10:50] = True
    for sid in ("normal_001", "normal_002", "normal_003"):
        store.write_slide(paths.features / "c16" / f"{sid}.h5", coords0=np.zeros((1, 2)), tile_size0=1.0,
                          mpp0=0.25, features={"phikon_raw": np.zeros((1, 4))},
                          thumbnail=np.full((40, 60, 3), 200, np.uint8), tissue_mask=mask, attrs={})
    official = paths.qc / "official_masks" / "normal_001_tissue.tif"
    official.parent.mkdir(parents=True)
    tifffile.imwrite(official, mask.astype(np.uint8))

    def fail(key, dest):
        if "normal_002" in key:
            raise urllib.error.URLError(socket.gaierror(8, "nodename nor servname provided"))
        raise OSError("No space left on device")

    monkeypatch.setattr(bucket, "download_small", fail)
    assert cli.main(["qc-tissue"]) == 0
    out = capsys.readouterr().out
    assert "1 slides: median Dice 1.000" in out
    assert "skipped 2 slides without an official mask: normal_002, normal_003" in out
    assert (paths.qc / "tissue_dice.csv").read_text() == "slide_id,dice\nnormal_001,1.0000\n"


@pytest.mark.parametrize("argv, mode", [([], "range"), (["--fetch", "range"], "range"),
                                        (["--fetch", "whole"], "whole")])
def test_fetch_defaults_to_range_and_wires_the_sparse_fetcher(tmp_path, monkeypatch, argv, mode):
    _one_record(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_encoders", lambda: {})
    stale = config.project_paths(tmp_path).slides / "tumor_001.tif.fetch.json"
    stale.parent.mkdir(parents=True)
    stale.write_text('{"fetch": "range"}')                # left by an interrupted range run
    seen = {}

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids, prefetch_fn):
        seen["prefetch_fn"] = prefetch_fn
        return runner.RunSummary()

    monkeypatch.setattr(runner, "run_jobs", fake_run)
    assert cli.main(["extract", "--set", "c16", *argv]) == 0
    p = seen["prefetch_fn"]
    if mode == "range":
        assert isinstance(p, functools.partial) and p.func is fetch.Prefetcher
        assert p.keywords == {"download_fn": sparse.fetch_sparse}
        assert stale.exists()                             # a complete sparse copy is reused, sidecar and all
    else:
        assert p is fetch.Prefetcher
        assert not stale.exists()                         # download() checks every MD5: no range sidecar may stay
    log_text = (tmp_path / "data" / "logs" / "extract-c16.log").read_text()
    assert f"fetch mode: {mode} (" in log_text
