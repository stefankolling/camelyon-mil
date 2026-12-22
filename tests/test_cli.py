import csv
import functools
import json
import logging
import os
import re
import socket
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest
import tifffile
from helpers import copy_root, evaluation_root

from camelyon_mil import bucket, cli, config, evaluate, extract, fetch, manifest, mil, runner, sparse, store


def test_the_overlap_help_describes_the_registration_score_not_hashes():
    sub = next(a for a in cli.build_parser()._actions if getattr(a, "choices", None))
    helps = {c.dest: c.help for c in sub._choices_actions}
    assert "registration" in helps["qc-overlap"] and "hash" not in helps["qc-overlap"]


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

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids, fetch_mode):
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


# Holds the lock of argv[1] through cli._single_instance, in another process, until its stdin closes.
_HOLD_LOCK = ("import sys\nfrom pathlib import Path\nfrom camelyon_mil import cli\n"
              "with cli._single_instance(Path(sys.argv[1]), 'cm extract --set c16'):\n"
              "    print('locked', flush=True)\n    sys.stdin.read()\n")


def test_a_second_extract_of_a_set_exits_while_another_process_holds_its_lock(tmp_path, monkeypatch, capsys):
    """Two runs of one set would fetch into the same .part files. The second exits before it loads a model or
    touches a file; another set is not blocked; the lock goes with the process that held it."""
    _one_record(monkeypatch, tmp_path)
    lock = tmp_path / "data" / "logs" / "extract-c16.lock"
    runs = []

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids, fetch_mode):
        own = failures_csv.with_name(failures_csv.name.replace("failures-", "extract-").replace(".csv", ".lock"))
        runs.append((own.name, own.read_text().strip()))                      # the run's own lock, while it runs
        return runner.RunSummary()

    monkeypatch.setattr(runner, "run_jobs", fake_run)
    monkeypatch.setattr(cli, "_encoders", lambda: {})
    holder = subprocess.Popen([sys.executable, "-c", _HOLD_LOCK, str(lock)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert lock.read_text().strip() == str(holder.pid)                   # the holder wrote its PID
        assert cli.main(["extract", "--set", "c16"]) == 2
        err = capsys.readouterr().err
        assert f"another `cm extract --set c16` is running (pid {holder.pid})" in err and str(lock) in err
        assert runs == [] and not (tmp_path / "data" / "logs" / "extract-c16.log").exists()
        assert cli.main(["extract", "--set", "c17"]) == 0                    # another set has its own lock
        assert runs == [("extract-c17.lock", str(os.getpid()))]
    finally:
        holder.stdin.close()
        holder.wait(10)
    assert cli.main(["extract", "--set", "c16"]) == 0                        # released when the holder ended
    assert runs[-1] == ("extract-c16.lock", str(os.getpid()))
    assert lock.read_text() == ""                                            # the PID is cleared after the run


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
                          thumbnail=np.full((40, 60, 3), 200, np.uint8), tissue_mask=mask,
                          attrs={"mask_method": config.MASK_METHOD})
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
    assert (paths.qc / "tissue_dice.csv").read_text() == ("slide_id,mask_method,dice,precision,recall\n"
                                                          f"normal_001,{config.MASK_METHOD},1.0000,1.0000,1.0000\n")


def test_qc_tissue_reports_precision_and_recall(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    official = np.zeros((40, 60), bool)
    official[:, :40] = True                                  # 1,600 px of tissue
    ours = {"normal_001": np.s_[:, :20], "normal_002": np.s_[:, :40], "normal_003": np.s_[:, :]}
    for sid, cols in ours.items():
        mask = np.zeros((40, 60), bool)
        mask[cols] = True
        _feature_file(paths.features / "c16" / f"{sid}.h5", mask)
        dest = paths.qc / "official_masks" / f"{sid}_tissue.tif"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(dest, official.astype(np.uint8))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    assert cli.main(["qc-tissue"]) == 0
    out = capsys.readouterr().out
    assert "3 slides: median Dice 0.800, min 0.667 (normal_001)" in out
    assert ("precision (ours inside the official mask): median 1.000, min 0.667 (normal_003); "
            "recall (the official tissue we find): median 1.000, min 0.500 (normal_001)") in out
    m = config.MASK_METHOD
    assert (paths.qc / "tissue_dice.csv").read_text().splitlines()[1:] == [
        f"normal_001,{m},0.6667,1.0000,0.5000", f"normal_002,{m},1.0000,1.0000,1.0000",
        f"normal_003,{m},0.8000,0.6667,1.0000"]


@pytest.mark.parametrize("argv, mode", [([], "range"), (["--fetch", "range"], "range"),
                                        (["--fetch", "whole"], "whole")])
def test_fetch_defaults_to_range_and_reaches_the_run_with_the_kept_slide(tmp_path, monkeypatch, argv, mode):
    _one_record(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "_encoders", lambda: {})
    seen = {}

    def fake_run(jobs, extract_fn, failures_csv, log, keep_ids, fetch_mode):
        seen.update(fetch_mode=fetch_mode, keep_ids=keep_ids)
        return runner.RunSummary()

    monkeypatch.setattr(runner, "run_jobs", fake_run)
    assert cli.main(["extract", "--set", "c16", *argv]) == 0
    assert seen == {"fetch_mode": mode, "keep_ids": frozenset({"tumor_108"})}
    log_text = (tmp_path / "data" / "logs" / "extract-c16.log").read_text()
    assert f"fetch mode: {mode} (" in log_text


def test_runs_fetch_through_fetch_slide_by_default():
    assert isinstance(runner.PREFETCH, functools.partial) and runner.PREFETCH.func is fetch.Prefetcher
    assert runner.PREFETCH.keywords == {"download_fn": sparse.fetch_slide}
    assert runner.run_jobs.__defaults__[1] is runner.PREFETCH


def _feature_file(path, mask, coords=((0, 0),), mask_method=config.MASK_METHOD):
    store.write_slide(path, coords0=np.asarray(coords, np.int64).reshape(-1, 2), tile_size0=224.0, mpp0=0.5,
                      features={"phikon_raw": np.zeros((len(coords), 4))},
                      thumbnail=np.full(mask.shape + (3,), 200, np.uint8), tissue_mask=mask,
                      attrs={"mask_mpp": 16.0, "mask_method": mask_method})


def _annotation(*boxes):
    """An ASAP file of rectangles (x0, y0, x1, y1), given in level-0 pixels: one tumour rectangle, or ("Exclusion",
    x0, y0, x1, y1) / ("Tumor", ...) tuples."""
    boxes = [("Tumor", *boxes)] if boxes and not isinstance(boxes[0], tuple) else boxes
    body = ""
    for i, (group, x0, y0, x1, y1) in enumerate(boxes):
        pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        coords = "".join(f'<Coordinate Order="{k}" X="{x}" Y="{y}" />' for k, (x, y) in enumerate(pts))
        body += (f'<Annotation Name="A{i}" Type="Polygon" PartOfGroup="{group}"><Coordinates>{coords}</Coordinates>'
                 '</Annotation>')
    return (f'<?xml version="1.0"?><ASAP_Annotations><Annotations>{body}</Annotations>'
            '<AnnotationGroups /></ASAP_Annotations>').encode()


def test_qc_tumour_reads_only_train_tumour_annotations_and_reports_the_missed_lesions(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    c16 = paths.features / "c16"
    mask = np.ones((40, 60), bool)
    for sid in ("normal_001", "test_001", "tumor_001", "tumor_002", "tumor_003"):
        _feature_file(c16 / f"{sid}.h5", mask)
    (c16 / "tumor_004.h5.tmp").write_bytes(b"incomplete")
    requested = []

    def fake_download(key, dest):
        requested.append(key)
        if key.endswith("tumor_003.xml"):
            raise urllib.error.HTTPError(key, 404, "Not Found", None, None)
        payload = _annotation(10, 10, 200, 200) if "tumor_001" in key else _annotation(1000, 600, 1400, 1000)
        return bucket._write_atomic(dest, payload)

    monkeypatch.setattr(bucket, "download_small", fake_download)
    assert cli.main(["qc-tumour"]) == 0
    assert requested == [f"CAMELYON16/annotations/tumor_00{i}.xml" for i in (1, 2, 3)]   # never test_ or normal_
    assert sorted(p.name for p in (paths.qc / "annotations").iterdir()) == ["tumor_001.xml", "tumor_002.xml"]
    out = capsys.readouterr().out
    assert "tumor_003: no annotation file (HTTP 404), skipped" in out
    assert ("2 slides, 2 lesions: 1 missed (tumor_002: 1), 0 unmeasured; min 0.0 % of the tumour area in tiles "
            "(tumor_002)") in out
    assert ("criterion NOT met: 1 lesions missed, 0 unmeasured, 0 inside exclusions and touched by no tile, "
            "1 slides not measured") in out
    assert "inside exclusions (" not in out
    with open(paths.qc / "tumour_coverage.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["slide_id"], r["mask_method"], r["lesions"], r["lesions_missed"], r["lesions_unmeasured"])
            for r in rows] == [("tumor_001", config.MASK_METHOD, "1", "0", "0"),
                               ("tumor_002", config.MASK_METHOD, "1", "1", "0")]
    assert float(rows[0]["pct_in_tiles"]) == 100.0 and float(rows[1]["pct_in_mask"]) == 100.0
    requested.clear()
    assert cli.main(["qc-tumour"]) == 0                       # the annotations on disk are reused
    assert requested == ["CAMELYON16/annotations/tumor_003.xml"]


def test_qc_tumour_meets_its_criterion_only_with_no_lesion_missed_and_none_unmeasured(tmp_path, monkeypatch, capsys):
    """A lesion outside the mask's raster (e.g. after a scale error) is neither missed nor covered: it is counted
    as unmeasured, its slide has no tumour area, and the criterion is not met."""
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    for sid in ("tumor_001", "tumor_002"):
        _feature_file(paths.features / "c16" / f"{sid}.h5", np.ones((40, 60), bool))       # 1920 × 1280 px
    bucket._write_atomic(paths.qc / "annotations" / "tumor_001.xml", _annotation(10, 10, 200, 200))
    bucket._write_atomic(paths.qc / "annotations" / "tumor_002.xml", _annotation(5000, 5000, 5400, 5400))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    assert cli.main(["qc-tumour"]) == 0
    out = capsys.readouterr().out
    assert "2 slides, 2 lesions: 0 missed, 1 unmeasured (tumor_002: 1); min 100.0 % of the tumour area" in out
    assert "no annotated tumour to measure on 1 slides: tumor_002" in out
    assert ("criterion NOT met: 0 lesions missed, 1 unmeasured, 0 inside exclusions and touched by no tile, "
            "1 slides not measured") in out
    with open(paths.qc / "tumour_coverage.csv") as f:
        assert [(r["slide_id"], r["pct_in_tiles"], r["lesions_unmeasured"]) for r in csv.DictReader(f)] == [
            ("tumor_001", "100.00", "0"), ("tumor_002", "nan", "1")]
    (paths.features / "c16" / "tumor_002.h5").unlink()
    assert cli.main(["qc-tumour"]) == 0
    out = capsys.readouterr().out
    assert ("criterion met: all 1 lesions on 1 slides are touched by a kept tile (0 missed, 0 unmeasured, "
            "0 wholly inside exclusions)") in out
    assert "NOT met" not in out


def test_qc_tumour_passes_a_lesion_wholly_inside_exclusions_only_if_a_kept_tile_touches_it(tmp_path, monkeypatch,
                                                                                            capsys):
    """Tumour drawn wholly inside an exclusion, on which the challenge's reference masks disagree, counts as tumour:
    it is reported apart, and fails the criterion when no kept tile touches its own outline."""
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    for sid in ("tumor_001", "tumor_002"):                    # one kept tile each, over level-0 px 0–224
        _feature_file(paths.features / "c16" / f"{sid}.h5", np.ones((40, 60), bool))
    xml = paths.qc / "annotations" / "tumor_002.xml"
    bucket._write_atomic(paths.qc / "annotations" / "tumor_001.xml", _annotation(10, 10, 200, 200))
    bucket._write_atomic(xml, _annotation(("Tumor", 150, 150, 220, 220), ("Tumor", 20, 20, 80, 80),
                                          ("Exclusion", 10, 10, 100, 100)))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    assert cli.main(["qc-tumour"]) == 0
    out = capsys.readouterr().out
    assert "2 slides, 3 lesions: 0 missed, 0 unmeasured; min 100.0 % of the tumour area in tiles" in out
    assert ("1 lesions lie wholly inside exclusions (tumor_002: 1), counted as tumour (the challenge's reference "
            "masks treat such lesions inconsistently): all touched by kept tiles") in out
    assert ("criterion met: all 3 lesions on 2 slides are touched by a kept tile (0 missed, 0 unmeasured, "
            "1 wholly inside exclusions)") in out
    with open(paths.qc / "tumour_coverage.csv") as f:
        assert [(r["slide_id"], r["lesions"], r["lesions_missed"], r["lesions_unmeasured"], r["lesions_excluded"],
                 r["lesions_excluded_missed"]) for r in csv.DictReader(f)] == [
            ("tumor_001", "1", "0", "0", "0", "0"), ("tumor_002", "2", "0", "0", "1", "0")]
    bucket._write_atomic(xml, _annotation(("Tumor", 150, 150, 220, 220), ("Tumor", 1000, 600, 1100, 700),
                                          ("Exclusion", 900, 500, 1200, 800)))          # away from the tile
    assert cli.main(["qc-tumour"]) == 0
    out = capsys.readouterr().out
    assert ("1 lesions lie wholly inside exclusions (tumor_002: 1), counted as tumour (the challenge's reference "
            "masks treat such lesions inconsistently): 1 touched by no kept tile (tumor_002: 1)") in out
    assert ("criterion NOT met: 0 lesions missed, 0 unmeasured, 1 inside exclusions and touched by no tile, "
            "0 slides not measured") in out


def test_qc_tumour_without_train_tumour_slides_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    _feature_file(config.project_paths(tmp_path).features / "c16" / "test_001.h5", np.ones((4, 4), bool))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    assert cli.main(["qc-tumour"]) == 1
    assert "no complete CAMELYON16 train tumour slides" in capsys.readouterr().out


def test_both_qc_commands_refuse_files_made_with_another_tissue_mask_unless_asked(tmp_path, monkeypatch, capsys):
    """The reader rule (features.feature_files): a pilot file (no mask method recorded) or a file of an older mask
    stops the command, so the QC figures never mix two masks; --any-mask is the deliberate exception."""
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    mask = np.ones((40, 60), bool)
    methods = {"tumor_001": config.MASK_METHOD, "tumor_002": None, "tumor_003": "clam_sat8_med7"}
    for sid, method in methods.items():
        _feature_file(paths.features / "c16" / f"{sid}.h5", mask, mask_method=method)
        official = paths.qc / "official_masks" / f"{sid}_tissue.tif"
        official.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(official, mask.astype(np.uint8))
        bucket._write_atomic(paths.qc / "annotations" / f"{sid}.xml", _annotation(10, 10, 200, 200))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    m = config.MASK_METHOD
    for cmd, csv_name in (("qc-tissue", "tissue_dice.csv"), ("qc-tumour", "tumour_coverage.csv")):
        assert cli.main([cmd]) == 1
        err = capsys.readouterr().err
        assert err.startswith("cm: error: ") and err.count("\n") == 1 and "Traceback" not in err
        assert re.search(f"tumor_002.h5: tissue mask not recorded.*tumor_003.h5: tissue mask clam_sat8_med7, not {m}",
                         err)
        assert not (paths.qc / csv_name).exists()
        assert cli.main([cmd, "--any-mask"]) == 0
        out = capsys.readouterr().out
        assert f"warning: tumor_002 was made with the tissue mask none recorded, not {m}: included (--any-mask)" in out
        with open(paths.qc / csv_name) as f:
            assert [(r["slide_id"], r["mask_method"]) for r in csv.DictReader(f)] == [
                ("tumor_001", m), ("tumor_002", "none"), ("tumor_003", "clam_sat8_med7")]
        (paths.qc / csv_name).unlink()
    for sid in ("tumor_002", "tumor_003"):
        (paths.features / "c16" / f"{sid}.h5").unlink()
    assert cli.main(["qc-tumour"]) == 0                               # only current-mask files left: no error
    (paths.features / "c16" / "tumor_001.h5").unlink()
    assert cli.main(["qc-tumour"]) == 1
    assert "no complete CAMELYON16 train tumour slides made with the current tissue mask" in capsys.readouterr().out


def test_qc_tumour_skips_a_slide_with_an_unreadable_annotation_and_measures_the_rest(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    for sid in ("tumor_001", "tumor_002", "tumor_003"):
        _feature_file(paths.features / "c16" / f"{sid}.h5", np.ones((40, 60), bool))
    ann = paths.qc / "annotations"
    bucket._write_atomic(ann / "tumor_001.xml", _annotation(10, 10, 200, 200))
    bucket._write_atomic(ann / "tumor_002.xml", b"<ASAP_Annotations><Annotations>")          # cut short
    bucket._write_atomic(ann / "tumor_003.xml", _annotation(10, 10, 200, 200).replace(b'"Tumor"', b'"Other"'))
    monkeypatch.setattr(bucket, "download_small", lambda key, dest: pytest.fail(f"requested {key}"))
    assert cli.main(["qc-tumour"]) == 0
    out = capsys.readouterr().out
    assert "tumor_002: unreadable annotation (tumor_002.xml: not XML" in out
    assert "tumor_003: unreadable annotation (tumor_003.xml: unknown annotation group 'Other'), skipped" in out
    assert "skipped 2 slides with an unreadable annotation: tumor_002, tumor_003" in out
    with open(paths.qc / "tumour_coverage.csv") as f:
        assert [r["slide_id"] for r in csv.DictReader(f)] == ["tumor_001"]


def test_split_without_the_duplicates_decision_exits_1_and_says_why(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    pids = [f"patient_{k:03d}" for k in range(5)]                 # one centre of 5 patients, one node each
    manifest.write_records(paths.manifest, [manifest.SlideRecord(f"{p}_node_0", "c17", "labelled", 0, p, "k", 1, "",
                                                                 "") for p in pids])
    manifest.write_dicts(paths.sealed / "c17_labels.csv",
                         [{"slide_id": p, "level": "patient", "stage": "pN0", "center": "0"} for p in pids]
                         + [{"slide_id": f"{p}_node_0", "level": "slide", "stage": "negative", "center": "0"}
                            for p in pids])
    assert cli.main(["split"]) == 1
    assert "c17_duplicates.csv is missing" in capsys.readouterr().err
    assert not (paths.docs_data / "c17_split.csv").exists()


def test_split_without_the_labels_file_exits_1_with_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths(tmp_path)
    manifest.write_records(paths.manifest, [manifest.SlideRecord("patient_000_node_0", "c17", "labelled", 0,
                                                                 "patient_000", "k", 1, "", "")])
    assert cli.main(["split"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm split: ") and "missing" in err and err.count("\n") == 1


@pytest.mark.parametrize("cmd, existing", [("adapt", "recal.json"), ("predict", "../predictions/A-raw.csv"),
                                           ("predict", "../predictions/A-raw.json")])
def test_cm_adapt_and_predict_refuse_existing_outputs(tmp_path, monkeypatch, capsys, cmd, existing):
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    (tmp_path / "runs" / "A-raw").mkdir(parents=True)
    out = tmp_path / "runs" / "A-raw" / existing
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("x")
    assert cli.main([cmd, "--arm", "A-raw", "--device", "cpu"]) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and "--force" in err


def test_cm_adapt_rejects_mps_without_mps(tmp_path, monkeypatch, capsys):
    import torch
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert cli.main(["adapt", "--arm", "A-raw", "--device", "mps"]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_cm_adapt_fine_tunes_on_the_device_and_says_the_fitted_logits_are_cpu(tmp_path, monkeypatch, capsys):
    import torch

    from camelyon_mil import adapt
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    calls = []
    monkeypatch.setattr(adapt, "adapt_arm", lambda paths, arm, device: calls.append((arm.name, device)))
    assert cli.main(["adapt", "--arm", "M", "--device", "cpu"]) == 0
    assert calls == [("M", torch.device("cpu"))]
    assert capsys.readouterr().out == ("cm adapt: device cpu for the fine-tuning; device cpu for the logits the "
                                       "recalibrations are fitted on\n")


def test_cm_predict_computes_on_the_cpu_whatever_the_device(tmp_path, monkeypatch, capsys):
    import torch

    from camelyon_mil import predict
    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    calls = []
    monkeypatch.setattr(predict, "predict_arm", lambda paths, arm: calls.append(arm.name))
    assert cli.main(["predict", "--arm", "A-raw", "--device", "mps"]) == 0
    assert capsys.readouterr().out == "cm predict: device cpu (--device mps ignored)\n" and calls == ["A-raw"]
    assert cli.main(["predict", "--arm", "all"]) == 0
    assert capsys.readouterr().out == "cm predict: device cpu\n" and calls[1:] == list(mil.TRAIN_ORDER)
    with pytest.raises(SystemExit):
        cli.main(["predict", "--help"])
    assert "ignored: the frozen predictions are always computed on the CPU" in " ".join(capsys.readouterr().out.split())


def test_cm_predict_refuses_a_missing_slide_the_extraction_did_not_record_with_one_line(frozen_chain, tmp_path,
                                                                                         monkeypatch, capsys):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    (paths.features / "c17" / "patient_020_node_3.h5").unlink()          # a held-out slide, no failure row
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["predict", "--arm", "A-raw", "--force"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm: error: c17-held: 1 of 25 slides have no feature file") and err.count("\n") == 1
    assert "patient_020" not in err


# --- the commands -------------------------------------------------------------------------------------------------

def test_cm_frozen_files_prints_the_paths_only(frozen_chain, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(frozen_chain.root))
    assert cli.main(["frozen-files"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == evaluate.frozen_files(frozen_chain) and "runs/predictions/A-mac.json" in out


def test_cm_frozen_files_refuses_a_broken_chain(frozen_chain, tmp_path, monkeypatch, capsys):
    paths = copy_root(frozen_chain.root, tmp_path / "repo")
    f = paths.runs / "A-raw" / "thresholds.json"
    f.write_text(json.dumps(json.loads(f.read_text()) | {"flagging": 0.5}))
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["frozen-files"]) == 1
    out = capsys.readouterr()
    assert out.out == "" and out.err == ("cm frozen-files: runs/A-raw/thresholds.json: flagging is not what "
                                         "runs/A-raw/oof.csv and the CAMELYON16 training labels give (SAP §6.5)\n")


def test_cm_frozen_files_refuses_an_incomplete_arm(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path, make_stamp=False)
    (paths.runs / "A-mac" / "ft_recal.json").unlink()
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["frozen-files"]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "runs/A-mac/ft_recal.json: missing" in out.err


def test_cm_evaluate_refuses_before_the_gate_with_one_line(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path, make_stamp=False)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["evaluate", "--n-boot", "5"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm evaluate: ") and err.count("\n") == 1


def test_cm_evaluate_runs_once_unless_forced(tmp_path, monkeypatch, capsys):
    paths = evaluation_root(tmp_path)
    monkeypatch.setenv("CM_ROOT", str(paths.root))
    assert cli.main(["evaluate", "--n-boot", "5"]) == 0
    out = capsys.readouterr().out
    assert "H1" in out and "H2" in out and "results.json" in out
    first = json.loads((paths.runs / "results" / "results.json").read_text())
    assert first["rerun"] is False and first["n_boot"] == 5
    assert cli.main(["evaluate", "--n-boot", "5"]) == 1
    err = capsys.readouterr().err
    assert "--force" in err and err.count("\n") == 1
    assert cli.main(["evaluate", "--n-boot", "5", "--force", "a crash in the report step"]) == 0
    again = json.loads((paths.runs / "results" / "results.json").read_text())
    assert again["rerun"] is True and again["rerun_reason"] == "a crash in the report step"
    assert any(d["sap_section"] == "§3.6" for d in again["deviations"])
    assert again["previous_results"] and (paths.root / again["previous_results"] / "results.json").exists()
