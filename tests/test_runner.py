import csv
import dataclasses
import functools
import hashlib
import json

import numpy as np
import pytest
import torch
from helpers import StubEncoder, serve_file, synthetic_he, write_pyramid_tiff

from camelyon_mil import extract, fetch, runner, sparse, store
from camelyon_mil.config import MASK_METHOD, project_paths
from camelyon_mil.manifest import SlideRecord


def _rec(sid, dataset="c16", subset="train", md5="m", size=1):
    return SlideRecord(sid, dataset, subset, 0, sid, f"CAMELYON16/images/{sid}.tif", size, md5, "")


def test_plan_jobs_sets_options_by_subset(tmp_path):
    paths = project_paths(tmp_path)
    recs = [_rec("tumor_001"), _rec("test_001", subset="test"),
            _rec("patient_000_node_0", "c17", "labelled")]
    c16 = runner.plan_jobs(recs, paths, "c16")
    assert [j.slide_id for j in c16] == ["test_001", "tumor_001"]
    test_job, train_job = c16
    assert train_job.options.with_views and not train_job.options.keep_jpeg
    assert test_job.options.keep_jpeg and not test_job.options.with_views
    assert train_job.out_path == paths.features / "c16" / "tumor_001.h5"
    assert train_job.url.endswith("/CAMELYON16/images/tumor_001.tif")
    (c17,) = runner.plan_jobs(recs, paths, "c17")
    assert not c17.options.with_views and not c17.options.keep_jpeg


def test_pilot_ids_mixes_the_three_kinds():
    recs = ([_rec(f"normal_{i:03d}") for i in range(20)] + [_rec(f"tumor_{i:03d}") for i in range(20)]
            + [_rec(f"test_{i:03d}", subset="test") for i in range(20)])
    ids = runner.pilot_ids(recs)
    assert len(ids) == 20 and "normal_007" in ids and "tumor_007" in ids and "test_003" in ids
    assert "normal_008" not in ids


def _complete(path, mask_method=MASK_METHOD):
    """A complete feature file, made with the tissue mask mask_method (None: a file that records none)."""
    attrs = {} if mask_method is None else {"mask_method": mask_method}
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 2))}, thumbnail=np.zeros((2, 2, 3), np.uint8),
                      tissue_mask=np.ones((2, 2), bool), attrs=attrs)


def test_run_jobs_skips_done_records_failures_and_cleans_up(tmp_path):
    paths = project_paths(tmp_path)
    recs = [_rec(f"tumor_{i:03d}") for i in range(5)]
    jobs = runner.plan_jobs(recs, paths, "c16")
    _complete(jobs[0].out_path)                                   # already done

    def fake_prefetch(items):
        for item in items:
            if "tumor_002" in item.url:
                yield item, OSError("download failed")
                continue
            item.dest.parent.mkdir(parents=True, exist_ok=True)
            item.dest.write_bytes(b"slide")
            yield item, item.dest

    def fake_extract(job):
        if job.slide_id == "tumor_003":
            raise ValueError("bad slide")
        _complete(job.out_path)
        return {"slide_id": job.slide_id, "n_tiles": 10, "tiles_per_s": 100.0, "seconds": 0.1}

    keep = paths.slides / "tumor_004.tif"
    summary = runner.run_jobs(jobs, fake_extract, paths.logs / "failures.csv", log=lambda *_: None,
                              prefetch_fn=fake_prefetch, keep_ids=frozenset({"tumor_004"}))
    assert (summary.done, summary.skipped, summary.failed) == (2, 1, 2)
    with open(paths.logs / "failures.csv") as f:
        rows = {r["slide_id"]: r["stage"] for r in csv.DictReader(f)}
    assert rows == {"tumor_002": "download", "tumor_003": "extract"}
    assert not (paths.slides / "tumor_001.tif").exists()          # deleted after processing
    assert not (paths.slides / "tumor_003.tif").exists()          # deleted after a failure too
    assert keep.exists()                                          # protected


def test_a_feature_file_made_with_another_tissue_mask_is_moved_aside_and_extracted_again(tmp_path):
    """The pilot files record no mask method (made with the Otsu mask): they leave features/c16 before the run
    fetches anything, so a failed re-extraction cannot leave one there."""
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec(f"tumor_{i:03d}") for i in range(4)], paths, "c16")
    _complete(jobs[0].out_path)                                   # the current mask: done
    _complete(jobs[1].out_path, mask_method="otsu_floor05")       # another mask
    _complete(jobs[2].out_path, mask_method=None)                 # none recorded: from before Task 16
    failures = paths.logs / "failures.csv"
    failures.parent.mkdir(parents=True)
    failures.write_text("slide_id,stage,error,time\ntumor_000,extract,x,t\ntumor_002,extract,x,t\n")
    runner._prune_failures(failures, jobs)
    assert _failure_rows(failures) == [("tumor_002", "extract")]  # tumor_002 is not done: its row stays
    c16 = paths.features / "c16"
    extracted, logs = [], []

    def fake_extract(job):
        assert not job.out_path.exists()                          # the old file left before the extraction
        extracted.append(job.slide_id)
        if job.slide_id == "tumor_002":
            raise ValueError("bad slide")
        _complete(job.out_path)
        return {"n_tiles": 1, "tiles_per_s": 1.0}

    summary = runner.run_jobs(jobs, fake_extract, failures, log=logs.append,
                              prefetch_fn=_scripted_prefetch({}, []))
    assert extracted == ["tumor_001", "tumor_002", "tumor_003"]
    assert (summary.done, summary.skipped, summary.failed) == (2, 1, 1)
    assert (f"tumor_001: extracted again: its tissue mask method changed from otsu_floor05 to {MASK_METHOD}; "
            "the old file is now features/superseded/c16/tumor_001.otsu_floor05.h5") in logs
    assert (f"tumor_002: extracted again: its tissue mask method changed from none recorded to {MASK_METHOD}; "
            "the old file is now features/superseded/c16/tumor_002.unknown.h5") in logs
    assert "3 to do (2 of them for the new tissue mask), 1 already complete" in logs
    assert sorted(p.name for p in c16.iterdir()) == ["tumor_000.h5", "tumor_001.h5", "tumor_003.h5"]   # flat
    assert all(runner.is_done(c16 / f"tumor_00{i}.h5") for i in (0, 1, 3))      # the failed one left nothing
    assert sorted(p.name for p in paths.features.iterdir()) == ["c16", "superseded"]
    old = {p.name: store.read_attrs(p).get("mask_method") for p in (paths.features / "superseded" / "c16").iterdir()}
    assert old == {"tumor_001.otsu_floor05.h5": "otsu_floor05", "tumor_002.unknown.h5": None}
    assert runner.superseded_path(c16 / "x.h5", "a/b c") == paths.features / "superseded" / "c16" / "x.a_b_c.h5"


def test_a_mask_covering_most_of_the_image_gets_a_warning(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec("tumor_001"), _rec("tumor_002")], paths, "c16")
    fraction = {"tumor_001": 0.59, "tumor_002": 0.75}
    logs = []
    runner.run_jobs(jobs, lambda j: {"n_tiles": 1, "tiles_per_s": 1.0, "mask_fraction": fraction[j.slide_id]},
                    paths.logs / "f.csv", log=logs.append, prefetch_fn=_scripted_prefetch({}, []))
    warnings = [m for m in logs if "warning" in m]
    assert warnings == ["[2/2] tumor_002: warning: the tissue mask covers 75 % of the mask-level image (over 60 %): "
                        "check that glass was not taken for tissue (cm qc-tissue precision, the contact sheet)"]


def test_a_slide_superseded_twice_with_the_same_method_keeps_both_old_files(tmp_path):
    paths = project_paths(tmp_path)
    (job,) = runner.plan_jobs([_rec("tumor_001")], paths, "c16")
    superseded = paths.features / "superseded" / "c16"
    logs = []

    def fail(job):
        raise ValueError("bad slide")                             # so the slide is left without a current file

    for n_tiles in (1, 2):                                        # two different files made with the same old mask
        store.write_slide(job.out_path, coords0=np.zeros((n_tiles, 2)), tile_size0=1.0, mpp0=0.25,
                          features={"phikon_raw": np.zeros((n_tiles, 2))}, thumbnail=np.zeros((2, 2, 3), np.uint8),
                          tissue_mask=np.ones((2, 2), bool), attrs={"mask_method": "otsu_floor05"})
        runner.run_jobs([job], fail, paths.logs / "f.csv", log=logs.append, prefetch_fn=_scripted_prefetch({}, []))
    assert sorted(p.name for p in superseded.iterdir()) == ["tumor_001.otsu_floor05.2.h5", "tumor_001.otsu_floor05.h5"]
    assert [len(store.read_coords(superseded / name)[0]) for name in
            ("tumor_001.otsu_floor05.h5", "tumor_001.otsu_floor05.2.h5")] == [1, 2]    # neither overwritten
    assert [m.rsplit("the old file is now ", 1)[1] for m in logs if "the old file is now" in m] == [
        "features/superseded/c16/tumor_001.otsu_floor05.h5", "features/superseded/c16/tumor_001.otsu_floor05.2.h5"]
    assert not job.out_path.exists()


def test_the_manifest_md5_and_size_reach_the_download_check_and_the_hdf5_attrs(tmp_path):
    (job,) = runner.plan_jobs([_rec("tumor_001", md5="abc123", size=2_149_030_366)], project_paths(tmp_path), "c16")
    assert job.md5 == "abc123" and job.size == 2_149_030_366
    seen = []

    def fake_prefetch(items):
        for item in items:
            seen.append(item)
            yield item, item.dest

    runner.run_jobs([job], lambda j: {"n_tiles": 1, "tiles_per_s": 1.0}, tmp_path / "f.csv", log=lambda m: None,
                    prefetch_fn=fake_prefetch)
    assert [(i.md5, i.size) for i in seen] == [("abc123", 2_149_030_366)]
    calls = []

    def fake_extract(path, slide_id, out, encoders, opts, extra_attrs=None):
        calls.append((slide_id, opts.num_workers, opts.with_views, extra_attrs))
        return {}

    runner.extract_job(job, {}, workers=3, extract_fn=fake_extract)      # no sidecar: nothing is claimed
    assert calls == [("tumor_001", 3, True, {"md5": "abc123", "fetch": "unknown", "md5_verified": False})]


def _scripted_prefetch(results, closed):
    """A fake prefetcher: results[slide_id] is the exception to report; other slides download fine."""
    def fake_prefetch(items):
        try:
            for item in items:
                if item.dest.stem in results:
                    yield item, results[item.dest.stem]
                    continue
                item.dest.parent.mkdir(parents=True, exist_ok=True)
                item.dest.write_bytes(b"slide")
                yield item, item.dest
        finally:
            closed.append(True)
    return fake_prefetch


def _failure_rows(path):
    with open(path) as f:
        return [(r["slide_id"], r["stage"]) for r in csv.DictReader(f)]


def test_a_network_outage_stops_the_run_without_blaming_the_slide(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec(f"tumor_{i:03d}") for i in range(5)], paths, "c16")
    closed, extracted, logs = [], [], []

    def fake_extract(job):
        extracted.append(job.slide_id)
        return {"n_tiles": 1, "tiles_per_s": 1.0}

    prefetch = _scripted_prefetch({"tumor_001": fetch.NetworkUnavailable("no data for 1800 s")}, closed)
    with pytest.raises(runner.RunStopped):
        runner.run_jobs(jobs, fake_extract, paths.logs / "failures.csv", log=logs.append, prefetch_fn=prefetch)
    assert extracted == ["tumor_000"]                      # later slides are never extracted
    assert not (paths.logs / "failures.csv").exists()      # no failure row: the slide is not at fault
    assert closed == [True]                                # the prefetcher was closed, cancelling its downloads
    assert "over 30 min" in logs[-2] and "same command resumes" in logs[-2]
    assert logs[-1] == "done 1, skipped 0, failed 0"       # the summary line comes before the stop


def test_three_download_failures_in_a_row_stop_the_run_and_a_download_resets_the_count(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec(f"tumor_{i:03d}") for i in range(8)], paths, "c16")
    err = OSError("No space left on device")
    results = {f"tumor_{i:03d}": err for i in (0, 1, 3, 4, 5)}
    closed, extracted, logs = [], [], []

    def fake_extract(job):
        extracted.append(job.slide_id)
        raise ValueError("bad slide")                      # an extract failure; its download still succeeded

    with pytest.raises(runner.RunStopped, match="3 downloads failed in a row"):
        runner.run_jobs(jobs, fake_extract, paths.logs / "failures.csv", log=logs.append,
                        prefetch_fn=_scripted_prefetch(results, closed))
    assert extracted == ["tumor_002"]
    assert _failure_rows(paths.logs / "failures.csv") == [
        ("tumor_000", "download"), ("tumor_001", "download"), ("tumor_002", "extract"),
        ("tumor_003", "download"), ("tumor_004", "download"), ("tumor_005", "download")]
    assert closed == [True] and logs[-1] == "done 0, skipped 0, failed 6"


def test_plan_jobs_lists_unknown_only_ids(tmp_path):
    recs = [_rec("tumor_001"), _rec("patient_000_node_0", "c17", "labelled")]
    with pytest.raises(ValueError, match="unknown c16 slide IDs: patient_000_node_0, tumor_999"):
        runner.plan_jobs(recs, project_paths(tmp_path), "c16", {"tumor_001", "tumor_999", "patient_000_node_0"})


def test_the_failures_csv_keeps_the_latest_row_of_each_slide_still_incomplete(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec(f"tumor_{i:03d}") for i in range(3)], paths, "c16")
    for j in jobs:
        _complete(j.out_path)
    jobs[0].out_path.unlink()                                    # tumor_000 is still incomplete
    csv_path = paths.logs / "failures.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("slide_id,stage,error,time\n"
                        "tumor_000,download,old,t1\ntumor_001,extract,fixed since,t2\n"
                        "normal_005,download,not in this run,t3\ntumor_000,extract,new,t4\n")
    runner.run_jobs(jobs, lambda j: {"n_tiles": 1, "tiles_per_s": 1.0}, csv_path, log=lambda m: None,
                    prefetch_fn=lambda items: ((i, RuntimeError("offline")) for i in items))
    with open(csv_path) as f:
        rows = [(r["slide_id"], r["error"]) for r in csv.DictReader(f)]
    assert rows[:2] == [("normal_005", "not in this run"), ("tumor_000", "new")]   # pruned at the start
    assert rows[2][0] == "tumor_000" and "offline" in rows[2][1]                 # this run's failure


def test_the_failures_csv_is_removed_when_nothing_is_left(tmp_path):
    paths = project_paths(tmp_path)
    (job,) = runner.plan_jobs([_rec("tumor_001")], paths, "c16")
    _complete(job.out_path)
    csv_path = paths.logs / "failures.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("slide_id,stage,error,time\ntumor_001,extract,fixed since,t\n")
    runner.run_jobs([job], lambda j: {}, csv_path, log=lambda m: None, prefetch_fn=lambda items: (i for i in items))
    assert not csv_path.exists()


def test_ctrl_c_keeps_the_downloaded_slide_and_an_exception_deletes_it(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec("tumor_001"), _rec("tumor_002")], paths, "c16")
    closed = []

    def extract(job):
        raise ValueError("bad slide") if job.slide_id == "tumor_001" else KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.run_jobs(jobs, extract, paths.logs / "f.csv", log=lambda m: None,
                        prefetch_fn=_scripted_prefetch({}, closed))
    assert not jobs[0].local_path.exists()                        # failed with an Exception: deleted
    assert jobs[1].local_path.read_bytes() == b"slide"            # interrupted: kept for the rerun
    assert closed == [True]


def test_extract_job_adds_the_sidecar_attrs(tmp_path):
    (job,) = runner.plan_jobs([_rec("tumor_001", md5="abc123")], project_paths(tmp_path), "c16")
    job.local_path.parent.mkdir(parents=True)
    job.local_path.write_bytes(b"slide")
    side = {"fetch": "range", "size": 5, "etag": '"e1"', "bytes_fetched": 3, "n_requests": 2, "fraction": 0.6,
            "region_tiles": 8, "allow_upsampling": False, "mask_method": MASK_METHOD, "md5_verified": False}
    sparse.sidecar_path(job.local_path).write_text(json.dumps(side))
    seen = []

    def fake_extract(path, slide_id, out, encoders, opts, extra_attrs=None):
        seen.append(extra_attrs)
        return {}

    runner.extract_job(job, {}, workers=0, extract_fn=fake_extract)
    assert seen == [{"md5": "abc123", "fetch": "range", "md5_verified": False, "bytes_fetched": 3, "etag": '"e1"',
                     "fetch_fraction": 0.6}]
    side = {"fetch": "whole", "md5_verified": True, "fallback_reason": "level 2 matches 0 pages"}
    sparse.sidecar_path(job.local_path).write_text(json.dumps(side))
    runner.extract_job(job, {}, workers=0, extract_fn=fake_extract)
    assert seen[-1] == {"md5": "abc123", "fetch": "whole", "md5_verified": True,
                        "fallback_reason": "level 2 matches 0 pages"}


def test_extract_job_refuses_a_copy_planned_for_other_regions(tmp_path):
    (job,) = runner.plan_jobs([_rec("tumor_001")], project_paths(tmp_path), "c16")
    job.local_path.parent.mkdir(parents=True)
    job.local_path.write_bytes(b"slide")
    sparse.sidecar_path(job.local_path).write_text(json.dumps(
        {"fetch": "range", "region_tiles": job.options.region_tiles + 1, "allow_upsampling": False,
         "mask_method": MASK_METHOD}))
    with pytest.raises(sparse.FetchPlanMismatch, match="tumor_001.tif was fetched for region_tiles=9"):
        runner.extract_job(job, {}, workers=0, extract_fn=lambda *a, **k: pytest.fail("extracted anyway"))


def test_each_slide_is_fetched_with_its_own_options_and_a_kept_one_whole():
    opts = extract.ExtractOptions(region_tiles=4, allow_upsampling=True)
    job = runner.SlideJob("tumor_001", "u", "m", None, None, opts)
    assert runner.fetch_options(job, "range") == {"whole": False, "region_tiles": 4, "allow_upsampling": True}
    assert runner.fetch_options(job, "whole")["whole"] is True
    assert runner.fetch_options(job, "range", frozenset({"tumor_001"}))["whole"] is True
    with pytest.raises(ValueError, match="fetch mode 'sparse'"):
        runner.fetch_options(job, "sparse")


@pytest.mark.parametrize("mode", ["range", "whole"])
def test_a_run_fetches_sparse_copies_planned_for_the_job_and_the_kept_slide_whole(tmp_path, monkeypatch, mode):
    """The real prefetcher and fetch_slide against a local server: the kept slide is downloaded whole, MD5 checked,
    and stays on disk; the other is a sparse copy planned with its job's region_tiles, and is deleted."""
    monkeypatch.setattr(sparse, "_BLOCK", 16 << 10)                # a 1 MB slide: else one block is all of it
    src = write_pyramid_tiff(tmp_path / "src.tif", synthetic_he(1536, 2048, seed=2), 0.25)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec("tumor_001", md5=md5, size=src.stat().st_size),
                             _rec("tumor_108", md5=md5, size=src.stat().st_size)], paths, "c16")
    seen = {}
    with serve_file(src) as (url, _):
        jobs = [dataclasses.replace(j, url=url, options=dataclasses.replace(j.options, region_tiles=4))
                for j in jobs]

        def extract_fn(job):
            seen[job.slide_id] = (sparse.read_sidecar(job.local_path), job.local_path.read_bytes() == src.read_bytes())
            return {"n_tiles": 1, "tiles_per_s": 1.0}

        runner.run_jobs(jobs, extract_fn, paths.logs / "f.csv", log=lambda m: None,
                        keep_ids=frozenset({"tumor_108"}), fetch_mode=mode)
    side, whole = seen["tumor_108"]
    assert whole and side == {"fetch": "whole", "md5_verified": True}
    side, whole = seen["tumor_001"]
    if mode == "range":
        assert not whole and side["fetch"] == "range" and side["region_tiles"] == 4
    else:
        assert whole and side == {"fetch": "whole", "md5_verified": True}
    assert jobs[1].local_path.read_bytes() == src.read_bytes() and not jobs[0].local_path.exists()
    assert not sparse.sidecar_path(jobs[1].local_path).exists()


def test_a_sparse_copy_extracts_through_extract_job_with_its_fetch_attrs(tmp_path, monkeypatch):
    monkeypatch.setattr(sparse, "_BLOCK", 16 << 10)
    src = write_pyramid_tiff(tmp_path / "src.tif", synthetic_he(1536, 2048, seed=2), 0.25)
    (job,) = runner.plan_jobs([_rec("tumor_001", md5="abc")], project_paths(tmp_path), "c16")
    job = dataclasses.replace(job, options=dataclasses.replace(job.options, region_tiles=4, with_views=False))
    with serve_file(src) as (url, _):
        sparse.fetch_slide(url, job.local_path, **runner.fetch_options(job, "range"))
    runner.extract_job(job, {"phikon": StubEncoder()}, workers=0,
                       extract_fn=functools.partial(extract.extract_slide, device=torch.device("cpu")))
    attrs = store.read_attrs(job.out_path)
    assert (attrs["md5"], attrs["fetch"], attrs["md5_verified"], attrs["etag"]) == ("abc", "range", False, '"etag-1"')
    assert 0 < attrs["fetch_fraction"] < 1 and attrs["bytes_fetched"] < src.stat().st_size


def test_the_fetch_attrs_never_collide_with_the_core_attrs():
    assert not (set(sparse._SIDECAR_ATTRS.values()) | {"md5"}) & extract.CORE_ATTRS


def test_the_sidecar_is_deleted_with_the_slide_and_alone_for_a_kept_slide(tmp_path):
    paths = project_paths(tmp_path)
    jobs = runner.plan_jobs([_rec(f"tumor_{i:03d}") for i in range(4)], paths, "c16")

    def prefetch(items):
        for item in items:
            item.dest.parent.mkdir(parents=True, exist_ok=True)
            item.dest.write_bytes(b"slide")
            sparse.sidecar_path(item.dest).write_text('{"fetch": "range"}')
            yield item, item.dest

    def extract_fn(job):
        if job.slide_id == "tumor_001":
            raise ValueError("bad slide")
        if job.slide_id == "tumor_003":
            raise KeyboardInterrupt
        return {"n_tiles": 1, "tiles_per_s": 1.0}

    with pytest.raises(KeyboardInterrupt):
        runner.run_jobs(jobs, extract_fn, paths.logs / "f.csv", log=lambda m: None, prefetch_fn=prefetch,
                        keep_ids=frozenset({"tumor_002"}))
    side = [sparse.sidecar_path(j.local_path).exists() for j in jobs]
    slides = [j.local_path.exists() for j in jobs]
    assert side == [False, False, False, True]            # done, failed, kept: gone; interrupted: kept
    assert slides == [False, False, True, True]           # the kept slide stays, without its sidecar
