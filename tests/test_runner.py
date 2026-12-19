import csv

import numpy as np
import pytest

from camelyon_mil import fetch, runner, store
from camelyon_mil.config import project_paths
from camelyon_mil.manifest import SlideRecord


def _rec(sid, dataset="c16", subset="train", md5="m"):
    return SlideRecord(sid, dataset, subset, 0, sid, f"CAMELYON16/images/{sid}.tif", 1, md5, "")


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


def _complete(path):
    store.write_slide(path, coords0=np.zeros((1, 2)), tile_size0=1.0, mpp0=0.25,
                      features={"phikon_raw": np.zeros((1, 2))}, thumbnail=np.zeros((2, 2, 3), np.uint8),
                      tissue_mask=np.ones((2, 2), bool), attrs={})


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


def test_the_manifest_md5_reaches_the_download_check_and_the_hdf5_attrs(tmp_path):
    (job,) = runner.plan_jobs([_rec("tumor_001", md5="abc123")], project_paths(tmp_path), "c16")
    assert job.md5 == "abc123"
    seen = []

    def fake_prefetch(items):
        for item in items:
            seen.append(item)
            yield item, item.dest

    runner.run_jobs([job], lambda j: {"n_tiles": 1, "tiles_per_s": 1.0}, tmp_path / "f.csv", log=lambda m: None,
                    prefetch_fn=fake_prefetch)
    assert [i.md5 for i in seen] == ["abc123"]
    calls = []

    def fake_extract(path, slide_id, out, encoders, opts, extra_attrs=None):
        calls.append((slide_id, opts.num_workers, opts.with_views, extra_attrs))
        return {}

    runner.extract_job(job, {}, workers=3, extract_fn=fake_extract)
    assert calls == [("tumor_001", 3, True, {"md5": "abc123"})]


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
