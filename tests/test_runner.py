import csv

import numpy as np

from camelyon_mil import runner, store
from camelyon_mil.config import project_paths
from camelyon_mil.manifest import SlideRecord


def _rec(sid, dataset="c16", subset="train"):
    return SlideRecord(sid, dataset, subset, 0, sid, f"CAMELYON16/images/{sid}.tif", 1, "m", "")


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
