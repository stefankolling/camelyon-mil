import concurrent.futures as cf
import contextlib
import csv
import json

import numpy as np
import openslide
import pytest
from helpers import serve, serve_file, synthetic_he, write_pyramid_tiff

from camelyon_mil import bucket, cli, config, fetch, probe, slide, sparse, tissue
from camelyon_mil.manifest import SlideRecord


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(sparse, "_BLOCK", 16 * 1024)    # as in tests/test_sparse.py: a synthetic slide is small


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return write_pyramid_tiff(tmp_path_factory.mktemp("src") / "s.tif", synthetic_he(3072, 4096, seed=3), 0.25)


def _failed(out):
    with open(out / "failures.csv") as f:
        return [r["slide_id"] for r in csv.DictReader(f)]


def _rec(sid, size, dataset="c17", center=2):
    return SlideRecord(sid, dataset, "labelled", center, "patient_000", f"CAMELYON17/images/{sid}.tif", size, "", "")


def test_a_coarse_probe_keeps_the_mask_level_image_and_mask_of_the_whole_file(src, tmp_path):
    out = tmp_path / "probe"
    with serve_file(src) as (url, _):
        info = probe.probe_slide(_rec("patient_000_node_0", src.stat().st_size), out, coarse=True, url=url)
    with contextlib.closing(slide.open_slide(src)) as r:
        want_thumb, want_mpp = tissue.mask_level_image(r)
    thumb, mask = probe.load_image(out, "patient_000_node_0")
    assert np.array_equal(thumb, want_thumb)                      # the same pixels as from the whole file
    assert np.array_equal(mask, tissue.tissue_mask(want_thumb))
    j = json.loads((out / "patient_000_node_0.json").read_text())
    assert j == info and j["probe_version"] == probe.PROBE_VERSION and j["thumb"] is True
    assert j["coarse_reason"] is None and j["mask_method"] == config.MASK_METHOD
    assert j["mask_mpp"] == pytest.approx(want_mpp) and j["mask_fraction"] == pytest.approx(float(mask.mean()))
    assert j["metadata"]["vendor"] == "generic-tiff" and j["mpp0"] == pytest.approx(0.25)
    assert len(j["pages"]) == 4 and all(p["compression"] == 7 and "jpegtables" in p for p in j["pages"])
    assert j["pages"][0]["tile"] == [256, 256] and j["size"] == src.stat().st_size
    assert 0 < j["bytes_fetched"] < j["size"] / 2
    assert not list((out / ".parts").glob("*"))                   # the sparse copy is gone


def test_a_metadata_probe_writes_no_image(src, tmp_path):
    with serve_file(src) as (url, _):
        coarse = probe.probe_slide(_rec("a", src.stat().st_size), tmp_path / "c", coarse=True, url=url)
        meta = probe.probe_slide(_rec("a", src.stat().st_size, "c16", 0), tmp_path / "m", coarse=False, url=url)
    assert meta["thumb"] is False and meta["coarse_reason"] is None and "mask_fraction" not in meta
    assert not (tmp_path / "m" / "a.npz").exists()
    assert meta["bytes_fetched"] < coarse["bytes_fetched"]
    assert meta["metadata"]["vendor"] == "generic-tiff" and meta["pages"] == coarse["pages"]


def test_a_level_not_in_jpeg_is_recorded_and_gets_no_image(tmp_path):
    src = write_pyramid_tiff(tmp_path / "z.tif", synthetic_he(1536, 2048, seed=2), 0.25, compression="zlib")
    with serve_file(src) as (url, _):
        info = probe.probe_slide(_rec("z", src.stat().st_size), tmp_path / "p", coarse=True, url=url)
    assert "compression" in info["coarse_reason"] and info["thumb"] is False
    assert not (tmp_path / "p" / "z.npz").exists()


def test_redo_no_image_probes_again_only_the_slides_whose_json_holds_no_image(src, tmp_path):
    zsrc = write_pyramid_tiff(tmp_path / "z.tif", synthetic_he(1536, 2048, seed=2), 0.25, compression="zlib")
    out = tmp_path / "p"
    good, zl = _rec("good", src.stat().st_size), _rec("zl", zsrc.stat().st_size)
    with serve_file(src) as (url, st), serve_file(zsrc) as (zurl, zst):
        urls = {"good": url, "zl": zurl}

        def run(**kw):
            return probe.run_probe([good, zl], out, coarse=True, jobs=1, url_for=lambda r: urls[r.slide_id],
                                   log=lambda m: None, **kw)
        assert run().done == 2
        gets, zgets = st.gets, zst.gets
        assert (run().done, st.gets, zst.gets) == (0, gets, zgets)             # done: skipped, as before
        s = run(redo_no_image=True)
        assert (s.done, s.skipped, st.gets, zst.gets > zgets) == (1, 1, gets, True)   # only the no-image slide
    assert probe.is_probed(out, "good", coarse=True) and (out / "good.npz").exists()


def test_drop_no_image_leaves_slides_with_an_image_and_metadata_probes(tmp_path):
    out = tmp_path
    for sid, body in (("a", {"coarse": True, "thumb": False, "coarse_reason": "compression 8"}),
                      ("b", {"coarse": True, "thumb": True, "coarse_reason": None}),
                      ("c", {"coarse": False, "thumb": False, "coarse_reason": None}),
                      ("d", {"coarse": True, "thumb": False, "coarse_reason": None})):
        (out / f"{sid}.json").write_text(json.dumps(body))
    (out / "a.npz").write_bytes(b"x")
    assert probe.drop_no_image([_rec(s, 1) for s in "abcde"], out) == ["a"]    # "e" has no JSON at all
    assert sorted(p.name for p in out.iterdir()) == ["b.json", "c.json", "d.json"]


def test_cm_probe_has_a_redo_no_image_flag():
    assert cli.build_parser().parse_args(["probe", "--set", "c17", "--redo-no-image"]).redo_no_image is True
    assert cli.build_parser().parse_args(["probe", "--set", "c17"]).redo_no_image is False


def test_a_probe_image_made_with_another_tissue_mask_is_refused(tmp_path):
    for sid, method in (("ok", config.MASK_METHOD), ("old", "clam-v0"), ("none", None)):
        np.savez_compressed(tmp_path / f"{sid}.npz", thumb=np.zeros((4, 4, 3), np.uint8), mask=np.zeros((4, 4), bool))
        (tmp_path / f"{sid}.json").write_text(json.dumps({"thumb": True, "mask_method": method}))
    (tmp_path / "noimg.json").write_text(json.dumps({"thumb": False, "mask_method": None}))
    assert probe.load_image(tmp_path, "ok")[0].shape == (4, 4, 3)
    probe.check_mask_method(tmp_path, "noimg")                     # no image: nothing to refuse
    with pytest.raises(probe.ProbeMaskError, match="clam-v0"):
        probe.load_image(tmp_path, "old")
    with pytest.raises(probe.ProbeMaskError, match="not recorded"):
        probe.load_image(tmp_path, "none")


def test_run_probe_skips_done_slides_and_keeps_the_failed_ones_row(src, tmp_path):
    out = tmp_path / "p"
    good, bad = _rec("good", src.stat().st_size), _rec("bad", 64)
    with serve_file(src) as (url, st), serve(b"not a tiff" * 6 + b"xxxx", name="bad.tif") as (bad_url, _):
        urls = {"good": url, "bad": bad_url}
        s1 = probe.run_probe([good, bad], out, coarse=True, jobs=2, url_for=lambda r: urls[r.slide_id],
                             log=lambda m: None)
        gets = st.gets
        s2 = probe.run_probe([good], out, coarse=True, jobs=2, url_for=lambda r: urls[r.slide_id],
                             log=lambda m: None)
        assert st.gets == gets                                    # the done slide is not fetched again
    assert (s1.done, s1.skipped, s1.failed, s1.stopped) == (1, 0, 1, False)
    assert (s2.done, s2.skipped, s2.failed) == (0, 1, 0)
    assert _failed(out) == ["bad"]                                # still not probed, its last attempt failed: kept
    assert probe.is_probed(out, "good", coarse=True) and not probe.is_probed(out, "bad", coarse=True)


def test_a_failure_is_listed_in_failures_csv(tmp_path):
    out = tmp_path / "p"
    with serve(b"not a tiff" * 7, name="bad.tif") as (bad_url, _):
        s = probe.run_probe([_rec("bad", 70)], out, coarse=True, url_for=lambda r: bad_url, log=lambda m: None)
    with open(out / "failures.csv") as f:
        rows = list(csv.DictReader(f))
    assert s.failed == 1 and [r["slide_id"] for r in rows] == ["bad"] and rows[0]["error"]
    assert not (out / "bad.json").exists()
    assert not list((out / ".parts").glob("*"))


def test_a_network_outage_stops_the_run(src, tmp_path):
    policy = fetch.NetPolicy(max_outage_s=0.0)                    # the first failed HEAD is over budget
    recs = [_rec(i, src.stat().st_size) for i in "abc"]
    with serve_file(src, fail_heads=10**6) as (url, st):
        s = probe.run_probe(recs, tmp_path / "p", coarse=True, jobs=1, url_for=lambda r: url, policy=policy,
                            log=lambda m: None)
    assert s.stopped and s.done == 0 and s.failed == 0
    assert _failed(tmp_path / "p") == [] and st.heads == 1
    assert (tmp_path / "p" / "failures.csv").read_text().splitlines() == ["slide_id,error"]
    assert s.stop_reason == "network"


def test_failures_csv_keeps_the_rows_of_slides_not_attempted_and_drops_those_probed(src, tmp_path):
    out = tmp_path / "p"
    out.mkdir()
    (out / "failures.csv").write_text("slide_id,error\ngood,old\nstale,old\nother,old\n")
    with serve_file(src) as (url, _):
        probe.run_probe([_rec("good", src.stat().st_size)], out, coarse=True, url_for=lambda r: url,
                        log=lambda m: None)
    assert _failed(out) == ["other", "stale"]                     # "good" is probed now


def test_three_bucket_failures_in_a_row_stop_the_run(src, tmp_path):
    out, logged = tmp_path / "p", []
    recs = [_rec(f"bad{i}", src.stat().st_size) for i in range(4)]
    with contextlib.ExitStack() as stack:
        served = {r.slide_id: stack.enter_context(serve_file(src, not_found=lambda a, b: True)) for r in recs}
        s = probe.run_probe(recs, out, coarse=True, jobs=1, url_for=lambda r: served[r.slide_id][0],
                            log=logged.append)
        heads = [served[r.slide_id][1].heads for r in recs]
    assert (s.failed, s.done, s.stopped, s.stop_reason) == (3, 0, True, "failures in a row")
    assert heads == [1, 1, 1, 0]                                  # the fourth was never asked for
    assert any(m.startswith("stopping after 3 failures in a row") for m in logged)
    assert _failed(out) == ["bad0", "bad1", "bad2"]


def test_slides_that_are_not_tiffs_are_listed_but_never_stop_the_run(src, tmp_path):
    out = tmp_path / "p"
    recs = [_rec(f"bad{i}", 70) for i in range(4)] + [_rec("good", src.stat().st_size)]
    with contextlib.ExitStack() as stack:
        served = {r.slide_id: stack.enter_context(serve(b"not a tiff" * 7, name="b.tif")) for r in recs[:4]}
        served["good"] = stack.enter_context(serve_file(src))
        s = probe.run_probe(recs, out, coarse=True, jobs=1, url_for=lambda r: served[r.slide_id][0],
                            log=lambda m: None)
    assert (s.failed, s.done, s.stopped) == (4, 1, False)


def test_a_rerun_tries_the_slides_that_failed_before_after_the_others(src, tmp_path):
    out = tmp_path / "p"
    out.mkdir()
    (out / "failures.csv").write_text("slide_id,error\nfirst,old\n")
    size, order = src.stat().st_size, []
    recs = [_rec("first", size), _rec("second", size), _rec("third", size)]
    with serve_file(src) as (url, _):
        probe.run_probe(recs, out, coarse=False, jobs=1, url_for=lambda r: (order.append(r.slide_id), url)[1],
                        log=lambda m: None)
    assert order == ["second", "third", "first"]


def test_a_slide_cancelled_by_a_stop_keeps_its_old_failures_row(src, tmp_path):
    out = tmp_path / "p"
    out.mkdir()
    (out / "failures.csv").write_text("slide_id,error\nb,old\n")
    policy = fetch.NetPolicy(max_outage_s=0.0)
    with serve_file(src, fail_heads=10**6) as (url, _):
        s = probe.run_probe([_rec("a", src.stat().st_size), _rec("b", src.stat().st_size)], out, coarse=True,
                            jobs=1, url_for=lambda r: url, policy=policy, log=lambda m: None)
    assert (s.stopped, s.stop_reason) == (True, "network") and _failed(out) == ["b"]


def test_an_unreadable_failures_csv_is_started_afresh(tmp_path):
    out, logged = tmp_path / "p", []
    out.mkdir()
    (out / "failures.csv").write_bytes(b"\xff\xfe\x00garbage")
    probe.run_probe([], out, coarse=True, log=logged.append)
    assert _failed(out) == [] and any("unreadable" in m for m in logged)


def test_ctrl_c_propagates_cleans_up_and_writes_failures_csv(src, tmp_path):
    out = tmp_path / "p"
    size = src.stat().st_size

    def log(m):
        raise KeyboardInterrupt

    with serve_file(src) as (url, st), pytest.raises(KeyboardInterrupt):
        probe.run_probe([_rec(i, size) for i in "abc"], out, coarse=True, jobs=1, url_for=lambda r: url, log=log)
    assert not list((out / ".parts").glob("*")) and (out / "failures.csv").exists()
    assert st.heads < 3                                           # the third slide was never started


def test_a_slide_openslide_cannot_open_keeps_its_pages_and_the_reason(src, tmp_path, monkeypatch):
    def refuse(path):
        raise openslide.OpenSlideError("refused")

    monkeypatch.setattr(slide, "open_slide", refuse)
    with serve_file(src) as (url, _):
        c = probe.probe_slide(_rec("o", src.stat().st_size), tmp_path / "c", coarse=True, url=url)
        m = probe.probe_slide(_rec("o", src.stat().st_size), tmp_path / "m", coarse=False, url=url)
    assert len(c["pages"]) == 4 and "refused" in c["open_error"] and "refused" in c["coarse_reason"]
    assert c["thumb"] is False and "metadata" not in c
    assert len(m["pages"]) == 4 and "refused" in m["open_error"] and m["coarse_reason"] is None
    assert (tmp_path / "c" / "o.json").exists() and not list((tmp_path / "c" / ".parts").glob("*"))


def test_a_stale_parts_directory_is_removed(src, tmp_path):
    out = tmp_path / "p"
    (out / ".parts").mkdir(parents=True)
    (out / ".parts" / "old.tif.part").write_bytes(b"x")
    probe.run_probe([], out, coarse=True, log=lambda m: None)
    assert not (out / ".parts").exists()


def test_a_metadata_json_is_not_a_coarse_probe_but_serves_one_the_other_way(src, tmp_path):
    out = tmp_path / "p"
    with serve_file(src) as (url, _):
        probe.probe_slide(_rec("a", src.stat().st_size), out, coarse=False, url=url)
    assert probe.is_probed(out, "a", coarse=False) and not probe.is_probed(out, "a", coarse=True)
    with serve_file(src) as (url, _):
        probe.probe_slide(_rec("a", src.stat().st_size), out, coarse=True, url=url)
    assert probe.is_probed(out, "a", coarse=True) and probe.is_probed(out, "a", coarse=False)


def test_cm_probe_exit_codes_and_only(src, tmp_path, monkeypatch):
    from camelyon_mil.manifest import write_records

    monkeypatch.setenv("CM_ROOT", str(tmp_path))
    paths = config.project_paths()
    size = src.stat().st_size
    good = _rec("patient_000_node_0", size)
    good = SlideRecord(*(good.slide_id, "c17", "labelled", 2, "patient_000", "good.tif", size, "", ""))
    write_records(paths.manifest, [good])
    with serve_file(src) as (url, _):
        monkeypatch.setattr(bucket, "BUCKET_URL", url.rsplit("/", 1)[0] + "/")
        assert cli.main(["probe", "--set", "c17"]) == 0
        assert (paths.qc / "probe" / "c17" / "patient_000_node_0.json").exists()
        with pytest.raises(SystemExit) as e:
            cli.main(["probe", "--set", "c17", "--only", "nope"])
        assert e.value.code == 2
        bad = SlideRecord("patient_001_node_0", "c17", "labelled", 2, "patient_001", "bad.tif", size, "", "")
        write_records(paths.manifest, [good, bad])
    with serve(b"x" * size, name="bad.tif") as (burl, _):
        monkeypatch.setattr(bucket, "BUCKET_URL", burl.rsplit("/", 1)[0] + "/")
        assert cli.main(["probe", "--set", "c17"]) == 1


def test_an_old_probe_version_or_a_lost_image_is_not_done(src, tmp_path):
    out = tmp_path / "p"
    with serve_file(src) as (url, _):
        probe.probe_slide(_rec("a", src.stat().st_size), out, coarse=True, url=url)
    j = json.loads((out / "a.json").read_text())
    (out / "a.json").write_text(json.dumps({**j, "probe_version": 0}))
    assert not probe.is_probed(out, "a", coarse=True)
    (out / "a.json").write_text(json.dumps(j))
    (out / "a.npz").unlink()
    assert not probe.is_probed(out, "a", coarse=True)             # a coarse probe needs its image
    assert probe.is_probed(out, "a", coarse=False)


def test_a_failing_slide_of_the_last_run_neither_counts_nor_stops_the_run(tmp_path, src):
    out = tmp_path / "p"
    size = src.stat().st_size
    bad = [_rec(f"bad{i}", size) for i in range(3)]
    with contextlib.ExitStack() as stack:
        served = {r.slide_id: stack.enter_context(serve_file(src, not_found=lambda a, b: True)) for r in bad}
        served["good"] = stack.enter_context(serve_file(src))
        urls = {k: v[0] for k, v in served.items()}
        s1 = probe.run_probe(bad, out, coarse=True, jobs=1, url_for=lambda r: urls[r.slide_id], log=lambda m: None)
        assert (s1.failed, s1.stopped) == (3, True)
        s2 = probe.run_probe([*bad, _rec("good", size)], out, coarse=True, jobs=1,
                             url_for=lambda r: urls[r.slide_id], log=lambda m: None)
    assert (s2.done, s2.failed, s2.stopped) == (1, 3, False)
    assert _failed(out) == ["bad0", "bad1", "bad2"]


def test_failures_finished_during_ctrl_c_are_recorded(tmp_path, monkeypatch):
    def fake_probe(r, out_dir, **kw):
        if r.slide_id.startswith("bad"):
            raise ValueError(f"content {r.slide_id}")
        if r.slide_id == "net":
            raise fetch.DownloadCancelled("x")
        return {"bytes_fetched": 1, "size": 1}

    def fake_as_completed(fs):
        cf.wait(fs)                                               # every future finished, none seen by the loop
        raise KeyboardInterrupt
        yield                                                     # pragma: no cover

    monkeypatch.setattr(probe, "probe_slide", fake_probe)
    monkeypatch.setattr(probe, "as_completed", fake_as_completed)
    out = tmp_path / "p"
    out.mkdir()
    (out / "failures.csv").write_text("slide_id,error\nbad1,old\nnet,old\nother,old\n")
    logged = []
    with pytest.raises(KeyboardInterrupt):
        probe.run_probe([_rec(i, 1) for i in ("bad1", "bad2", "good", "net")], out, coarse=False, jobs=2,
                        url_for=lambda r: "u", log=logged.append)
    with open(out / "failures.csv") as f:
        rows = {r["slide_id"]: r["error"] for r in csv.DictReader(f)}
    assert rows["bad1"] == "ValueError('content bad1')" and rows["bad2"] == "ValueError('content bad2')"
    assert rows["net"] == "old" and rows["other"] == "old"
    assert sum("failed" in m for m in logged) == 2


def test_a_content_failure_neither_counts_nor_resets_the_breaker(tmp_path, monkeypatch):
    seen = []

    def fake_probe(r, out_dir, **kw):
        seen.append(r.slide_id)
        if r.slide_id.startswith("bk"):
            raise fetch.BadResponse("x")
        if r.slide_id.startswith("ct"):
            raise ValueError("not a tiff")
        return {"bytes_fetched": 1, "size": 1}

    monkeypatch.setattr(probe, "probe_slide", fake_probe)
    recs = [_rec(i, 1) for i in ["bk0", "bk1", "ct0", "ct1", "bk2", "g0"]]
    s = probe.run_probe(recs, tmp_path / "p", coarse=False, jobs=1, url_for=lambda r: "u", log=lambda m: None)
    assert (s.failed, s.done, s.stopped, s.stop_reason) == (5, 0, True, "failures in a row")
    assert seen == ["bk0", "bk1", "ct0", "ct1", "bk2"]


def test_a_failures_csv_with_a_field_over_the_csv_limit_is_started_afresh(tmp_path):
    out, logged = tmp_path / "p", []
    out.mkdir()
    (out / "failures.csv").write_text('slide_id,error\n"a","' + "x" * (csv.field_size_limit() + 10) + '"\n')
    probe.run_probe([], out, coarse=True, log=logged.append)         # raises csv.Error when read
    assert _failed(out) == [] and any("unreadable" in m and "Error" in m for m in logged)
