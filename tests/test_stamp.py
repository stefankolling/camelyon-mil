import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from camelyon_mil import cli, gitinfo, stamp

GIT = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]
FILES = ["docs/SAP.md", "docs/data/c17_split.csv"]


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *GIT, *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "docs" / "data").mkdir(parents=True)
    (root / "docs" / "SAP.md").write_text("# SAP\n")
    (root / "docs" / "data" / "c17_split.csv").write_text("patient_id,center,role,note\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "x")
    return root


class FakeOts:
    """Stands in for subprocess.run on the ots client; `stamp` writes a proof unless write=False."""

    def __init__(self, write: bool = True):
        self.calls, self.write = [], write

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.write and cmd[-2] == "stamp":
            Path(cmd[-1] + ".ots").write_bytes(b"proof")
        return subprocess.CompletedProcess(cmd, 0, stdout="info text", stderr="")


def test_create_writes_each_files_sha256_and_the_git_commit(repo):
    m = stamp.create(repo, "stamp1", FILES, run_ots=False, now=datetime(2026, 12, 23, tzinfo=UTC))
    assert m == repo / "stamps" / "stamp1" / "MANIFEST.txt"
    header, entries = stamp.parse_manifest(m.read_text())
    assert header["git commit"] == gitinfo.git_head(repo) and header["created"] == "2026-12-23T00:00:00Z"
    assert entries == [(hashlib.sha256((repo / f).read_bytes()).hexdigest(), f) for f in FILES]


def test_a_stamp_is_never_overwritten(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    with pytest.raises(stamp.StampError, match="never overwritten"):
        stamp.create(repo, "stamp1", FILES, run_ots=False)


def test_uncommitted_changes_to_tracked_files_refuse_the_stamp(repo):
    (repo / "docs" / "SAP.md").write_text("# SAP, edited\n")
    with pytest.raises(stamp.StampError, match="uncommitted"):
        stamp.create(repo, "stamp1", FILES, run_ots=False)


def test_a_file_outside_the_repository_or_missing_is_refused(repo, tmp_path):
    (tmp_path / "x").write_text("x")
    with pytest.raises(stamp.StampError, match="outside the repository"):
        stamp.create(repo, "stamp1", [tmp_path / "x"], run_ots=False)
    with pytest.raises(stamp.StampError, match="not a file"):
        stamp.create(repo, "stamp1", ["docs/none.md"], run_ots=False)
    with pytest.raises(stamp.StampError, match="stamp name"):
        stamp.create(repo, "../x", FILES, run_ots=False)
    assert not (repo / "stamps").exists()


def test_an_untracked_file_is_stamped_and_named_in_the_header(repo):
    (repo / "runs").mkdir()
    (repo / "runs" / "model.pt").write_bytes(b"weights")
    text = stamp.create(repo, "stamp2", [*FILES, "runs/model.pt"], run_ots=False).read_text()
    assert "# not in git: runs/model.pt\n" in text
    assert text.endswith(f"{hashlib.sha256(b'weights').hexdigest()}  runs/model.pt\n")


def test_verify_finds_changed_and_missing_files(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    assert stamp.verify(repo, "stamp1") == []
    (repo / "docs" / "SAP.md").write_text("changed")
    (repo / "docs" / "data" / "c17_split.csv").unlink()
    assert stamp.verify(repo, "stamp1") == ["docs/SAP.md: changed since the stamp",
                                            "docs/data/c17_split.csv: missing"]
    with pytest.raises(stamp.StampError, match="no stamp"):
        stamp.verify(repo, "stamp9")


def test_ots_stamps_the_manifest(repo):
    ots = FakeOts()
    m = stamp.create(repo, "stamp1", FILES, runner=ots)
    assert ots.calls == [([*stamp.ots_command(), "stamp", str(m)], {"check": True})]
    assert m.with_name("MANIFEST.txt.ots").read_bytes() == b"proof"


def test_no_proof_is_an_error_and_the_manifest_stays_for_a_retry(repo):
    with pytest.raises(stamp.StampError, match="no proof"):
        stamp.create(repo, "stamp1", FILES, runner=FakeOts(write=False))
    assert (repo / "stamps" / "stamp1" / "MANIFEST.txt").exists()


def test_upgrade_and_info_call_ots_on_the_proof(repo):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    with pytest.raises(stamp.StampError, match="without OpenTimestamps"):
        stamp.upgrade(repo, "stamp1", runner=FakeOts())
    proof = repo / "stamps" / "stamp1" / "MANIFEST.txt.ots"
    proof.write_bytes(b"proof")
    ots = FakeOts()
    assert stamp.upgrade(repo, "stamp1", runner=ots) == 0
    assert stamp.info(repo, "stamp1", runner=ots) == "info text"
    assert [c[0] for c in ots.calls] == [[*stamp.ots_command(), "upgrade", str(proof)],
                                         [*stamp.ots_command(), "info", str(proof)]]


def test_upgrade_and_info_turn_a_missing_ots_into_a_stamp_error(repo, monkeypatch, capsys):
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    (repo / "stamps" / "stamp1" / "MANIFEST.txt.ots").write_bytes(b"proof")

    def missing(cmd, **kw):
        raise FileNotFoundError(2, "No such file or directory: 'ots'")
    for call in (stamp.upgrade, stamp.info):
        with pytest.raises(stamp.StampError, match="ots .* failed .*No such file"):
            call(repo, "stamp1", runner=missing)
    monkeypatch.setenv("CM_ROOT", str(repo))
    monkeypatch.setattr(stamp, "ots_command", lambda: ["/nonexistent/ots"])
    assert cli.main(["stamp-upgrade", "stamp1"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("cm stamp-upgrade: ots upgrade failed") and len(err.splitlines()) == 1


def test_the_cli_stamps_without_ots_and_verifies(repo, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(repo))
    assert cli.main(["stamp", "stamp1", *FILES, "--no-ots"]) == 0
    assert cli.main(["stamp-verify", "stamp1"]) == 0
    assert "every file matches its hash" in capsys.readouterr().out
    (repo / "docs" / "SAP.md").write_text("changed")
    assert cli.main(["stamp-verify", "stamp1"]) == 1
    assert cli.main(["stamp", "stamp1", *FILES, "--no-ots"]) == 1         # never overwritten


def _failing(exc):
    def runner(cmd, **kw):
        raise exc
    return runner


@pytest.mark.parametrize("exc", [
    subprocess.CalledProcessError(1, ["ots", "stamp"]),
    FileNotFoundError(2, "No such file or directory", "ots"),
])
def test_a_failed_ots_call_is_a_recoverable_stamp_error(repo, exc):
    with pytest.raises(stamp.StampError) as info_:
        stamp.create(repo, "stamp1", FILES, runner=_failing(exc))
    message = str(info_.value)
    manifest = repo / "stamps" / "stamp1" / "MANIFEST.txt"
    assert "ots stamp" in message and str(manifest) in message
    assert manifest.exists()
    assert info_.value.__cause__ is exc


def test_the_cli_reports_a_failed_ots_call_in_one_line(repo, monkeypatch, capsys):
    monkeypatch.setenv("CM_ROOT", str(repo))
    monkeypatch.setattr(stamp, "ots_command", lambda: ["/nonexistent/ots"])
    assert cli.main(["stamp", "stamp1", *FILES]) == 1
    err = capsys.readouterr().err
    assert [line for line in err.splitlines() if line.startswith("cm stamp:")] == [
        line for line in err.splitlines() if line]
    assert len(err.splitlines()) == 1 and "ots stamp" in err
    assert (repo / "stamps" / "stamp1" / "MANIFEST.txt").exists()


def test_verify_refuses_a_manifest_entry_outside_the_repository(repo, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    stamp.create(repo, "stamp1", FILES, run_ots=False)
    manifest = repo / "stamps" / "stamp1" / "MANIFEST.txt"
    manifest.write_text(manifest.read_text() + f"{'0' * 64}  ../outside.txt\n"
                        + f"{'0' * 64}  {outside}\n")
    assert stamp.verify(repo, "stamp1") == ["../outside.txt: outside the repository",
                                            f"{outside}: outside the repository"]


def test_a_path_with_a_newline_is_refused_before_anything_is_written(repo):
    (repo / "docs" / "a\nb.txt").write_text("x")
    with pytest.raises(stamp.StampError, match="newline"):
        stamp.create(repo, "stamp1", [*FILES, "docs/a\nb.txt"], run_ots=False)
    assert not (repo / "stamps").exists()
