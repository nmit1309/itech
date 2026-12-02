"""3.5c fix of the 3.5b "-dirty" record: git state is taken before the output dir exists, and the dir is gitignored."""

import subprocess
from pathlib import Path

import pytest

from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _repo(tmp_path, ignore="out/\n"):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(ignore)
    (tmp_path / "f.txt").write_text("x")
    subprocess.run(GIT + ["-C", str(tmp_path), "add", "."], check=True)
    subprocess.run(GIT + ["-C", str(tmp_path), "commit", "-q", "-m", "x"], check=True)
    return tmp_path


def test_snapshot_is_clean_and_tree_stays_clean_after_writing(tmp_path):
    repo = _repo(tmp_path)
    snap = wb.prepare_output_dir(repo / "out" / "run1", repo)
    assert snap["dirty"] is False and len(snap["commit"]) == 40
    (repo / "out" / "run1" / "metrics.csv").write_text("a,b\n")
    # writing results must not flip the state that a later check (or a queue) would read
    assert wb.git_snapshot(repo)["dirty"] is False


def test_refuses_output_dir_that_git_would_track(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(RuntimeError, match="not gitignored"):
        wb.prepare_output_dir(repo / "tracked_out", repo)
    assert not (repo / "tracked_out").exists()


def test_refuses_dirty_tree_and_existing_dir(tmp_path):
    repo = _repo(tmp_path)
    (repo / "out" / "old").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        wb.prepare_output_dir(repo / "out" / "old", repo)
    (repo / "g.txt").write_text("y")
    with pytest.raises(RuntimeError, match="clean commit"):
        wb.prepare_output_dir(repo / "out" / "new", repo)
    assert not (repo / "out" / "new").exists()
    snap = wb.prepare_output_dir(repo / "out" / "new2", repo, require_clean=False)
    assert snap["dirty"] is True and snap["state"].endswith("-dirty")


def test_snapshot_taken_before_dir_creation_even_if_dir_were_tracked(tmp_path):
    """The 3.5b bug: state read after mkdir of a non-ignored dir with a file in it reads -dirty."""
    repo = _repo(tmp_path, ignore="")
    before = wb.git_snapshot(repo)
    (repo / "res").mkdir()
    (repo / "res" / "x.csv").write_text("1")
    assert before["dirty"] is False and wb.git_snapshot(repo)["dirty"] is True


def test_project_output_dirs_are_ignored():
    for d in ("outputs/rescore/x", "outputs/3.5c/x", "outputs/3.5b_v2/x", "outputs/3d0/x", "data/external/pbp/x"):
        assert wb.is_git_ignored(ROOT / d, ROOT), d
