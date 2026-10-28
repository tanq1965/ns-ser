import subprocess

import pytest

from evaluation.prereg_gate import require_prereg_commit


def _git(repo_root, *args):
    subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True, text=True)


def _init_repo(repo_root):
    _git(repo_root, "init", "-q")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")


def test_require_prereg_commit_raises_when_never_committed(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("content", encoding="utf-8")
    # KHÔNG commit.

    with pytest.raises(RuntimeError):
        require_prereg_commit(tmp_path, filename="docs/prereg.md")


def test_require_prereg_commit_returns_hash_when_committed(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("content", encoding="utf-8")
    _git(tmp_path, "add", "docs/prereg.md")
    _git(tmp_path, "commit", "-q", "-m", "add prereg")

    commit_hash = require_prereg_commit(tmp_path, filename="docs/prereg.md")

    assert len(commit_hash) == 40


def test_require_prereg_commit_raises_when_modified_after_commit(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("content", encoding="utf-8")
    _git(tmp_path, "add", "docs/prereg.md")
    _git(tmp_path, "commit", "-q", "-m", "add prereg")

    (tmp_path / "docs" / "prereg.md").write_text("content đã sửa", encoding="utf-8")

    with pytest.raises(RuntimeError):
        require_prereg_commit(tmp_path, filename="docs/prereg.md")
