"""Điều kiện bắt buộc trước khi chạy Phần B/C/D trên dữ liệu thật
(docs/specs/spec_viec2_K_P3_P1rate.md mục "Nguyên tắc chung")."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Union

PREREG_FILENAME = "docs/decisions_2026-10-03_prereg.md"


def require_prereg_commit(repo_root: Union[str, Path], filename: str = PREREG_FILENAME) -> str:
    """Raise RuntimeError nếu entry prereg chưa commit, hoặc đã bị sửa sau commit.

    Trả về hash commit gần nhất (HEAD) chứa file, để ghi vào `prereg_commit`
    trong config của run.
    """
    repo_root = Path(repo_root)

    log_result = subprocess.run(
        ["git", "log", "--all", "--format=%H", "--", filename],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    hashes = [h for h in log_result.stdout.strip().splitlines() if h]
    if not hashes:
        raise RuntimeError(
            f"Entry prereg '{filename}' chưa được commit (git log rỗng). "
            "Không được chạy Phần B/C/D trên dữ liệu thật."
        )

    diff_result = subprocess.run(
        ["git", "diff", "HEAD", "--", filename],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    if diff_result.stdout.strip():
        raise RuntimeError(
            f"Entry prereg '{filename}' đã bị sửa sau commit gần nhất (git diff "
            "HEAD không rỗng). Commit lại hoặc revert trước khi chạy Phần B/C/D."
        )

    return hashes[0]
