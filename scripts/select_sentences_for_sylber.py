"""Chọn câu train/val cho VIỆC "RATE bằng Sylber" (docs/decisions.md entry
"2026-11-10 — Tiêu chí thử RATE bằng Sylber", commit e5a1b06).

Chạy bằng Python môi trường REPO (cần dotenv để resolve IEMOCAP_ROOT — môi
trường D:\\DH\\envs\\sylber không có dotenv, nên script bên đó chỉ đọc đường
dẫn TUYỆT ĐỐI đã ghi sẵn ở đây, không tự resolve).

--split train|val. Dùng guard split hiện có (evaluation.guards.check_test_seal),
từ chối "test" cả ở argparse (choices) và ở guard. Ghi danh sách audio_id +
đường dẫn wav tuyệt đối ra scratch/ (đã gitignore — chỉ dùng tạm cho việc này,
không phải input cố định của pipeline).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.guards import check_test_seal  # noqa: E402


def resolve_iemocap_root() -> Path:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT")
    if not root_value:
        raise RuntimeError("Thiếu IEMOCAP_ROOT trong .env hoặc process env.")
    root_path = Path(root_value)
    if not root_path.is_absolute():
        root_path = env_path.parent / root_path
    return root_path.resolve()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "val"])
    args = parser.parse_args()

    check_test_seal(args.split)  # phòng vệ kép — argparse choices đã loại "test"

    root = resolve_iemocap_root()
    metadata = pd.read_csv(
        REPO_ROOT / "data" / "iemocap" / "metadata.csv",
        usecols=["audio_id", "wav_relpath", "split", "emotion_4class"],
    )
    subset = metadata[(metadata["split"] == args.split) & metadata["emotion_4class"].notna()].copy()
    subset["wav_abs_path"] = subset["wav_relpath"].apply(lambda rel: str((root / rel).resolve()))

    out_dir = REPO_ROOT / "scratch"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sylber_sentence_list_{args.split}.csv"
    subset[["audio_id", "split", "wav_abs_path"]].to_csv(out_path, index=False)
    print(f"Số câu ({args.split}, 4 lớp): {len(subset)}")
    print(f"Đã ghi {out_path}")


if __name__ == "__main__":
    main()
