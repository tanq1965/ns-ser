"""Trích RATE_f2(R-B)/PAUSE_f2 trực tiếp từ wav IEMOCAP (docs/decisions.md entry
"2026-11-10 — Thử R-B cho RATE", commit e74fa6e).

Mirror scripts/extract_rate_pause_f2.py (R-A), chỉ đổi hàm đo sang
measure_rate_pause_f2_rb và tên file output. --split train|val. Dùng guard
split hiện có (evaluation.guards.check_test_seal), từ chối "test" cả ở
argparse (choices) và ở guard. Chỉ đọc wav + metadata.csv (split,
emotion_4class để lọc đúng tập 4 lớp khớp features_{split}.csv — KHÔNG
đọc/in giá trị nhãn). Ghi data/iemocap/rate_pause_f2_rb_{split}.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.guards import check_test_seal  # noqa: E402
from perception.rate_pause_f2_rb import measure_rate_pause_f2_rb  # noqa: E402

RESULT_COLUMNS = ["audio_id", "nsyll_all", "nsyll", "span_s", "internal_sil_s", "rate_f2", "pause_f2", "status"]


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
    # Lọc đúng tập 4 lớp khớp features_{split}.csv (notna() chỉ để lọc, không đọc giá trị nhãn).
    subset = metadata[(metadata["split"] == args.split) & metadata["emotion_4class"].notna()]
    print(f"Số câu ({args.split}, 4 lớp): {len(subset)}")

    t0 = time.perf_counter()
    records = []
    for row in subset.itertuples():
        wav_path = root / row.wav_relpath
        result = measure_rate_pause_f2_rb(str(wav_path))
        result["audio_id"] = row.audio_id
        records.append(result)
    elapsed = time.perf_counter() - t0

    result_df = pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)
    out_path = REPO_ROOT / "data" / "iemocap" / f"rate_pause_f2_rb_{args.split}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)
    print(f"Đã ghi {out_path} ({len(result_df)} dòng). Thời gian chạy: {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
