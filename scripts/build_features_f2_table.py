"""Tạo data/iemocap/features_{train,val}_f2.csv cho Việc 4 (phân rã C16/C4/
infer() trên đặc trưng f2).

RATE giữ đặc trưng cũ (RATE_f2 trượt G1, xem commit c764be9 và
experiments/results/gates_f2_train.json). Chỉ đổi PAUSE: cột `pause_ratio`
nhận giá trị `pause_f2` (data/iemocap/rate_pause_f2_{split}.csv); câu
'no_speech'/'error:*' (pause_f2 = NaN) nhận 0 (docs/decisions.md:277-278).
Giữ nguyên f0_mean, energy_mean, speaking_rate, tok_F0, tok_ENERGY, tok_RATE.
Tính lại tok_PAUSE = (pause_ratio > 0) — quy tắc dự phòng (docs/decisions.md:
226-227), vì trung vị train của pause_f2 = 0 nên không dùng được "> = trung vị".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_N = {"train": 3553, "val": 737}


def build_features_f2(split: str) -> pd.DataFrame:
    feat_path = REPO_ROOT / "data" / "iemocap" / f"features_{split}.csv"
    rp_path = REPO_ROOT / "data" / "iemocap" / f"rate_pause_f2_{split}.csv"
    feat = pd.read_csv(feat_path)
    rp = pd.read_csv(rp_path, usecols=["audio_id", "pause_f2"])

    n_before = len(feat)
    merged = feat.merge(rp, on="audio_id", how="left")
    if len(merged) != n_before:
        raise ValueError(f"{split}: merge đổi số dòng ({n_before} -> {len(merged)})")

    missing_rp = ~feat["audio_id"].isin(rp["audio_id"])
    if missing_rp.any():
        raise ValueError(f"{split}: {int(missing_rp.sum())} audio_id không có trong {rp_path.name}")

    merged["pause_ratio"] = merged["pause_f2"].fillna(0.0)
    merged["tok_PAUSE"] = (merged["pause_ratio"] > 0.0).astype(int)
    merged["feature_version"] = "f2"
    merged = merged.drop(columns=["pause_f2"])

    expected_n = EXPECTED_N[split]
    if len(merged) != expected_n:
        raise ValueError(f"{split}: số dòng {len(merged)} != kỳ vọng {expected_n}")

    return merged


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    for split in ("train", "val"):
        df = build_features_f2(split)
        out_path = REPO_ROOT / "data" / "iemocap" / f"features_{split}_f2.csv"
        df.to_csv(out_path, index=False)
        print(f"Đã ghi {out_path} ({len(df)} dòng). Tỉ lệ tok_PAUSE=1: {df['tok_PAUSE'].mean():.4f}")


if __name__ == "__main__":
    main()
