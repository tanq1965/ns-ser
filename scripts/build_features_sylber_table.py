"""Tạo data/iemocap/features_{train,val}_sylber.csv cho phân rã C16/C4/
infer() với RATE Sylber + PAUSE_f2 (docs/decisions.md entry "2026-11-10 —
Tiêu chí thử RATE bằng Sylber", commit e5a1b06, mục "Đạt →").

Copy features_{split}_f2.csv (đã có PAUSE_f2 và tok_PAUSE theo quy tắc > 0,
F0/ENERGY giữ nguyên v1). Chỉ đổi RATE: cột `speaking_rate` nhận giá trị
`rate` của rate_sylber_{split}.csv (gain 0); câu không 'ok' (no_speech/error)
nhận 0 (cùng quy ước đã dùng cho f2, docs/decisions.md:277-278).

Ngưỡng RATE = trung vị `rate` trên câu 'ok' của TRAIN (gain 0, rate_sylber_
train.csv) — PHẢI khớp "threshold_sylber_used_for_g3_global" đã ghi trong
experiments/results/gates_sylber_train.json (kiểm bằng assert, lệch thì DỪNG).
Áp CÙNG ngưỡng này cho cả train và val. tok_RATE = 1 khi rate >= ngưỡng
(cùng chiều >= như v1 — x_rule.tokens_ge_threshold).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_N = {"train": 3553, "val": 737}
GATES_SYLBER_TRAIN_JSON = REPO_ROOT / "experiments" / "results" / "gates_sylber_train.json"


def compute_rate_threshold_from_train() -> float:
    rp = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv")
    threshold = float(rp.loc[rp["status"] == "ok", "rate"].median())

    with GATES_SYLBER_TRAIN_JSON.open(encoding="utf-8") as f:
        gates = json.load(f)
    expected = gates["descriptive"]["kappa_rate_sylber_vs_groundtruth"]["threshold_sylber_used_for_g3_global"]
    if threshold != expected:
        raise ValueError(
            f"Ngưỡng RATE_sylber tính lại ({threshold!r}) khác threshold_sylber_used_for_g3_global "
            f"đã ghi trong {GATES_SYLBER_TRAIN_JSON.name} ({expected!r})."
        )
    return threshold


def build_features_sylber(split: str, rate_threshold: float) -> pd.DataFrame:
    feat_path = REPO_ROOT / "data" / "iemocap" / f"features_{split}_f2.csv"
    rp_path = REPO_ROOT / "data" / "iemocap" / f"rate_sylber_{split}.csv"
    feat = pd.read_csv(feat_path)
    rp = pd.read_csv(rp_path, usecols=["audio_id", "rate", "status"])

    n_before = len(feat)
    merged = feat.merge(rp, on="audio_id", how="left")
    if len(merged) != n_before:
        raise ValueError(f"{split}: merge đổi số dòng ({n_before} -> {len(merged)})")

    missing_rp = ~feat["audio_id"].isin(rp["audio_id"])
    if missing_rp.any():
        raise ValueError(f"{split}: {int(missing_rp.sum())} audio_id không có trong {rp_path.name}")

    merged["speaking_rate"] = merged["rate"].where(merged["status"] == "ok", 0.0)
    merged["tok_RATE"] = (merged["speaking_rate"] >= rate_threshold).astype(int)
    merged["feature_version"] = "sylber"
    merged = merged.drop(columns=["rate", "status"])

    expected_n = EXPECTED_N[split]
    if len(merged) != expected_n:
        raise ValueError(f"{split}: số dòng {len(merged)} != kỳ vọng {expected_n}")
    return merged


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    rate_threshold = compute_rate_threshold_from_train()
    print(f"Ngưỡng RATE_sylber (trung vị train, status='ok', gain 0) = {rate_threshold}")

    for split in ("train", "val"):
        df = build_features_sylber(split, rate_threshold)
        out_path = REPO_ROOT / "data" / "iemocap" / f"features_{split}_sylber.csv"
        df.to_csv(out_path, index=False)
        print(f"Đã ghi {out_path} ({len(df)} dòng). Tỉ lệ tok_RATE=1: {df['tok_RATE'].mean():.4f}")


if __name__ == "__main__":
    main()
