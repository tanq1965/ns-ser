"""Hợp đồng bảng đặc trưng (docs/specs/spec_viec2_K_P3_P1rate.md mục 1).

Một file cho mỗi (dataset, split): data/<dataset>/features_<split>.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from evaluation.guards import check_test_seal

REQUIRED_COLUMNS = [
    "audio_id",
    "dataset",
    "split",
    "dialog_id",
    "speaker_id",
    "gender",
    "emotion_4class",
    "duration_sec",
    "f0_mean",
    "energy_mean",
    "speaking_rate",
    "pause_ratio",
    "num_pauses",
    "tok_F0",
    "tok_ENERGY",
    "tok_RATE",
    "tok_PAUSE",
    "threshold_version",
]

FLOAT_COLUMNS = ["duration_sec", "f0_mean", "energy_mean", "speaking_rate", "pause_ratio"]
NULLABLE_NUMERIC_COLUMNS = ["num_pauses"]  # "nếu pipeline có; không có thì để trống"
TOKEN_COLUMNS = ["tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]
VALID_DATASETS = {"MELD", "IEMOCAP"}
VALID_SPLITS = {"train", "val", "test"}
VALID_GENDERS = {"F", "M"}
VALID_TOKENS = {0, 1, 0.0, 1.0}


def missing_value_report(df: pd.DataFrame) -> pd.Series:
    """Số dòng thiếu giá trị theo từng cột trong hợp đồng. Rỗng nếu không thiếu gì."""
    present_cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
    counts = df[present_cols].isna().sum()
    return counts[counts > 0].sort_values(ascending=False)


def load_feature_table(path: Union[str, Path], final_comparison: bool = False) -> pd.DataFrame:
    """Đọc + kiểm tra 1 file features_<split>.csv theo hợp đồng mục 1.

    - Raise ValueError nếu thiếu cột, hoặc giá trị dataset/split/gender/token
      ngoài tập cho phép, hoặc cột số không parse được.
    - Gọi check_test_seal(split, final_comparison) cho mọi giá trị split có
      trong file (bình thường chỉ 1 giá trị, vì 1 file ứng với 1 split).
    - In báo cáo số dòng thiếu giá trị theo cột. KHÔNG tự điền giá trị thiếu.
    """
    df = pd.read_csv(path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path}: thiếu cột {missing_cols}")

    bad_dataset = sorted(set(df["dataset"].dropna().unique()) - VALID_DATASETS)
    if bad_dataset:
        raise ValueError(f"{path}: giá trị dataset không hợp lệ {bad_dataset}")

    bad_split = sorted(set(df["split"].dropna().unique()) - VALID_SPLITS)
    if bad_split:
        raise ValueError(f"{path}: giá trị split không hợp lệ {bad_split}")

    bad_gender = sorted(set(df["gender"].dropna().unique()) - VALID_GENDERS)
    if bad_gender:
        raise ValueError(f"{path}: giá trị gender không hợp lệ {bad_gender}")

    for col in FLOAT_COLUMNS + NULLABLE_NUMERIC_COLUMNS:
        values = df[col].dropna()
        if len(values) == 0:
            continue
        non_numeric = pd.to_numeric(values, errors="coerce").isna()
        if non_numeric.any():
            raise ValueError(f"{path}: cột {col} có giá trị không parse được thành số")

    for col in TOKEN_COLUMNS:
        bad_tok = sorted(set(df[col].dropna().unique()) - VALID_TOKENS)
        if bad_tok:
            raise ValueError(f"{path}: cột {col} chỉ nhận 0/1, thấy {bad_tok}")

    for split_value in sorted(df["split"].dropna().unique()):
        check_test_seal(split_value, final_comparison=final_comparison)

    report = missing_value_report(df)
    if len(report) > 0:
        print(f"[load_feature_table] {path}: số dòng thiếu giá trị theo cột:")
        print(report.to_string())
    else:
        print(f"[load_feature_table] {path}: không có giá trị thiếu.")

    return df
