"""Phần D — Đánh giá [P1-RATE] (docs/specs/spec_viec2_K_P3_P1rate.md,
docs/decisions_2026-10-03_prereg.md [P1-RATE]). Ghép bảng đặc trưng với
đáp án Phần A theo audio_id, chỉ dùng split=="train".
"""

from __future__ import annotations

import pandas as pd

from evaluation.stats_utils import spearman_with_ci

P1_RATE_THRESHOLD = 0.30


def _check_merge_not_empty(merged: pd.DataFrame, context: str) -> None:
    if len(merged) == 0:
        raise ValueError(
            f"{context}: merge theo audio_id giữa bảng đặc trưng và bảng đáp án Phần A "
            "cho 0 dòng khớp — kiểm tra lại 2 bảng có đúng cùng audio_id không."
        )


def evaluate_iemocap_speaking_rate(
    features_df: pd.DataFrame, groundtruth_df: pd.DataFrame, cluster_col: str = "dialog_id"
) -> dict:
    """D row 1: rho(speaking_rate, syl_rate_total) trên IEMOCAP train. Đạt nếu rho >= 0,30."""
    merged = features_df.merge(groundtruth_df[["audio_id", "syl_rate_total"]], on="audio_id", how="inner")
    _check_merge_not_empty(merged, "evaluate_iemocap_speaking_rate")
    result = spearman_with_ci(merged["speaking_rate"], merged["syl_rate_total"], cluster_ids=merged[cluster_col])
    result["passed"] = result["rho"] >= P1_RATE_THRESHOLD
    result["n_merged"] = len(merged)
    return result


def evaluate_meld_speaking_rate(
    features_df: pd.DataFrame, groundtruth_df: pd.DataFrame, cluster_col: str = "dialog_id"
) -> dict:
    """D row 2: rho(speaking_rate, n_syllables/duration_sec) trên MELD train. Đạt nếu rho >= 0,30."""
    merged = features_df.merge(groundtruth_df[["audio_id", "n_syllables"]], on="audio_id", how="inner")
    _check_merge_not_empty(merged, "evaluate_meld_speaking_rate")
    merged["syllable_rate"] = merged["n_syllables"] / merged["duration_sec"]
    result = spearman_with_ci(merged["speaking_rate"], merged["syllable_rate"], cluster_ids=merged[cluster_col])
    result["passed"] = result["rho"] >= P1_RATE_THRESHOLD
    result["n_merged"] = len(merged)
    return result


def evaluate_iemocap_pause_descriptive(
    features_df: pd.DataFrame, groundtruth_df: pd.DataFrame, cluster_col: str = "dialog_id"
) -> dict:
    """D row 3: rho(pause_ratio, sil_ratio_all) và rho(pause_ratio, sil_ratio_internal) — chỉ mô tả."""
    merged = features_df.merge(
        groundtruth_df[["audio_id", "sil_ratio_all", "sil_ratio_internal"]], on="audio_id", how="inner"
    )
    _check_merge_not_empty(merged, "evaluate_iemocap_pause_descriptive")
    result_all = spearman_with_ci(merged["pause_ratio"], merged["sil_ratio_all"], cluster_ids=merged[cluster_col])
    result_internal = spearman_with_ci(
        merged["pause_ratio"], merged["sil_ratio_internal"], cluster_ids=merged[cluster_col]
    )
    return {
        "pause_vs_sil_all": result_all,
        "pause_vs_sil_internal": result_internal,
        "n_merged": len(merged),
    }
