"""Quy tắc 5 fold cho [X] + kiểm nhất quán token (docs/specs/spec_viec3_decomposition_5fold.md
mục 4-5, docs/decisions_2026-10-03_prereg.md [X] dòng 62-71)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from evaluation.decomposition import (
    apply_mapping,
    c16_mapping_with_fallback,
    c4_mapping_with_fallback,
    cells_c16,
    ua_score,
)
from knowledge.kg import KnowledgeGraph

# Chiều -> cột đặc trưng gốc dùng để tính ngưỡng/token (khớp hợp đồng mục 1
# docs/specs/spec_viec2_K_P3_P1rate.md: tok_F0<-f0_mean, tok_ENERGY<-energy_mean,
# tok_RATE<-speaking_rate, tok_PAUSE<-pause_ratio).
DIMENSION_TO_RAW_COL = {"F0": "f0_mean", "ENERGY": "energy_mean", "RATE": "speaking_rate", "PAUSE": "pause_ratio"}
DIMENSION_TO_TOK_COL = {"F0": "tok_F0", "ENERGY": "tok_ENERGY", "RATE": "tok_RATE", "PAUSE": "tok_PAUSE"}

# [X] kích hoạt cho F0 và ENERGY (kết quả Việc 2, docs/decisions.md 2026-11-02).
X_ACTIVATED_DIMENSIONS = ["F0", "ENERGY"]


def global_median_thresholds(df: pd.DataFrame, columns: Sequence[str]) -> Dict[str, float]:
    """Ngưỡng trung vị trên MỌI dòng của `df` (kể cả giá trị 0), mục 4(i)/5 spec."""
    return {col: float(df[col].median()) for col in columns}


def tokens_ge_threshold(values: pd.Series, threshold: float) -> pd.Series:
    """token = 1 khi giá trị >= ngưỡng (khớp predict_concepts)."""
    return (values >= threshold).astype(int)


def per_speaker_thresholds(df: pd.DataFrame, columns: Sequence[str], speaker_col: str = "speaker_id") -> Dict[str, Dict[str, float]]:
    """Ngưỡng trung vị riêng từng speaker_id trên `df`, cho mỗi cột trong `columns`."""
    return {
        speaker: {col: float(group[col].median()) for col in columns} for speaker, group in df.groupby(speaker_col)
    }


def tokens_from_speaker_thresholds(
    df: pd.DataFrame,
    column: str,
    speaker_thresholds: Dict[str, Dict[str, float]],
    global_threshold: float,
    speaker_col: str = "speaker_id",
) -> pd.Series:
    """token theo ngưỡng riêng speaker; speaker không có trong `speaker_thresholds`
    (không có mặt trong phần fit) -> dùng `global_threshold` (prereg dòng 64-65)."""
    thresholds = df[speaker_col].map(
        lambda speaker: speaker_thresholds[speaker][column] if speaker in speaker_thresholds else global_threshold
    )
    return (df[column] >= thresholds).astype(int)


def check_token_consistency(df: pd.DataFrame) -> Dict[str, dict]:
    """Kiểm nhất quán mục 5 spec: ngưỡng toàn cục trên CẢ `df` phải tái tạo đúng
    100% dòng của cả 4 cột tok_* đã có. Raise RuntimeError nếu không đạt — KHÔNG
    tự điều chỉnh cách tính."""
    thresholds = global_median_thresholds(df, list(DIMENSION_TO_RAW_COL.values()))

    report: Dict[str, dict] = {}
    mismatches: Dict[str, list] = {}
    for dim, raw_col in DIMENSION_TO_RAW_COL.items():
        tok_col = DIMENSION_TO_TOK_COL[dim]
        recomputed = tokens_ge_threshold(df[raw_col], thresholds[raw_col])
        mismatch_mask = recomputed.to_numpy() != df[tok_col].astype(int).to_numpy()
        n_mismatch = int(mismatch_mask.sum())
        report[dim] = {"threshold": thresholds[raw_col], "n_mismatch": n_mismatch, "n_total": len(df)}
        if n_mismatch > 0:
            mismatches[dim] = df.loc[mismatch_mask, "audio_id"].tolist()

    if mismatches:
        raise RuntimeError(
            "Kiểm nhất quán token thất bại (mục 5 spec_viec3): số dòng lệch theo "
            f"chiều: { {k: len(v) for k, v in mismatches.items()} }. "
            f"audio_id ví dụ (tối đa 5 mỗi chiều): { {k: v[:5] for k, v in mismatches.items()} }"
        )
    return report


def make_folds(dialog_ids: Sequence[str], n_folds: int = 5, seed: int = 2026) -> List[np.ndarray]:
    """Chia `n_folds` nhóm dialog_id gần bằng nhau, xáo bằng seed cố định.
    Mỗi dialog_id chỉ thuộc đúng 1 nhóm (mục 4 spec)."""
    unique_ids = np.array(sorted(set(dialog_ids)))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_ids)
    return list(np.array_split(shuffled, n_folds))


def _global_tokens(df_fit: pd.DataFrame, df_eval: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    thresholds = global_median_thresholds(df_fit, list(DIMENSION_TO_RAW_COL.values()))
    fit_tokens = pd.DataFrame(
        {dim: tokens_ge_threshold(df_fit[col], thresholds[col]) for dim, col in DIMENSION_TO_RAW_COL.items()},
        index=df_fit.index,
    )
    eval_tokens = pd.DataFrame(
        {dim: tokens_ge_threshold(df_eval[col], thresholds[col]) for dim, col in DIMENSION_TO_RAW_COL.items()},
        index=df_eval.index,
    )
    return fit_tokens, eval_tokens, thresholds


def _per_speaker_tokens(
    df_fit: pd.DataFrame, df_eval: pd.DataFrame, global_thresholds: Dict[str, float]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    speaker_cols = [DIMENSION_TO_RAW_COL[dim] for dim in X_ACTIVATED_DIMENSIONS]
    speaker_thresholds = per_speaker_thresholds(df_fit, speaker_cols)

    fit_tokens: Dict[str, pd.Series] = {}
    eval_tokens: Dict[str, pd.Series] = {}
    for dim in X_ACTIVATED_DIMENSIONS:
        col = DIMENSION_TO_RAW_COL[dim]
        fit_tokens[dim] = tokens_from_speaker_thresholds(df_fit, col, speaker_thresholds, global_thresholds[col])
        eval_tokens[dim] = tokens_from_speaker_thresholds(df_eval, col, speaker_thresholds, global_thresholds[col])
    for dim, col in DIMENSION_TO_RAW_COL.items():
        if dim in X_ACTIVATED_DIMENSIONS:
            continue
        fit_tokens[dim] = tokens_ge_threshold(df_fit[col], global_thresholds[col])
        eval_tokens[dim] = tokens_ge_threshold(df_eval[col], global_thresholds[col])

    return (
        pd.DataFrame(fit_tokens, index=df_fit.index),
        pd.DataFrame(eval_tokens, index=df_eval.index),
    )


def run_fold(df_fit: pd.DataFrame, df_eval: pd.DataFrame, kg: KnowledgeGraph) -> dict:
    """UA(C16) trên 1 fold, cho cả (i) ngưỡng toàn cục và (ii) ngưỡng riêng
    speaker cho F0/ENERGY (mục 4 spec). Ánh xạ fit lại trên phần fit của fold."""
    fit_tokens_global, eval_tokens_global, thresholds_global = _global_tokens(df_fit, df_eval)
    fit_tokens_speaker, eval_tokens_speaker = _per_speaker_tokens(df_fit, df_eval, thresholds_global)

    labels_fit = df_fit["emotion_4class"]
    labels_eval = df_eval["emotion_4class"]

    c4_map_global = c4_mapping_with_fallback(fit_tokens_global, labels_fit, kg)
    c16_map_global = c16_mapping_with_fallback(fit_tokens_global, labels_fit, c4_map_global)
    pred_global = apply_mapping(cells_c16(eval_tokens_global), c16_map_global)
    ua_global = ua_score(labels_eval, pred_global)

    c4_map_speaker = c4_mapping_with_fallback(fit_tokens_speaker, labels_fit, kg)
    c16_map_speaker = c16_mapping_with_fallback(fit_tokens_speaker, labels_fit, c4_map_speaker)
    pred_speaker = apply_mapping(cells_c16(eval_tokens_speaker), c16_map_speaker)
    ua_speaker = ua_score(labels_eval, pred_speaker)

    return {
        "ua_global": ua_global,
        "ua_per_speaker": ua_speaker,
        "n_fit": len(df_fit),
        "n_eval": len(df_eval),
    }


def run_5fold_x_rule(df_train: pd.DataFrame, kg: KnowledgeGraph, n_folds: int = 5, seed: int = 2026) -> dict:
    """Quy tắc chấp nhận 5 fold cho [X] (prereg dòng 62-71) — CHỈ BÁO, không áp dụng."""
    fold_val_groups = make_folds(df_train["dialog_id"].unique(), n_folds=n_folds, seed=seed)

    fold_reports = []
    for val_ids in fold_val_groups:
        val_mask = df_train["dialog_id"].isin(val_ids)
        df_fit = df_train[~val_mask]
        df_eval = df_train[val_mask]
        fold_reports.append(run_fold(df_fit, df_eval, kg))

    ua_global_per_fold = [r["ua_global"] for r in fold_reports]
    ua_per_speaker_per_fold = [r["ua_per_speaker"] for r in fold_reports]
    n_wins = sum(1 for g, p in zip(ua_global_per_fold, ua_per_speaker_per_fold) if p > g)
    mean_diff = float(np.mean([p - g for g, p in zip(ua_global_per_fold, ua_per_speaker_per_fold)]))

    return {
        "n_folds": n_folds,
        "folds": fold_reports,
        "ua_global_per_fold": ua_global_per_fold,
        "ua_per_speaker_per_fold": ua_per_speaker_per_fold,
        "n_folds_per_speaker_wins": n_wins,
        "mean_diff_per_speaker_minus_global": mean_diff,
        "would_adopt_per_speaker": n_wins >= 4,
    }
