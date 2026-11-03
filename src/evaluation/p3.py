"""Phần C — P3: Cramér's V (C1/C2) + ma trận Spearman mô tả (C3)
(docs/specs/spec_viec2_K_P3_P1rate.md, docs/decisions_2026-10-03_prereg.md [X]).
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from evaluation.stats_utils import bootstrap_ci, cramers_v_corrected

TOKEN_COLUMNS = ["tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]

# 6 nhân vật chính MELD + giới tính gán tay, theo docs/decisions_2026-10-03_prereg.md [X].
MELD_MAIN_CHARACTERS = ["Chandler", "Joey", "Monica", "Phoebe", "Rachel", "Ross"]
MELD_CHARACTER_GENDER = {
    "Chandler": "M",
    "Joey": "M",
    "Ross": "M",
    "Monica": "F",
    "Phoebe": "F",
    "Rachel": "F",
}

ACTIVATION_THRESHOLD = 0.30  # [X] trong prereg


def filter_meld_main_characters(df: pd.DataFrame, speaker_col: str = "speaker_id") -> pd.DataFrame:
    """C2 (MELD): giữ lại đúng 6 nhân vật chính theo prereg [X]."""
    return df[df[speaker_col].isin(MELD_MAIN_CHARACTERS)].copy()


def cramers_v_for_group(
    df: pd.DataFrame,
    token_col: str,
    group_col: str,
    cluster_col: str = "dialog_id",
    n_boot: int = 1000,
    seed: int = 2026,
    activation_threshold: float = ACTIVATION_THRESHOLD,
) -> dict:
    """V_corr(token_col, group_col) + 95% CI bootstrap theo cụm, kèm cờ kích hoạt."""
    sub = df[[token_col, group_col, cluster_col]].dropna()

    def _v(d: pd.DataFrame) -> float:
        table = pd.crosstab(d[token_col], d[group_col])
        if table.shape[0] < 2 or table.shape[1] < 2:
            return 0.0
        return cramers_v_corrected(table)

    point = _v(sub)
    ci = bootstrap_ci(_v, sub, cluster_col=cluster_col, n_boot=n_boot, seed=seed)

    return {
        "token": token_col,
        "group": group_col,
        "point": point,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "activated": point >= activation_threshold,
        "n": len(sub),
    }


def c2_association_table(
    df: pd.DataFrame,
    token_cols: Sequence[str] = TOKEN_COLUMNS,
    speaker_col: str = "speaker_id",
    gender_col: str = "gender",
    cluster_col: str = "dialog_id",
    n_boot: int = 1000,
    seed: int = 2026,
    activation_threshold: float = ACTIVATION_THRESHOLD,
) -> pd.DataFrame:
    """C2: V(tok_d, speaker_id) cho mọi dimension + V(tok_F0, gender)."""
    rows = [
        cramers_v_for_group(df, tok, speaker_col, cluster_col, n_boot, seed, activation_threshold)
        for tok in token_cols
    ]
    rows.append(cramers_v_for_group(df, "tok_F0", gender_col, cluster_col, n_boot, seed, activation_threshold))
    return pd.DataFrame(rows)


def c2_neutral_sensitivity(
    df: pd.DataFrame,
    token_cols: Sequence[str] = TOKEN_COLUMNS,
    speaker_col: str = "speaker_id",
    gender_col: str = "gender",
    cluster_col: str = "dialog_id",
    n_boot: int = 1000,
    seed: int = 2026,
    activation_threshold: float = ACTIVATION_THRESHOLD,
) -> pd.DataFrame:
    """Phân tích độ nhạy (không dùng để kích hoạt): C2 chỉ trên câu NEUTRAL."""
    neutral_df = df[df["emotion_4class"] == "NEUTRAL"]
    return c2_association_table(
        neutral_df, token_cols, speaker_col, gender_col, cluster_col, n_boot, seed, activation_threshold
    )


def c3_spearman_matrix(df: pd.DataFrame) -> dict:
    """C3: ma trận Spearman mô tả giữa 4 đặc trưng + duration_sec + 1/duration_sec
    + (num_pauses+1)/duration_sec (nếu có). Đánh dấu riêng 2 cặp RATE-PAUSE, ENERGY-PAUSE.
    """
    cols = ["f0_mean", "energy_mean", "speaking_rate", "pause_ratio", "duration_sec"]
    work = df[cols].copy()
    work["inv_duration_sec"] = 1.0 / work["duration_sec"]

    if "num_pauses" in df.columns and df["num_pauses"].notna().any():
        work["pause_freq_proxy"] = (df["num_pauses"] + 1) / df["duration_sec"]

    matrix = work.corr(method="spearman")

    highlighted = {
        "RATE_PAUSE": float(matrix.loc["speaking_rate", "pause_ratio"]),
        "ENERGY_PAUSE": float(matrix.loc["energy_mean", "pause_ratio"]),
    }

    return {"matrix": matrix, "highlighted_pairs": highlighted, "n": len(work)}
