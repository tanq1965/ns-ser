"""Phân rã C16/C4/infer() + ánh xạ ô -> lớp (docs/specs/spec_viec3_decomposition_5fold.md)."""

from __future__ import annotations

from typing import Callable, Dict, Hashable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from knowledge.kg import KnowledgeGraph
from knowledge.types import ConceptPrediction, ConceptToken
from reasoning.reasoning import infer

CLASS_ORDER = ["ANGER", "HAPPY", "NEUTRAL", "SAD"]
DIMENSIONS = ["F0", "ENERGY", "RATE", "PAUSE"]

_HIGH_TOKEN = {"F0": "F0_HIGH", "ENERGY": "ENERGY_HIGH", "RATE": "RATE_FAST", "PAUSE": "PAUSE_LONG"}
_LOW_TOKEN = {"F0": "F0_LOW", "ENERGY": "ENERGY_LOW", "RATE": "RATE_SLOW", "PAUSE": "PAUSE_SHORT"}

# Đại diện chính tắc cho mỗi nhóm AROUSAL, dùng khi cần suy ra nhãn infer() cho
# 1 ô C4 (không phụ thuộc tổ hợp token cụ thể nào) — R_AROUSAL_HIGH/LOW chỉ cần
# >=2/3 token cùng mức, nên đặt cả 3 cùng mức là lựa chọn an toàn, duy nhất.
_C4_REPRESENTATIVE = {
    "HIGH": {"F0": 1, "ENERGY": 1, "RATE": 1},
    "LOW": {"F0": 0, "ENERGY": 0, "RATE": 0},
}


def cells_c16(tokens: pd.DataFrame) -> pd.Series:
    """Ô C16 = tuple (tok_F0, tok_ENERGY, tok_RATE, tok_PAUSE).

    Ép sang kiểu Python gốc (.tolist()) — numpy >=2.0 đổi repr scalar thành
    "np.int64(0)", làm str(tuple) (vd khi JSON-hoá ô làm khoá) ra dạng xấu.
    """
    arr = tokens[DIMENSIONS].astype(int).to_numpy().tolist()
    return pd.Series([tuple(row) for row in arr], index=tokens.index)


def cells_c4(tokens: pd.DataFrame) -> pd.Series:
    """Ô C4 = (AROUSAL, tok_PAUSE). AROUSAL=HIGH nếu >=2/3 trong {F0,ENERGY,RATE} =1 (R_AROUSAL_HIGH).

    Ép sang kiểu Python gốc (.tolist()) — cùng lý do với cells_c16.
    """
    arousal_high = tokens[["F0", "ENERGY", "RATE"]].astype(int).sum(axis=1) >= 2
    arousal_label = np.where(arousal_high, "HIGH", "LOW").tolist()
    pause = tokens["PAUSE"].astype(int).to_numpy().tolist()
    return pd.Series(list(zip(arousal_label, pause)), index=tokens.index)


def c4_of_c16_cell(cell: Tuple[int, int, int, int]) -> Tuple[str, int]:
    """Ô C4 chứa 1 ô C16 cho trước (tính trực tiếp từ 4 token của ô C16)."""
    f0, energy, rate, pause = cell
    arousal = "HIGH" if (f0 + energy + rate) >= 2 else "LOW"
    return (arousal, pause)


def infer_labels(tokens: pd.DataFrame, kg: KnowledgeGraph) -> pd.Series:
    """Gọi engine infer() thật (src.reasoning) cho mỗi dòng. None khi no_match."""
    results = []
    for row in tokens[DIMENSIONS].astype(int).itertuples(index=False):
        concepts = [
            ConceptToken(name=_HIGH_TOKEN[dim] if val == 1 else _LOW_TOKEN[dim], confidence=1.0)
            for dim, val in zip(DIMENSIONS, row)
        ]
        prediction = infer(ConceptPrediction(audio_id="", concepts=concepts), kg)
        results.append(prediction.emotion)
    return pd.Series(results, index=tokens.index)


def infer_label_for_c4_cell(cell: Tuple[str, int], kg: KnowledgeGraph) -> Optional[str]:
    """Nhãn infer() cho 1 ô C4, dùng đại diện chính tắc của nhóm AROUSAL (mục 1 spec)."""
    arousal, pause = cell
    representative = dict(_C4_REPRESENTATIVE[arousal])
    representative["PAUSE"] = pause
    tokens_df = pd.DataFrame([representative])
    return infer_labels(tokens_df, kg).iloc[0]


def fit_mapping(cells: pd.Series, labels: pd.Series, class_order: Sequence[str] = CLASS_ORDER) -> Dict[Hashable, str]:
    """Ánh xạ ô -> lớp có P(ô | lớp) lớn nhất trên tập fit. Hoà điểm theo class_order (mục 2 spec)."""
    valid = labels.notna()
    df = pd.DataFrame({"cell": cells[valid].to_numpy(), "label": labels[valid].to_numpy()})
    class_counts = df["label"].value_counts()

    mapping: Dict[Hashable, str] = {}
    for cell, group in df.groupby("cell"):
        counts = group["label"].value_counts()
        best_label = None
        best_score = -1.0
        for label in class_order:
            n_label = class_counts.get(label, 0)
            score = counts.get(label, 0) / n_label if n_label > 0 else 0.0
            if score > best_score:
                best_score = score
                best_label = label
        mapping[cell] = best_label
    return mapping


def c4_mapping_with_fallback(
    tokens: pd.DataFrame, labels: pd.Series, kg: KnowledgeGraph, class_order: Sequence[str] = CLASS_ORDER
) -> Dict[Tuple[str, int], str]:
    """Ánh xạ đủ 4 ô C4. Ô rỗng trên tập fit -> nhãn infer() (mục 2 spec)."""
    fitted = fit_mapping(cells_c4(tokens), labels, class_order)
    all_cells = [(arousal, pause) for arousal in ("HIGH", "LOW") for pause in (0, 1)]
    return {cell: fitted.get(cell, infer_label_for_c4_cell(cell, kg)) for cell in all_cells}


def c16_mapping_with_fallback(
    tokens: pd.DataFrame,
    labels: pd.Series,
    c4_mapping_full: Dict[Tuple[str, int], str],
    class_order: Sequence[str] = CLASS_ORDER,
) -> Dict[Tuple[int, int, int, int], str]:
    """Ánh xạ đủ 16 ô C16. Ô rỗng trên tập fit -> ánh xạ đã fit của ô C4 chứa nó
    (`c4_mapping_full` đã tự xử lý trường hợp ô C4 đó cũng rỗng, mục 2 spec)."""
    fitted = fit_mapping(cells_c16(tokens), labels, class_order)
    all_cells = [(f0, en, ra, pa) for f0 in (0, 1) for en in (0, 1) for ra in (0, 1) for pa in (0, 1)]
    return {cell: fitted.get(cell, c4_mapping_full[c4_of_c16_cell(cell)]) for cell in all_cells}


def apply_mapping(cells: pd.Series, mapping: Dict[Hashable, str]) -> pd.Series:
    return cells.map(mapping)


def recall_per_class(y_true: pd.Series, y_pred: pd.Series, class_order: Sequence[str] = CLASS_ORDER) -> Dict[str, float]:
    """Recall từng lớp. NaN nếu lớp đó không xuất hiện trong y_true."""
    recalls: Dict[str, float] = {}
    for cls in class_order:
        mask = y_true == cls
        n = int(mask.sum())
        if n == 0:
            recalls[cls] = float("nan")
            continue
        correct = int((y_pred[mask] == cls).sum())
        recalls[cls] = correct / n
    return recalls


def ua_score(y_true: pd.Series, y_pred: pd.Series, class_order: Sequence[str] = CLASS_ORDER) -> float:
    """UA = trung bình recall các lớp có mặt trong y_true."""
    recalls = recall_per_class(y_true, y_pred, class_order)
    values = [v for v in recalls.values() if not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def paired_bootstrap_ci(
    compute_pair: Callable[[pd.DataFrame], Tuple[float, float]],
    data: pd.DataFrame,
    cluster_col: str,
    n_boot: int = 1000,
    seed: int = 2026,
    ci: float = 0.95,
) -> dict:
    """CI bootstrap theo cặp: mỗi lần resample cụm `cluster_col`, tính cả 2 thống
    kê của `compute_pair` TRÊN CÙNG mẫu giả, rồi lấy hiệu (mục 3 spec) — không
    bootstrap 2 thống kê độc lập rồi lấy hiệu của 2 CI riêng."""
    rng = np.random.default_rng(seed)
    cluster_frames = {c: g for c, g in data.groupby(cluster_col)}
    clusters = np.array(list(cluster_frames.keys()), dtype=object)

    point_a, point_b = compute_pair(data)
    point_diff = point_a - point_b

    diffs = []
    for _ in range(n_boot):
        sampled_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        resampled = pd.concat([cluster_frames[c] for c in sampled_clusters], ignore_index=True)
        a, b = compute_pair(resampled)
        diffs.append(a - b)

    alpha = (1 - ci) / 2
    ci_low = float(np.quantile(diffs, alpha))
    ci_high = float(np.quantile(diffs, 1 - alpha))
    return {"point": float(point_diff), "ci_low": ci_low, "ci_high": ci_high, "n_boot": n_boot}


def run_decomposition(
    df_train: pd.DataFrame, df_val: pd.DataFrame, kg: KnowledgeGraph, n_boot: int = 1000, seed: int = 2026
) -> dict:
    """Phân rã đầy đủ: fit ánh xạ trên train, đánh giá UA/recall/no-match trên
    train và val, bảng đếm lớp x ô C4, 2 khoảng chênh CI theo cặp trên val."""
    tok_cols = {"F0": "tok_F0", "ENERGY": "tok_ENERGY", "RATE": "tok_RATE", "PAUSE": "tok_PAUSE"}
    tokens_train = df_train.rename(columns={v: k for k, v in tok_cols.items()})[DIMENSIONS]
    tokens_val = df_val.rename(columns={v: k for k, v in tok_cols.items()})[DIMENSIONS]
    labels_train = df_train["emotion_4class"]
    labels_val = df_val["emotion_4class"]

    c4_map = c4_mapping_with_fallback(tokens_train, labels_train, kg)
    c16_map = c16_mapping_with_fallback(tokens_train, labels_train, c4_map)

    def _predict(tokens: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        pred_c16 = apply_mapping(cells_c16(tokens), c16_map)
        pred_c4 = apply_mapping(cells_c4(tokens), c4_map)
        pred_infer = infer_labels(tokens, kg)
        return pred_c16, pred_c4, pred_infer

    pred_c16_train, pred_c4_train, pred_infer_train = _predict(tokens_train)
    pred_c16_val, pred_c4_val, pred_infer_val = _predict(tokens_val)

    c4_cells_val = cells_c4(tokens_val)
    # pd.crosstab không xử lý đúng Series có giá trị là tuple (nhầm với list
    # mảng cho MultiIndex, raise TypeError khi làm index + columns nội bộ) ->
    # chuyển ô C4 sang str trước khi đưa vào crosstab.
    confusion_df = pd.crosstab(c4_cells_val.map(str), labels_val)
    c4_confusion_val = {str(idx): row.to_dict() for idx, row in confusion_df.iterrows()}

    eval_df = df_val.copy()
    eval_df["_label"] = labels_val
    eval_df["_pred_c16"] = pred_c16_val
    eval_df["_pred_c4"] = pred_c4_val
    eval_df["_pred_infer"] = pred_infer_val

    def _pair_c16_c4(d: pd.DataFrame) -> Tuple[float, float]:
        return ua_score(d["_label"], d["_pred_c16"]), ua_score(d["_label"], d["_pred_c4"])

    def _pair_c4_infer(d: pd.DataFrame) -> Tuple[float, float]:
        return ua_score(d["_label"], d["_pred_c4"]), ua_score(d["_label"], d["_pred_infer"])

    return {
        "ua_train": {
            "C16": ua_score(labels_train, pred_c16_train),
            "C4": ua_score(labels_train, pred_c4_train),
            "infer": ua_score(labels_train, pred_infer_train),
        },
        "ua_val": {
            "C16": ua_score(labels_val, pred_c16_val),
            "C4": ua_score(labels_val, pred_c4_val),
            "infer": ua_score(labels_val, pred_infer_val),
        },
        "recall_train": {
            "C16": recall_per_class(labels_train, pred_c16_train),
            "C4": recall_per_class(labels_train, pred_c4_train),
            "infer": recall_per_class(labels_train, pred_infer_train),
        },
        "recall_val": {
            "C16": recall_per_class(labels_val, pred_c16_val),
            "C4": recall_per_class(labels_val, pred_c4_val),
            "infer": recall_per_class(labels_val, pred_infer_val),
        },
        "no_match_rate_train": float(pred_infer_train.isna().mean()),
        "no_match_rate_val": float(pred_infer_val.isna().mean()),
        "c4_cell_mapping": {str(k): v for k, v in c4_map.items()},
        "c4_high_long_cell": {"cell": "('HIGH', 1)", "mapped_label": c4_map[("HIGH", 1)]},
        "c4_confusion_val": c4_confusion_val,
        "delta_c16_minus_c4_val": paired_bootstrap_ci(_pair_c16_c4, eval_df, "dialog_id", n_boot=n_boot, seed=seed),
        "delta_c4_minus_infer_val": paired_bootstrap_ci(_pair_c4_infer, eval_df, "dialog_id", n_boot=n_boot, seed=seed),
    }
