"""Adapter đặc trưng IEMOCAP -> hợp đồng bảng Việc 2 (docs/specs/spec_features_adapter.md).

Dùng trực tiếp extract_features/fit_thresholds/predict_concepts của module
perception trên data/iemocap/metadata.csv (nhãn chính thức, xem
docs/decisions.md "Nguồn nhãn IEMOCAP").
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd

from evaluation.features import REQUIRED_COLUMNS
from evaluation.guards import check_test_seal
from perception.concepts import fit_thresholds, predict_concepts, save_thresholds
from perception.features import extract_features
from perception.types import AcousticFeatures, Thresholds

_PERCEPTION_SRC_FILES = [
    Path(__file__).resolve().parent.parent / "perception" / "features.py",
    Path(__file__).resolve().parent.parent / "perception" / "audio_io.py",
]

_TOKEN_TO_COLUMN = {
    "F0_HIGH": ("tok_F0", 1),
    "F0_LOW": ("tok_F0", 0),
    "ENERGY_HIGH": ("tok_ENERGY", 1),
    "ENERGY_LOW": ("tok_ENERGY", 0),
    "RATE_FAST": ("tok_RATE", 1),
    "RATE_SLOW": ("tok_RATE", 0),
    "PAUSE_LONG": ("tok_PAUSE", 1),
    "PAUSE_SHORT": ("tok_PAUSE", 0),
}


def _code_version() -> str:
    """sha256 nối nội dung features.py + audio_io.py (mục 8 spec) — khoá cache."""
    hasher = hashlib.sha256()
    for path in _PERCEPTION_SRC_FILES:
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _cache_path(cache_dir: Path, audio_id: str) -> Path:
    return cache_dir / f"{audio_id}.json"


def _load_cached(cache_dir: Optional[Path], audio_id: str, code_version: str) -> Optional[AcousticFeatures]:
    if cache_dir is None:
        return None
    path = _cache_path(cache_dir, audio_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("code_version") != code_version:
        return None
    return AcousticFeatures(**data["features"])


def _save_cached(cache_dir: Optional[Path], audio_id: str, features: AcousticFeatures, code_version: str) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    _cache_path(cache_dir, audio_id).write_text(
        json.dumps({"code_version": code_version, "features": asdict(features)}, ensure_ascii=False),
        encoding="utf-8",
    )


def _compute_threshold_version(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    return f"{path.stem}_{digest}"


def _save_thresholds_with_label_source(thresholds: Thresholds, path: Path) -> str:
    """Ghi bằng save_thresholds của perception (giữ tương thích load_thresholds),
    thêm 1 dòng chú thích, rồi hash SAU khi đã chèn dòng đó (spec mục 3, 5)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_thresholds(thresholds, str(path))
    # newline="" (đọc + ghi): save_thresholds của perception mở file ở chế độ text
    # thường (newline translation theo OS) — ghi lại không ép newline="" sẽ khiến
    # threshold_version lệch giữa Windows (CRLF) và Linux (LF) dù nội dung logic
    # giống nhau. Ép LF tuyệt đối ở lần ghi đè này để hash ổn định xuyên platform.
    original = path.read_text(encoding="utf-8", newline="")
    path.write_text(
        ("# label_source: metadata.csv\n" + original).replace("\r\n", "\n"),
        encoding="utf-8",
        newline="",
    )
    return _compute_threshold_version(path)


def extract_with_cache(
    subset: pd.DataFrame,
    root: Path,
    cache_dir: Optional[Path] = None,
) -> "tuple[Dict[str, AcousticFeatures], List[dict]]":
    """Trích AcousticFeatures cho từng dòng của `subset`, dùng cache theo
    audio_id + code_version (mục 8). Trả về (features theo audio_id, danh
    sách lỗi: [{"audio_id", "split", "error"}, ...])."""
    code_version = _code_version()
    features_by_id: Dict[str, AcousticFeatures] = {}
    errors: List[dict] = []

    for row in subset.itertuples():
        cached = _load_cached(cache_dir, row.audio_id, code_version)
        if cached is not None:
            features_by_id[row.audio_id] = cached
            continue
        try:
            feat = extract_features(str(root / row.wav_relpath), audio_id=row.audio_id)
        except Exception as exc:  # noqa: BLE001 - ghi lại để báo cáo (mục 7), không dừng từng câu
            errors.append({"audio_id": row.audio_id, "split": row.split, "error": repr(exc)})
            continue
        features_by_id[row.audio_id] = feat
        _save_cached(cache_dir, row.audio_id, feat, code_version)

    return features_by_id, errors


def _build_split_table(
    subset_split: pd.DataFrame,
    features_by_id: Dict[str, AcousticFeatures],
    thresholds: Thresholds,
    threshold_version: Optional[str],
) -> pd.DataFrame:
    rows = []
    for row in subset_split.itertuples():
        feat = features_by_id.get(row.audio_id)
        if feat is None:
            continue  # câu lỗi, đã liệt kê trong errors (mục 7)

        pred = predict_concepts(feat, thresholds=thresholds)
        tokens = {col: None for col, _ in _TOKEN_TO_COLUMN.values()}
        for token in pred.concepts:
            column, value = _TOKEN_TO_COLUMN[token.name]
            tokens[column] = value

        rows.append(
            {
                "audio_id": row.audio_id,
                "dataset": "IEMOCAP",
                "split": row.split,
                "dialog_id": row.dialog_id,
                "speaker_id": row.speaker_id,
                "gender": row.gender,
                "emotion_4class": row.emotion_4class,
                "duration_sec": feat.duration_sec,
                "f0_mean": feat.f0_mean,
                "energy_mean": feat.energy_mean,
                "speaking_rate": feat.speaking_rate,
                "pause_ratio": feat.pause_ratio,
                "num_pauses": feat.num_pauses,
                **tokens,
                "threshold_version": threshold_version,
            }
        )

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def build_iemocap_features_tables(
    metadata: pd.DataFrame,
    root: Union[str, Path],
    splits: Sequence[str] = ("train", "val"),
    final_comparison: bool = False,
    expected_n_train: Optional[int] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    thresholds_out_path: Optional[Union[str, Path]] = None,
    thresholds: Optional[Thresholds] = None,
    threshold_version: Optional[str] = None,
    max_error_rate: float = 0.01,
) -> dict:
    """Sinh bảng đặc trưng IEMOCAP theo hợp đồng Việc 2 cho các split yêu cầu.

    Guard theo TỪNG split trong `splits` — KHÔNG theo mọi split có trong
    `metadata` (metadata.csv thật luôn có split=="test", nên guard theo
    metadata khiến mọi lời gọi đều raise kể cả khi chỉ xử lý train/val; xem
    docs/specs/spec_features_adapter.md mục 10.6 và lỗi đã sửa ở
    scripts/run_viec2.py Part A / iemocap_p1_groundtruth).

    Nếu "train" ∈ `splits`: tự fit ngưỡng mới trên câu train trích thành
    công (bỏ qua câu lỗi) — raise ValueError nếu đồng thời truyền
    `thresholds`/`threshold_version` (2 cách mâu thuẫn). Nếu "train" ∉
    `splits`: BẮT BUỘC truyền `thresholds` đã fit từ trước.

    Trả về dict: {"tables": {split: DataFrame}, "thresholds": Thresholds,
    "threshold_version": str, "errors": [...], "report": {...} (chỉ có khi
    "train" ∈ splits, mục 9)}.
    """
    for split_value in splits:
        check_test_seal(split_value, final_comparison=final_comparison)

    if "train" in splits and (thresholds is not None or threshold_version is not None):
        raise ValueError(
            "'train' có trong splits (sẽ tự fit ngưỡng mới) nhưng lại truyền "
            "thresholds/threshold_version có sẵn — 2 cách mâu thuẫn."
        )
    if "train" not in splits and thresholds is None:
        raise ValueError("'train' không có trong splits: phải truyền `thresholds` đã fit từ trước.")

    root = Path(root)
    subset = metadata[metadata["emotion_4class"].notna() & metadata["split"].isin(splits)]

    if "train" in splits and expected_n_train is not None:
        n_train_meta = int((subset["split"] == "train").sum())
        if n_train_meta != expected_n_train:
            raise AssertionError(
                f"Số câu train trong metadata = {n_train_meta}, khác expected_n_train = {expected_n_train}."
            )

    cache_path = Path(cache_dir) if cache_dir is not None else None
    features_by_id, errors = extract_with_cache(subset, root, cache_path)

    for split_value in splits:
        n_requested = int((subset["split"] == split_value).sum())
        n_error = sum(1 for e in errors if e["split"] == split_value)
        if n_requested and n_error / n_requested > max_error_rate:
            raise RuntimeError(
                f"Tỉ lệ lỗi split={split_value}: {n_error}/{n_requested} "
                f"({n_error / n_requested:.1%}) > {max_error_rate:.0%}. Lỗi: {errors}"
            )

    report: dict = {}
    if "train" in splits:
        train_subset = subset[subset["split"] == "train"]
        train_features = [
            features_by_id[audio_id] for audio_id in train_subset["audio_id"] if audio_id in features_by_id
        ]

        thresholds = fit_thresholds(train_features, dataset="IEMOCAP", split="train")
        if thresholds_out_path is not None:
            threshold_version = _save_thresholds_with_label_source(thresholds, Path(thresholds_out_path))
        else:
            threshold_version = threshold_version or "unsaved"

        pause_ratios = [f.pause_ratio for f in train_features]
        report = {
            "n_samples": len(train_features),
            "n_dropped": len(train_subset) - len(train_features),
            "n_f0_mean_zero": sum(1 for f in train_features if f.f0_mean == 0.0),
            "n_voiced_segment_count_zero": sum(1 for f in train_features if f.voiced_segment_count == 0),
            "pause_ratio_min": min(pause_ratios) if pause_ratios else None,
            "pause_ratio_p50": pd.Series(pause_ratios).quantile(0.50) if pause_ratios else None,
            "pause_ratio_p90": pd.Series(pause_ratios).quantile(0.90) if pause_ratios else None,
            "pause_ratio_p99": pd.Series(pause_ratios).quantile(0.99) if pause_ratios else None,
            "pause_ratio_max": max(pause_ratios) if pause_ratios else None,
            "pause_ratio_over_0_20": (
                sum(1 for p in pause_ratios if p > 0.20) / len(pause_ratios) if pause_ratios else None
            ),
            "thresholds": asdict(thresholds),
        }

    tables = {
        split_value: _build_split_table(
            subset[subset["split"] == split_value], features_by_id, thresholds, threshold_version
        )
        for split_value in splits
    }

    return {
        "tables": tables,
        "thresholds": thresholds,
        "threshold_version": threshold_version,
        "errors": errors,
        "report": report,
    }
