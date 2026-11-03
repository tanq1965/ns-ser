"""Phần B — K1-K5 (docs/specs/spec_viec2_K_P3_P1rate.md).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def grep_patterns(root: Path, patterns: Sequence[str], glob: str = "**/*.py") -> dict[str, list[str]]:
    """K1.1/K2.1/K4.1: tìm các pattern (regex) trong mọi file khớp `glob` dưới `root`.

    Trả {pattern: [list "path:lineno:line"]}. Rỗng nếu không tìm thấy gì.
    """
    compiled = {p: re.compile(p) for p in patterns}
    hits: dict[str, list[str]] = {p: [] for p in patterns}

    for path in Path(root).glob(glob):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern, regex in compiled.items():
                if regex.search(line):
                    hits[pattern].append(f"{path}:{lineno}:{line.strip()}")

    return hits


def _mode_db(values: np.ndarray, round_decimals: int = 1) -> float:
    """"Giá trị phổ biến nhất" cho dB: mode sau khi round; fallback median nếu không có giá trị lặp."""
    rounded = np.round(values, round_decimals)
    counts = Counter(rounded.tolist())
    most_common_value, most_common_count = counts.most_common(1)[0]
    if most_common_count <= 1:
        return float(np.median(values))
    return float(most_common_value)


def classify_audio_normalization(
    peak_db: Sequence[float], rms_db: Sequence[float]
) -> dict:
    """K1.2: phân loại chuẩn hoá âm lượng theo quy tắc prereg [K1].

    - peak-normalized: >=95% file có |peak - mode(peak)| <= 0,1 dB
    - loudness-normalized: std(rms_db toàn file) < 1 dB
    - ngoài 2 trường hợp trên: không chuẩn hoá
    """
    peak_db = np.asarray(peak_db, dtype=float)
    rms_db = np.asarray(rms_db, dtype=float)

    mode_peak = _mode_db(peak_db)
    pct_near_mode = float(np.mean(np.abs(peak_db - mode_peak) <= 0.1))
    rms_std = float(np.std(rms_db, ddof=0))

    if pct_near_mode >= 0.95:
        label = "peak_normalized"
    elif rms_std < 1.0:
        label = "loudness_normalized"
    else:
        label = "not_normalized"

    return {
        "label": label,
        "mode_peak_db": mode_peak,
        "pct_near_mode_peak": pct_near_mode,
        "rms_std_db": rms_std,
        "n": len(peak_db),
    }


def audio_id_diff(metadata_ids: Iterable[str], feature_ids: Iterable[str]) -> dict:
    """K3: hiệu tập audio_id giữa metadata (4 lớp, train) và bảng đặc trưng."""
    metadata_set = set(metadata_ids)
    feature_set = set(feature_ids)
    return {
        "missing_in_features": sorted(metadata_set - feature_set),
        "missing_in_metadata": sorted(feature_set - metadata_set),
        "n_metadata": len(metadata_set),
        "n_features": len(feature_set),
    }


def count_nan_or_sentinel(series: pd.Series, sentinel_values: Sequence[float] = ()) -> dict:
    """K5: đếm NaN hoặc giá trị thay thế (sentinel, vd 0.0, -1.0) của 1 cột."""
    n_nan = int(series.isna().sum())
    sentinel_counts = {str(v): int((series == v).sum()) for v in sentinel_values}
    return {"n_nan": n_nan, "sentinel_counts": sentinel_counts, "n_total": len(series)}
