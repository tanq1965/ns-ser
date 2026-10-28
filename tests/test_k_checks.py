from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.k_checks import (
    audio_id_diff,
    classify_audio_normalization,
    count_nan_or_sentinel,
    grep_patterns,
)


def test_classify_audio_normalization_peak_normalized():
    rng = np.random.default_rng(0)
    peak_db = np.concatenate([np.full(95, -1.0), rng.normal(-10, 3, 5)])
    rms_db = rng.normal(-20, 5, 100)  # không cần chặt, vì peak đã đủ để quyết định

    result = classify_audio_normalization(peak_db, rms_db)

    assert result["label"] == "peak_normalized"
    assert result["pct_near_mode_peak"] >= 0.95


def test_classify_audio_normalization_loudness_normalized():
    rng = np.random.default_rng(1)
    peak_db = rng.normal(-5, 4, 100)  # đa dạng, không có mode nổi bật
    rms_db = -20 + rng.normal(0, 0.1, 100)  # std rất nhỏ, < 1 dB

    result = classify_audio_normalization(peak_db, rms_db)

    assert result["label"] == "loudness_normalized"
    assert result["rms_std_db"] < 1.0


def test_classify_audio_normalization_not_normalized():
    rng = np.random.default_rng(2)
    peak_db = rng.normal(-5, 4, 100)
    rms_db = rng.normal(-20, 5, 100)

    result = classify_audio_normalization(peak_db, rms_db)

    assert result["label"] == "not_normalized"


def test_audio_id_diff():
    result = audio_id_diff(["a", "b", "c"], ["b", "c", "d"])

    assert result["missing_in_features"] == ["a"]
    assert result["missing_in_metadata"] == ["d"]
    assert result["n_metadata"] == 3
    assert result["n_features"] == 3


def test_count_nan_or_sentinel():
    series = pd.Series([1.0, None, 0.0, 0.0, 2.0])

    result = count_nan_or_sentinel(series, sentinel_values=[0.0])

    assert result["n_nan"] == 1
    assert result["sentinel_counts"]["0.0"] == 2
    assert result["n_total"] == 5


def test_grep_patterns_finds_match(tmp_path):
    (tmp_path / "pipeline.py").write_text("x = np.max(np.abs(signal))\n", encoding="utf-8")

    hits = grep_patterns(tmp_path, [r"np\.max\(np\.abs"])

    assert len(hits[r"np\.max\(np\.abs"]) == 1


def test_grep_patterns_empty_when_no_code():
    hits = grep_patterns(Path("does_not_exist_dir_xyz"), [r"loudnorm"])

    assert hits[r"loudnorm"] == []
