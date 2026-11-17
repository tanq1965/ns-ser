import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_decomposition import (  # noqa: E402
    check_decomposition_metrics,
    check_labels_match_metadata,
    check_no_nan_predictions,
    check_rule_v1_independent,
    check_rule_v2_independent,
    check_utterance_ids,
    independent_infer_rule,
    independent_rule_v2_label,
    independent_ua_recall,
)


def _base_pred_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "audio_id": ["a1", "a2", "a3", "a4"],
            "dialog_id": ["d1", "d1", "d2", "d2"],
            "split": ["train"] * 4,
            "emotion_4class": ["ANGER", "HAPPY", "NEUTRAL", "SAD"],
            "tok_F0": [1, 1, 0, 0],
            "tok_ENERGY": [1, 1, 0, 0],
            "tok_RATE": [1, 0, 0, 0],
            "tok_PAUSE": [0, 1, 0, 1],
            "k": [3, 2, 0, 0],
            "pred_C16": ["ANGER", "HAPPY", "NEUTRAL", "SAD"],
            "pred_C4": ["ANGER", "HAPPY", "NEUTRAL", "SAD"],
            "pred_infer": ["ANGER", "HAPPY", "NEUTRAL", "SAD"],
        }
    )


def _base_meta_split() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "audio_id": ["a1", "a2", "a3", "a4"],
            "emotion_4class": ["ANGER", "HAPPY", "NEUTRAL", "SAD"],
        }
    )


# --- (a) utterance_id ---


def test_check_utterance_ids_passes_on_clean_data():
    report = check_utterance_ids(_base_pred_df(), _base_meta_split())
    assert report["passed"]
    assert report["n_missing_vs_meta"] == 0
    assert report["n_extra_vs_meta"] == 0
    assert report["n_duplicated_in_pred"] == 0


def test_check_utterance_ids_catches_missing_row():
    pred_df = _base_pred_df().drop(index=3).reset_index(drop=True)  # xoa 1 dong (a4)
    report = check_utterance_ids(pred_df, _base_meta_split())
    assert not report["passed"]
    assert report["n_missing_vs_meta"] == 1
    assert "a4" in report["missing_examples"]


def test_check_utterance_ids_catches_duplicate():
    pred_df = pd.concat([_base_pred_df(), _base_pred_df().iloc[[0]]], ignore_index=True)
    report = check_utterance_ids(pred_df, _base_meta_split())
    assert not report["passed"]
    assert report["n_duplicated_in_pred"] == 1


# --- (b) nhan khop metadata ---


def test_check_labels_match_metadata_passes_on_clean_data():
    report = check_labels_match_metadata(_base_pred_df(), _base_meta_split())
    assert report["passed"]
    assert report["n_mismatch"] == 0


def test_check_labels_match_metadata_catches_flipped_label():
    pred_df = _base_pred_df()
    pred_df.loc[0, "emotion_4class"] = "SAD"  # dao nhan 1 dong (a1: ANGER -> SAD)
    report = check_labels_match_metadata(pred_df, _base_meta_split())
    assert not report["passed"]
    assert report["n_mismatch"] == 1
    assert "a1" in report["mismatch_audio_ids"]


# --- (c) luat v1 doc lap ---


def test_independent_infer_rule_matches_all_16_combinations():
    """Bang su thatdung dinh nghia R_ANGER/R_HAPPY/R_SAD/R_NEUTRAL
    (knowledge/rules/emotion.yaml), tinh tay cho 16 to hop token."""
    expected = {}
    for f0 in (0, 1):
        for en in (0, 1):
            for ra in (0, 1):
                for pa in (0, 1):
                    arousal_high = (f0 + en + ra) >= 2
                    if arousal_high and pa == 0:
                        label = "ANGER"
                    elif arousal_high and pa == 1:
                        label = "HAPPY"
                    elif not arousal_high and pa == 1:
                        label = "SAD"
                    else:
                        label = "NEUTRAL"
                    expected[(f0, en, ra, pa)] = label

    combos = list(expected.keys())
    f0_arr = np.array([c[0] for c in combos])
    en_arr = np.array([c[1] for c in combos])
    ra_arr = np.array([c[2] for c in combos])
    pa_arr = np.array([c[3] for c in combos])
    result = independent_infer_rule(f0_arr, en_arr, ra_arr, pa_arr)
    for combo, label in zip(combos, result):
        assert label == expected[combo], combo


def test_check_rule_v1_independent_passes_on_clean_data():
    report = check_rule_v1_independent(_base_pred_df())
    assert report["passed"]
    assert report["n_mismatch"] == 0


def test_check_rule_v1_independent_catches_wrong_pred_infer():
    pred_df = _base_pred_df()
    pred_df.loc[1, "pred_infer"] = "SAD"  # a2: tok=(1,1,0,0) HIGH+PAUSE=1 -> dung la HAPPY, ep thanh SAD
    report = check_rule_v1_independent(pred_df)
    assert not report["passed"]
    assert report["n_mismatch"] == 1
    assert "a2" in report["mismatch_audio_ids"]


# --- (d) UA/recall tinh lai ---


def test_independent_ua_recall_simple_case():
    y_true = np.array(["ANGER", "ANGER", "HAPPY", "HAPPY"])
    y_pred = np.array(["ANGER", "HAPPY", "HAPPY", "HAPPY"])
    ua, recall = independent_ua_recall(y_true, y_pred)
    assert recall["ANGER"] == 0.5
    assert recall["HAPPY"] == 1.0
    assert np.isnan(recall["NEUTRAL"])
    assert ua == pytest.approx((0.5 + 1.0) / 2)


def test_check_decomposition_metrics_passes_when_saved_matches():
    pred_df = _base_pred_df()
    y_true = pred_df["emotion_4class"].to_numpy(dtype=object)
    ua_c16, recall_c16 = independent_ua_recall(y_true, pred_df["pred_C16"].to_numpy(dtype=object))
    ua_c4, recall_c4 = independent_ua_recall(y_true, pred_df["pred_C4"].to_numpy(dtype=object))
    ua_infer, recall_infer = independent_ua_recall(y_true, pred_df["pred_infer"].to_numpy(dtype=object))
    saved_ua = {"C16": ua_c16, "C4": ua_c4, "infer": ua_infer}
    saved_recall = {"C16": recall_c16, "C4": recall_c4, "infer": recall_infer}

    report = check_decomposition_metrics(pred_df, saved_ua, saved_recall)
    assert report["passed"]


def test_check_decomposition_metrics_catches_tampered_saved_value():
    pred_df = _base_pred_df()
    y_true = pred_df["emotion_4class"].to_numpy(dtype=object)
    ua_c16, recall_c16 = independent_ua_recall(y_true, pred_df["pred_C16"].to_numpy(dtype=object))
    ua_c4, recall_c4 = independent_ua_recall(y_true, pred_df["pred_C4"].to_numpy(dtype=object))
    ua_infer, recall_infer = independent_ua_recall(y_true, pred_df["pred_infer"].to_numpy(dtype=object))
    saved_ua = {"C16": ua_c16 + 0.1, "C4": ua_c4, "infer": ua_infer}  # lam lech so voi file goc
    saved_recall = {"C16": recall_c16, "C4": recall_c4, "infer": recall_infer}

    report = check_decomposition_metrics(pred_df, saved_ua, saved_recall)
    assert not report["passed"]
    assert not report["C16"]["passed"]


# --- (e) pred_C16/pred_C4 khong NaN ---


def test_check_no_nan_predictions_passes_on_clean_data():
    report = check_no_nan_predictions(_base_pred_df())
    assert report["passed"]
    assert report["n_nan_pred_C16"] == 0
    assert report["n_nan_pred_C4"] == 0


def test_check_no_nan_predictions_catches_nan_c16():
    pred_df = _base_pred_df()
    pred_df.loc[0, "pred_C16"] = np.nan
    report = check_no_nan_predictions(pred_df)
    assert not report["passed"]
    assert report["n_nan_pred_C16"] == 1
    assert "a1" in report["nan_audio_ids_C16"]


# --- kiem doc lap bo luat nac 1 (--rule-set) ---


def _base_pred_df_v2() -> pd.DataFrame:
    df = _base_pred_df()
    # a1: k=3 (F0=1,EN=1,RATE=1) -> r2b_on_a voi energy_top_tertile=1 -> ANGER
    # a2: k=2 (F0=1,EN=1,RATE=0) -> k thuoc {1,2} -> NEUTRAL
    # a3: k=0 (F0=0,EN=0,RATE=0), pause=0 -> SAD (r2b_on_a KHONG tach k=0 theo PAUSE, khac r2c)
    # a4: k=0 (F0=0,EN=0,RATE=0), pause=1 -> SAD (cung nhu a3, PAUSE khong anh huong o r2b_on_a)
    df["energy_top_tertile"] = [1, 0, 0, 0]
    df["pred_infer"] = ["ANGER", "NEUTRAL", "SAD", "SAD"]  # dung theo r2b_on_a cho tung dong
    return df


def test_independent_rule_v2_label_r2b_on_a_matches_hand_derivation():
    df = _base_pred_df_v2()
    result = independent_rule_v2_label(
        "r2b_on_a",
        df["tok_F0"].to_numpy(),
        df["tok_ENERGY"].to_numpy(),
        df["tok_RATE"].to_numpy(),
        df["tok_PAUSE"].to_numpy(),
        df["energy_top_tertile"].to_numpy(),
    )
    assert list(result) == list(df["pred_infer"])


def test_check_rule_v2_independent_passes_on_clean_data():
    report = check_rule_v2_independent(_base_pred_df_v2(), "r2b_on_a")
    assert report["passed"]
    assert report["n_mismatch"] == 0


def test_check_rule_v2_independent_catches_mismatch():
    df = _base_pred_df_v2()
    df.loc[0, "pred_infer"] = "HAPPY"  # dung la ANGER (k=3, energy_top_tertile=1)
    report = check_rule_v2_independent(df, "r2b_on_a")
    assert not report["passed"]
    assert report["n_mismatch"] == 1
    assert "a1" in report["mismatch_audio_ids"]


def test_check_rule_v2_independent_raises_without_energy_top_tertile_column():
    df = _base_pred_df()  # khong co cot energy_top_tertile
    with pytest.raises(ValueError):
        check_rule_v2_independent(df, "r2b_on_a")
