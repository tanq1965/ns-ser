import pandas as pd
import pytest

from evaluation.features import load_feature_table, missing_value_report


def _valid_row(**overrides):
    row = {
        "audio_id": "a1",
        "dataset": "IEMOCAP",
        "split": "train",
        "dialog_id": "d1",
        "speaker_id": "Ses01_F",
        "gender": "F",
        "emotion_4class": "ANGER",
        "duration_sec": 2.0,
        "f0_mean": 180.0,
        "energy_mean": 0.5,
        "speaking_rate": 3.0,
        "pause_ratio": 0.1,
        "num_pauses": 2,
        "tok_F0": 1,
        "tok_ENERGY": 0,
        "tok_RATE": 1,
        "tok_PAUSE": 0,
        "threshold_version": "IEMOCAP_train_2026-10-17",
    }
    row.update(overrides)
    return row


def test_load_feature_table_valid_train(tmp_path):
    df = pd.DataFrame([_valid_row(), _valid_row(audio_id="a2")])
    path = tmp_path / "features_train.csv"
    df.to_csv(path, index=False)

    loaded = load_feature_table(path)

    assert len(loaded) == 2


def test_load_feature_table_missing_column_raises(tmp_path):
    df = pd.DataFrame([_valid_row()]).drop(columns=["f0_mean"])
    path = tmp_path / "features_train.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_feature_table(path)


def test_load_feature_table_bad_dataset_raises(tmp_path):
    df = pd.DataFrame([_valid_row(dataset="RAVDESS")])
    path = tmp_path / "features_train.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_feature_table(path)


def test_load_feature_table_bad_token_raises(tmp_path):
    df = pd.DataFrame([_valid_row(tok_F0=2)])
    path = tmp_path / "features_train.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_feature_table(path)


def test_load_feature_table_test_split_raises_without_final_comparison(tmp_path):
    df = pd.DataFrame([_valid_row(split="test")])
    path = tmp_path / "features_test.csv"
    df.to_csv(path, index=False)

    with pytest.raises(RuntimeError):
        load_feature_table(path)


def test_load_feature_table_test_split_allowed_with_final_comparison(tmp_path):
    df = pd.DataFrame([_valid_row(split="test")])
    path = tmp_path / "features_test.csv"
    df.to_csv(path, index=False)

    loaded = load_feature_table(path, final_comparison=True)
    assert len(loaded) == 1


def test_missing_value_report_counts_nan_without_filling():
    df = pd.DataFrame([_valid_row(), _valid_row(audio_id="a2", f0_mean=None, num_pauses=None)])

    report = missing_value_report(df)

    assert report["f0_mean"] == 1
    assert report["num_pauses"] == 1
    assert df["f0_mean"].isna().sum() == 1  # không bị tự điền
