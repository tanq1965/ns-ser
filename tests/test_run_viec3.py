import pandas as pd
import pytest

from evaluation.features import load_feature_table


def test_viec3_blocks_test_split_without_final_comparison(tmp_path):
    """Yêu cầu split='test' mà không có --final-comparison thì bị chặn
    (check_test_seal), đúng ràng buộc của Việc 3: chỉ dùng train/val (mục 6.5
    spec)."""
    df = pd.DataFrame(
        {
            "audio_id": ["a1"],
            "dataset": ["IEMOCAP"],
            "split": ["test"],
            "dialog_id": ["d1"],
            "speaker_id": ["Ses05_F"],
            "gender": ["F"],
            "emotion_4class": ["ANGER"],
            "duration_sec": [1.0],
            "f0_mean": [100.0],
            "energy_mean": [0.1],
            "speaking_rate": [1.0],
            "pause_ratio": [0.1],
            "num_pauses": [1],
            "tok_F0": [1],
            "tok_ENERGY": [1],
            "tok_RATE": [1],
            "tok_PAUSE": [1],
            "threshold_version": ["IEMOCAP_train_2026-11-02"],
        }
    )
    path = tmp_path / "features_test.csv"
    df.to_csv(path, index=False)

    with pytest.raises(RuntimeError):
        load_feature_table(path, final_comparison=False)

    load_feature_table(path, final_comparison=True)  # không raise khi có cờ
