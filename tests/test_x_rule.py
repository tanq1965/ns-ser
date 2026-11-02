import pandas as pd
import pytest

from evaluation.x_rule import check_token_consistency, make_folds


def test_make_folds_no_dialog_id_split_across_folds():
    """Chia fold theo dialog_id: mỗi dialog_id chỉ thuộc đúng 1 fold, không
    dialog_id nào (và câu nào của hội thoại đó) nằm ở 2 fold khác nhau (mục 6.4
    spec)."""
    dialog_ids = [f"d{i}" for i in range(23)]  # không chia hết cho 5 -> nhóm lệch nhau <=1
    folds = make_folds(dialog_ids, n_folds=5, seed=2026)

    assert len(folds) == 5
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == len(dialog_ids)

    seen = set()
    for fold in folds:
        fold_set = set(fold.tolist())
        assert not (fold_set & seen), "1 dialog_id xuất hiện ở >1 fold"
        seen |= fold_set
    assert seen == set(dialog_ids)


def test_check_token_consistency_passes_when_tok_matches_median_rule():
    df = pd.DataFrame(
        {
            "audio_id": [f"a{i}" for i in range(6)],
            "f0_mean": [100.0, 200.0, 50.0, 300.0, 10.0, 400.0],
            "energy_mean": [0.1, 0.2, 0.05, 0.3, 0.01, 0.4],
            "speaking_rate": [1.0, 2.0, 0.5, 3.0, 0.1, 4.0],
            "pause_ratio": [0.1, 0.2, 0.05, 0.3, 0.01, 0.4],
        }
    )
    thresholds = {col: df[col].median() for col in ["f0_mean", "energy_mean", "speaking_rate", "pause_ratio"]}
    df["tok_F0"] = (df["f0_mean"] >= thresholds["f0_mean"]).astype(int)
    df["tok_ENERGY"] = (df["energy_mean"] >= thresholds["energy_mean"]).astype(int)
    df["tok_RATE"] = (df["speaking_rate"] >= thresholds["speaking_rate"]).astype(int)
    df["tok_PAUSE"] = (df["pause_ratio"] >= thresholds["pause_ratio"]).astype(int)

    report = check_token_consistency(df)
    assert all(v["n_mismatch"] == 0 for v in report.values())


def test_check_token_consistency_raises_on_mismatch_and_does_not_silently_pass():
    """1 dòng bị sửa lệch tok -> phải raise, không âm thầm bỏ qua (mục 6.7
    spec)."""
    df = pd.DataFrame(
        {
            "audio_id": [f"a{i}" for i in range(6)],
            "f0_mean": [100.0, 200.0, 50.0, 300.0, 10.0, 400.0],
            "energy_mean": [0.1, 0.2, 0.05, 0.3, 0.01, 0.4],
            "speaking_rate": [1.0, 2.0, 0.5, 3.0, 0.1, 4.0],
            "pause_ratio": [0.1, 0.2, 0.05, 0.3, 0.01, 0.4],
        }
    )
    thresholds = {col: df[col].median() for col in ["f0_mean", "energy_mean", "speaking_rate", "pause_ratio"]}
    df["tok_F0"] = (df["f0_mean"] >= thresholds["f0_mean"]).astype(int)
    df["tok_ENERGY"] = (df["energy_mean"] >= thresholds["energy_mean"]).astype(int)
    df["tok_RATE"] = (df["speaking_rate"] >= thresholds["speaking_rate"]).astype(int)
    df["tok_PAUSE"] = (df["pause_ratio"] >= thresholds["pause_ratio"]).astype(int)

    # Sửa lệch 1 dòng.
    df.loc[0, "tok_F0"] = 1 - df.loc[0, "tok_F0"]

    with pytest.raises(RuntimeError):
        check_token_consistency(df)
