import pandas as pd

from evaluation.p3 import (
    MELD_MAIN_CHARACTERS,
    c2_association_table,
    c2_neutral_sensitivity,
    c3_spearman_matrix,
    cramers_v_for_group,
    filter_meld_main_characters,
)


def _meld_like_df(strong_association: bool, n_per_character: int = 20) -> pd.DataFrame:
    rows = []
    characters = MELD_MAIN_CHARACTERS + ["Gunther"]  # Gunther không phải 6 nhân vật chính
    for ci, character in enumerate(characters):
        for i in range(n_per_character):
            if strong_association:
                tok_f0 = 1 if character in ("Chandler", "Joey", "Ross") else 0
            else:
                tok_f0 = i % 2  # không liên quan tới character
            rows.append(
                {
                    "speaker_id": character,
                    "gender": "M" if character in ("Chandler", "Joey", "Ross") else "F",
                    "tok_F0": tok_f0,
                    "tok_ENERGY": i % 2,
                    "tok_RATE": i % 2,
                    "tok_PAUSE": i % 2,
                    "dialog_id": f"d{ci}_{i // 2}",
                    "emotion_4class": "NEUTRAL" if i % 3 == 0 else "ANGER",
                    "f0_mean": 100.0 + i,
                    "energy_mean": 0.5,
                    "speaking_rate": 3.0,
                    "pause_ratio": 0.1,
                    "duration_sec": 2.0,
                }
            )
    return pd.DataFrame(rows)


def test_filter_meld_main_characters_drops_minor_characters():
    df = _meld_like_df(strong_association=True)

    filtered = filter_meld_main_characters(df)

    assert set(filtered["speaker_id"].unique()) == set(MELD_MAIN_CHARACTERS)
    assert "Gunther" not in filtered["speaker_id"].unique()


def test_cramers_v_for_group_activates_on_strong_association():
    df = filter_meld_main_characters(_meld_like_df(strong_association=True))

    result = cramers_v_for_group(df, "tok_F0", "speaker_id", cluster_col="dialog_id", n_boot=100, seed=2026)

    assert result["activated"] is True
    assert result["point"] >= 0.30


def test_cramers_v_for_group_not_activated_when_independent():
    df = filter_meld_main_characters(_meld_like_df(strong_association=False))

    result = cramers_v_for_group(df, "tok_F0", "speaker_id", cluster_col="dialog_id", n_boot=100, seed=2026)

    assert result["activated"] is False
    assert result["point"] < 0.30


def test_c2_association_table_has_one_row_per_token_plus_gender():
    df = filter_meld_main_characters(_meld_like_df(strong_association=True))

    table = c2_association_table(df, n_boot=50, seed=2026)

    assert len(table) == 5  # 4 token x speaker_id + 1 x gender
    assert "activated" in table.columns


def test_c2_neutral_sensitivity_only_uses_neutral_rows():
    df = filter_meld_main_characters(_meld_like_df(strong_association=True))

    table = c2_neutral_sensitivity(df, n_boot=50, seed=2026)

    assert len(table) == 5


def test_c3_spearman_matrix_includes_highlighted_pairs():
    df = _meld_like_df(strong_association=True)

    result = c3_spearman_matrix(df)

    assert "RATE_PAUSE" in result["highlighted_pairs"]
    assert "ENERGY_PAUSE" in result["highlighted_pairs"]
    assert "inv_duration_sec" in result["matrix"].columns
