import pandas as pd
import pytest

from data.iemocap import (
    LABEL_LINE_RE,
    assign_splits,
    extract_gender,
    map_emotion_4class,
    read_phseg,
    read_syseg,
    read_wdseg,
)
from evaluation.guards import check_test_seal


def test_label_line_regex_matches_script_turn_name():
    line = "[6.2901 - 8.2357]\tSes05M_script01_1_F002\tneu\t[2.5000, 2.5000, 2.5000]\n"
    match = LABEL_LINE_RE.match(line)
    assert match is not None
    start, end, turn_name, emotion_raw, val, act, dom = match.groups()
    assert start == "6.2901"
    assert end == "8.2357"
    assert turn_name == "Ses05M_script01_1_F002"
    assert emotion_raw == "neu"
    assert (val, act, dom) == ("2.5000", "2.5000", "2.5000")


def test_label_line_regex_no_match_on_rater_line():
    line = "C-E2:\tNeutral;\t()\n"
    assert LABEL_LINE_RE.match(line) is None


def test_extract_gender_from_turn_name():
    # Ses05M ở đầu KHÔNG phải giới tính người nói -> phải lấy ra 'F', không phải 'M'.
    assert extract_gender("Ses05M_script01_1_F002") == "F"
    assert extract_gender("Ses01F_impro01_M003") == "M"


def test_extract_gender_raises_when_no_suffix():
    with pytest.raises(ValueError):
        extract_gender("Ses05M_script01_1")


def test_map_emotion_4class():
    assert map_emotion_4class("neu") == "NEUTRAL"
    assert map_emotion_4class("hap") == "HAPPY"
    assert map_emotion_4class("exc") == "HAPPY"
    assert map_emotion_4class("ang") == "ANGER"
    assert map_emotion_4class("sad") == "SAD"
    assert map_emotion_4class("xxx") is None
    assert map_emotion_4class("fru") is None


def _fake_metadata():
    rows = []
    for session, n_dialogs in [(1, 10), (2, 10), (3, 10), (4, 10), (5, 6)]:
        for d in range(n_dialogs):
            dialog_id = f"Ses0{session}_fake{d}"
            for u in range(3):
                rows.append({"session": session, "dialog_id": dialog_id, "audio_id": f"{dialog_id}_{u}"})
    return pd.DataFrame(rows)


def test_assign_splits_no_dialog_leakage_and_session5_is_test():
    df = assign_splits(_fake_metadata(), val_fraction=0.15, seed=2026)

    # Mỗi dialog_id chỉ thuộc đúng 1 split.
    splits_per_dialog = df.groupby("dialog_id")["split"].nunique()
    assert (splits_per_dialog == 1).all()

    # Toàn bộ Session 5 nằm trong test, và chỉ Session 5 ở trong test.
    assert (df.loc[df["session"] == 5, "split"] == "test").all()
    assert (df.loc[df["split"] == "test", "session"] == 5).all()

    # Mỗi session 1-4 có ít nhất 1 dialog val (15% của 10 dialog, min 1 -> 2 theo round-half-up).
    for session in range(1, 5):
        session_df = df[df["session"] == session]
        assert (session_df["split"] == "val").any()
        assert set(session_df["split"].unique()) <= {"train", "val"}


def test_assign_splits_min_1_val_dialog_for_small_session():
    # 3 dialog, 15% ~ 0.45 -> vẫn phải có tối thiểu 1 dialog val.
    rows = []
    for d in range(3):
        dialog_id = f"Ses01_small{d}"
        rows.append({"session": 1, "dialog_id": dialog_id, "audio_id": f"{dialog_id}_0"})
    rows.append({"session": 5, "dialog_id": "Ses05_x", "audio_id": "Ses05_x_0"})
    df = assign_splits(pd.DataFrame(rows), val_fraction=0.15, seed=2026)

    val_dialogs = df.loc[df["split"] == "val", "dialog_id"].unique()
    assert len(val_dialogs) == 1


def test_check_test_seal_raises_without_final_comparison_flag():
    with pytest.raises(RuntimeError):
        check_test_seal(split="test")
    with pytest.raises(RuntimeError):
        check_test_seal(split="test", final_comparison=False)


def test_check_test_seal_allows_final_comparison():
    check_test_seal(split="test", final_comparison=True)  # không raise


def test_check_test_seal_allows_train_and_val():
    check_test_seal(split="train")
    check_test_seal(split="val")


def test_read_wdseg_drops_silence_and_converts_frames_to_seconds(tmp_path):
    content = (
        "\t SFrm  EFrm    SegAScr Word\n"
        "\t    0     7     287440 <s>\n"
        "\t    8    44    1846090 <sil>\n"
        "\t   45    79     186607 EXCUSE(8)\n"
        "\t   80   105     646000 ME(2)\n"
        "\t  106   178    3573065 <sil>\n"
        "\t  179   192     918530 </s>\n"
        " Total score:     7457732\n"
    )
    path = tmp_path / "sample.wdseg"
    path.write_text(content, encoding="utf-8")

    df = read_wdseg(path, frame_period_s=0.01)

    assert list(df["label"]) == ["EXCUSE(8)", "ME(2)"]
    assert df.iloc[0]["start_s"] == pytest.approx(0.45)
    assert df.iloc[0]["end_s"] == pytest.approx(0.80)
    assert df.iloc[1]["start_s"] == pytest.approx(0.80)
    assert df.iloc[1]["end_s"] == pytest.approx(1.06)


def test_read_wdseg_keeps_silence_when_requested(tmp_path):
    content = "\t    0     7     287440 <s>\n Total score:     100\n"
    path = tmp_path / "sample.wdseg"
    path.write_text(content, encoding="utf-8")

    df = read_wdseg(path, frame_period_s=0.01, drop_silence=False)

    assert list(df["label"]) == ["<s>"]


def test_read_syseg_parses_syllables(tmp_path):
    content = (
        "  SFrm  EFrm Syllable\n"
        "    45    50 IX_K\n"
        "    51    79 S_K_Y_UW_Z\n"
        "    80   105 M_IY\n"
    )
    path = tmp_path / "sample.syseg"
    path.write_text(content, encoding="utf-8")

    df = read_syseg(path, frame_period_s=0.01)

    assert list(df["label"]) == ["IX_K", "S_K_Y_UW_Z", "M_IY"]
    assert df.iloc[0]["start_s"] == pytest.approx(0.45)
    assert df.iloc[0]["end_s"] == pytest.approx(0.51)


def test_read_phseg_drops_silence_and_keeps_only_phone_label(tmp_path):
    content = (
        "\t SFrm  EFrm   SegAScr Phone\n"
        "\t    0     7    287440 SIL\n"
        "\t    8    44   1846090 SIL\n"
        "\t   45    47     32274 IX SIL K b\n"
        "\t   48    50    -17465 K IX S i\n"
        "\t  106   178   3573065 SIL\n"
        " Total score:     7457732\n"
    )
    path = tmp_path / "sample.phseg"
    path.write_text(content, encoding="utf-8")

    df = read_phseg(path, frame_period_s=0.01)

    assert list(df["label"]) == ["IX", "K"]
    assert df.iloc[0]["start_s"] == pytest.approx(0.45)
    assert df.iloc[0]["end_s"] == pytest.approx(0.48)
