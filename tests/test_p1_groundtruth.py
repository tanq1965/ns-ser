import pandas as pd
import pytest

from evaluation.p1_groundtruth import (
    count_syllables_cmu,
    iemocap_p1_groundtruth,
    meld_p1_syllables,
    normalize_meld_text,
)


def test_count_syllables_cmu_sample_words():
    # Kiểm thử bắt buộc theo spec: "emotion" (3), "excuse" (2), "I" (1).
    n, is_oov = count_syllables_cmu("emotion")
    assert (n, is_oov) == (3, False)

    n, is_oov = count_syllables_cmu("excuse")
    assert (n, is_oov) == (2, False)

    n, is_oov = count_syllables_cmu("I")
    assert (n, is_oov) == (1, False)


def test_count_syllables_cmu_oov_fallback_counts_vowel_groups():
    n, is_oov = count_syllables_cmu("zzxqpfgh")  # không có nguyên âm, không có trong dict
    assert is_oov is True
    assert n == 1  # tối thiểu 1


def test_normalize_meld_text_fixes_known_encoding_and_strips_punctuation():
    text = normalize_meld_text("Oh\x92s that, right?!")
    assert "\x92" not in text
    assert "," not in text
    assert "?" not in text
    assert "'" in text  # apostrophe giữ lại


def test_meld_p1_syllables_counts_and_oov_rate():
    df = pd.DataFrame(
        [
            {"audio_id": "u1", "Utterance": "I excuse emotion"},
            {"audio_id": "u2", "Utterance": "zzxqpfgh"},
        ]
    )

    result = meld_p1_syllables(df)

    row1 = result[result["audio_id"] == "u1"].iloc[0]
    assert row1["n_syllables"] == 1 + 2 + 3
    assert row1["oov_rate"] == pytest.approx(0.0)

    row2 = result[result["audio_id"] == "u2"].iloc[0]
    assert row2["oov_rate"] == pytest.approx(1.0)


def _write(path, content):
    path.write_text(content, encoding="utf-8")


def test_iemocap_p1_groundtruth_computes_expected_columns(tmp_path):
    root = tmp_path
    fa_dir = root / "Session1" / "sentences" / "ForcedAlignment" / "FakeDialog"
    fa_dir.mkdir(parents=True)

    _write(
        fa_dir / "FakeUtt.syseg",
        "  SFrm  EFrm Syllable\n"
        "    10    20 AX\n"
        "    21    35 K_T\n"
        "    65    80 IY\n",
    )
    _write(
        fa_dir / "FakeUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n"
        "\t    0     9      100 SIL\n"
        "\t   10    49      200 K\n"
        "\t   50    64      300 SIL\n"
        "\t   65    99      400 AX\n"
        "\t  100   109      100 SIL\n"
        " Total score:     1000\n",
    )

    metadata = pd.DataFrame(
        [
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "FakeUtt",
                "duration_wav": 2.0,
                "split": "train",
                "has_alignment": True,
            },
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "ExcludedVal",
                "duration_wav": 1.0,
                "split": "val",
                "has_alignment": True,
            },
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "ExcludedNoAlign",
                "duration_wav": 1.0,
                "split": "train",
                "has_alignment": False,
            },
        ]
    )

    result = iemocap_p1_groundtruth(metadata, root)

    assert list(result["audio_id"]) == ["FakeUtt"]
    row = result.iloc[0]
    assert row["n_syllables"] == 3
    assert row["syl_rate_total"] == pytest.approx(1.5)
    assert row["sil_ratio_all"] == pytest.approx(0.35 / 2.0)
    assert row["sil_ratio_internal"] == pytest.approx(0.15 / 2.0)
    assert row["n_internal_pauses"] == 1


def test_iemocap_p1_groundtruth_only_checks_requested_splits(tmp_path):
    root = tmp_path
    fa_dir = root / "Session1" / "sentences" / "ForcedAlignment" / "FakeDialog"
    fa_dir.mkdir(parents=True)
    _write(fa_dir / "FakeUtt.syseg", "  SFrm  EFrm Syllable\n    10    20 AX\n")
    _write(
        fa_dir / "FakeUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n\t    0     9      100 SIL\n\t   10    19      200 AX\n",
    )

    metadata = pd.DataFrame(
        [
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "FakeUtt",
                "duration_wav": 1.0,
                "split": "train",
                "has_alignment": True,
            },
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "FakeVal",
                "duration_wav": 1.0,
                "split": "val",
                "has_alignment": True,
            },
            {
                # split="test" co mat trong metadata (nhu metadata.csv thuc) nhung
                # KHONG nam trong splits=("train",) duoc yeu cau -> khong bi
                # check_test_seal kiem, khong bi trich (dung hanh vi da sua).
                "session": 5,
                "dialog_id": "FakeDialogTest",
                "audio_id": "FakeTestUtt",
                "duration_wav": 1.0,
                "split": "test",
                "has_alignment": True,
            },
        ]
    )

    result = iemocap_p1_groundtruth(metadata, root, splits=("train",))

    assert list(result["audio_id"]) == ["FakeUtt"]


def test_iemocap_p1_groundtruth_blocks_requested_test_split_without_final_comparison(tmp_path):
    root = tmp_path
    metadata = pd.DataFrame(
        [
            {
                "session": 5,
                "dialog_id": "FakeDialogTest",
                "audio_id": "FakeTestUtt",
                "duration_wav": 1.0,
                "split": "test",
                "has_alignment": True,
            },
        ]
    )

    with pytest.raises(RuntimeError):
        iemocap_p1_groundtruth(metadata, root, splits=("test",))


def test_iemocap_p1_groundtruth_allows_requested_test_split_with_final_comparison(tmp_path):
    root = tmp_path  # Van la thu muc gia trong tmp_path, khong phai IEMOCAP_ROOT/data/raw thuc.
    fa_dir = root / "Session5" / "sentences" / "ForcedAlignment" / "FakeDialogTest"
    fa_dir.mkdir(parents=True)
    _write(fa_dir / "FakeTestUtt.syseg", "  SFrm  EFrm Syllable\n    10    20 AX\n")
    _write(
        fa_dir / "FakeTestUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n\t    0     9      100 SIL\n\t   10    19      200 AX\n",
    )

    metadata = pd.DataFrame(
        [
            {
                "session": 5,
                "dialog_id": "FakeDialogTest",
                "audio_id": "FakeTestUtt",
                "duration_wav": 1.0,
                "split": "test",
                "has_alignment": True,
            },
        ]
    )

    result = iemocap_p1_groundtruth(metadata, root, splits=("test",), final_comparison=True)

    assert list(result["audio_id"]) == ["FakeTestUtt"]
