import pandas as pd
import pytest

from evaluation.p1_groundtruth import iemocap_p1_groundtruth, iemocap_p1_groundtruth_f2


def _write(path, content):
    path.write_text(content, encoding="utf-8")


def _build_hand_checked_fixture(tmp_path):
    """3 âm tiết; khoảng lặng nội tại: 1 x 0,1s (SIL_gap1, dưới ngưỡng 0,15s),
    1 x 0,2s (SIL_gap2, trên ngưỡng); im lặng đầu (0,1s) và cuối (0,1s) câu.
    Khung 10ms (frame_period_s=0,01)."""
    root = tmp_path
    fa_dir = root / "Session1" / "sentences" / "ForcedAlignment" / "FakeDialog"
    fa_dir.mkdir(parents=True)

    _write(
        fa_dir / "FakeUtt.syseg",
        "  SFrm  EFrm Syllable\n"
        "    10    19 AX\n"
        "    30    39 K\n"
        "    60    69 IY\n",
    )
    _write(
        fa_dir / "FakeUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n"
        "\t    0     9      100 SIL\n"
        "\t   10    19      200 K\n"
        "\t   20    29      100 SIL\n"
        "\t   30    39      200 AX\n"
        "\t   40    59      100 SIL\n"
        "\t   60    69      200 IY\n"
        "\t   70    79      100 SIL\n"
        " Total score:     1000\n",
    )

    metadata = pd.DataFrame(
        [
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "FakeUtt",
                "duration_wav": 0.80,
                "split": "train",
                "has_alignment": True,
            }
        ]
    )
    return metadata, root


def test_iemocap_p1_groundtruth_f2_hand_checked_sentence(tmp_path):
    metadata, root = _build_hand_checked_fixture(tmp_path)

    result = iemocap_p1_groundtruth_f2(metadata, root)
    assert list(result["audio_id"]) == ["FakeUtt"]
    row = result.iloc[0]

    # 5 cột cũ: tính tay theo đúng định nghĩa đang dùng (sil_ratio_internal
    # KHÔNG áp ngưỡng 0,15s khi cộng, chỉ cắt bỏ khối SIL liên tục đầu/cuối).
    assert row["n_syllables"] == 3
    assert row["syl_rate_total"] == pytest.approx(3 / 0.80)
    assert row["sil_ratio_all"] == pytest.approx(0.50 / 0.80)
    assert row["sil_ratio_internal"] == pytest.approx(0.30 / 0.80)  # 0,1s + 0,2s, không lọc ngưỡng
    assert row["n_internal_pauses"] == 1  # chỉ khoảng 0,2s đạt ngưỡng 0,15s

    # 2 cột mới: đoạn phát âm = [0,10s; 0,70s] (âm tiết đầu->cuối), span=0,60s.
    # Chỉ khoảng lặng >=0,15s trong đoạn đó được tính (khoảng 0,1s bị loại).
    assert row["syl_rate_artic"] == pytest.approx(3 / (0.60 - 0.20))  # 3 / 0,40 = 7,5
    assert row["sil_ratio_internal_f2"] == pytest.approx(0.20 / 0.60)  # ~0,3333
    assert row["f2_status"] == "ok"

    # Khẳng định rõ: 2 định nghĩa khác nhau trên câu này (khác cả ngưỡng lọc
    # lẫn mẫu số) -> sil_ratio_internal != sil_ratio_internal_f2.
    assert row["sil_ratio_internal"] != pytest.approx(row["sil_ratio_internal_f2"])


def test_iemocap_p1_groundtruth_f2_zero_syllables_gives_nan_and_status(tmp_path):
    """Câu không có âm tiết nào (vd chỉ [BREATHING]): không có đoạn phát âm
    -> cả 2 cột mới = NaN, f2_status = 'no_syllable'."""
    root = tmp_path
    fa_dir = root / "Session1" / "sentences" / "ForcedAlignment" / "FakeDialog"
    fa_dir.mkdir(parents=True)
    _write(fa_dir / "FakeUtt.syseg", "  SFrm  EFrm Syllable\n")
    _write(
        fa_dir / "FakeUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n\t    0    99      100 SIL\n",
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
            }
        ]
    )

    result = iemocap_p1_groundtruth_f2(metadata, root)
    row = result.iloc[0]
    assert row["n_syllables"] == 0
    assert pd.isna(row["syl_rate_artic"])
    assert pd.isna(row["sil_ratio_internal_f2"])
    assert row["f2_status"] == "no_syllable"


def test_iemocap_p1_groundtruth_f2_old_columns_match_original_function(tmp_path):
    """5 cột cũ phải khớp 100% với iemocap_p1_groundtruth (hàm Việc 2, không
    sửa) trên cùng dữ liệu — đảm bảo hàm _f2 không vô tình đổi định nghĩa cũ."""
    metadata, root = _build_hand_checked_fixture(tmp_path)

    old_result = iemocap_p1_groundtruth(metadata, root)
    new_result = iemocap_p1_groundtruth_f2(metadata, root)

    old_cols = ["n_syllables", "syl_rate_total", "sil_ratio_all", "sil_ratio_internal", "n_internal_pauses"]
    pd.testing.assert_frame_equal(old_result[old_cols], new_result[old_cols])


def test_iemocap_p1_groundtruth_f2_excludes_val_and_no_alignment(tmp_path):
    metadata, root = _build_hand_checked_fixture(tmp_path)
    metadata = pd.concat(
        [
            metadata,
            pd.DataFrame(
                [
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
            ),
        ],
        ignore_index=True,
    )

    result = iemocap_p1_groundtruth_f2(metadata, root)
    assert list(result["audio_id"]) == ["FakeUtt"]


def test_iemocap_p1_groundtruth_f2_blocks_test_split_without_final_comparison(tmp_path):
    metadata = pd.DataFrame(
        [
            {
                "session": 5,
                "dialog_id": "FakeDialogTest",
                "audio_id": "FakeTestUtt",
                "duration_wav": 1.0,
                "split": "test",
                "has_alignment": True,
            }
        ]
    )
    with pytest.raises(RuntimeError):
        iemocap_p1_groundtruth_f2(metadata, tmp_path, splits=("test",))


def test_iemocap_p1_groundtruth_f2_merges_contiguous_sil_pieces(tmp_path):
    """2 đoạn SIL liền nhau 0,1s + 0,1s (mỗi đoạn dưới ngưỡng riêng) nằm giữa
    câu -> phải được GỘP thành 1 khoảng lặng 0,2s (đạt ngưỡng 0,15s), không bị
    bỏ sót như khi lọc ngưỡng theo từng đoạn rời (mục E2-E3)."""
    root = tmp_path
    fa_dir = root / "Session1" / "sentences" / "ForcedAlignment" / "FakeDialog"
    fa_dir.mkdir(parents=True)

    _write(
        fa_dir / "FakeUtt.syseg",
        "  SFrm  EFrm Syllable\n"
        "    10    19 AX\n"
        "    40    49 K\n",
    )
    _write(
        fa_dir / "FakeUtt.phseg",
        "\t SFrm  EFrm   SegAScr Phone\n"
        "\t    0     9      100 SIL\n"
        "\t   10    19      200 AX\n"
        "\t   20    29      100 SIL\n"
        "\t   30    39      100 SIL\n"
        "\t   40    49      200 K\n"
        "\t   50    59      100 SIL\n"
        " Total score:     1000\n",
    )

    metadata = pd.DataFrame(
        [
            {
                "session": 1,
                "dialog_id": "FakeDialog",
                "audio_id": "FakeUtt",
                "duration_wav": 0.60,
                "split": "train",
                "has_alignment": True,
            }
        ]
    )

    result = iemocap_p1_groundtruth_f2(metadata, root)
    row = result.iloc[0]

    # Đoạn phát âm = [0,10s; 0,50s], span = 0,40s. 2 đoạn SIL (20-29, 30-39)
    # liền nhau (end_s đoạn trước 0,30 == start_s đoạn sau 0,30) -> gộp thành
    # 1 khoảng 0,20s, ĐẠT ngưỡng 0,15s -> được tính (khác nếu lọc riêng từng
    # đoạn 0,1s, cả hai đều dưới ngưỡng, sẽ bị bỏ sót hoàn toàn).
    assert row["f2_status"] == "ok"
    assert row["syl_rate_artic"] == pytest.approx(2 / (0.40 - 0.20))  # 2 / 0,20 = 10,0
    assert row["sil_ratio_internal_f2"] == pytest.approx(0.20 / 0.40)  # 0,5

    # 5 cột cũ KHÔNG đổi logic (vẫn lọc/stripping như Việc 2, không gộp run):
    # sil_ratio_internal (cũ) đã cộng cả 2 đoạn (không lọc ngưỡng khi cộng,
    # chỉ strip lead/trail) nên trùng giá trị 0,20/0,60 — nhưng n_internal_pauses
    # (đếm theo ngưỡng TỪNG đoạn rời, không gộp) vẫn phải = 0.
    assert row["sil_ratio_internal"] == pytest.approx(0.20 / 0.60)
    assert row["n_internal_pauses"] == 0
