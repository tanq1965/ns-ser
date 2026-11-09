"""Phần A — đáp án cho [P1-RATE] (docs/specs/spec_viec2_K_P3_P1rate.md).

A1: IEMOCAP từ forced alignment (chỉ train, chỉ câu has_alignment).
A2: MELD từ transcript (CMU Pronouncing Dictionary).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import pronouncing

from data.iemocap import read_phseg, read_syseg
from evaluation.guards import check_test_seal

_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")
_PUNCT_RE = re.compile(r"[^\w\s']")

# Lỗi mã hoá phổ biến đã biết của MELD (curly quotes Windows-1252 đọc nhầm
# UTF-8). CHƯA xác minh trên dữ liệu MELD thật — cần
# rà lại khi có file transcript thật.
_MELD_ENCODING_FIXES = {
    "\x92": "'",
    "\x93": '"',
    "\x94": '"',
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
}


def iemocap_p1_groundtruth(
    metadata: pd.DataFrame,
    root: Union[str, Path],
    frame_period_s: float = 0.01,
    internal_pause_min_s: float = 0.15,
    final_comparison: bool = False,
    splits: tuple = ("train",),
) -> pd.DataFrame:
    """A1: đáp án P1 từ forced alignment IEMOCAP.

    Chỉ lấy câu split ở trong `splits` (mặc định chỉ "train") và
    has_alignment=True. Cột: n_syllables, syl_rate_total, sil_ratio_all,
    sil_ratio_internal, n_internal_pauses (chỉ để mô tả).

    Gọi check_test_seal(split, final_comparison) cho TỪNG split trong
    `splits` (split được yêu cầu xử lý) — KHÔNG cho các giá trị split có
    trong `metadata`. `metadata.csv` thật luôn có split=="test" (Session 5),
    nên lặp theo mọi split có trong metadata khiến mọi lời gọi đều raise, kể
    cả khi chỉ xử lý train (xem docs/decisions.md — phát hiện khi kiểm
    scripts/run_viec2.py Part A). Raise RuntimeError nếu "test" ∈ splits và
    final_comparison=False.
    """
    for split_value in splits:
        check_test_seal(split_value, final_comparison=final_comparison)

    root = Path(root)
    subset = metadata[metadata["split"].isin(splits) & metadata["has_alignment"]]

    records = []
    for row in subset.itertuples():
        base = root / f"Session{row.session}" / "sentences" / "ForcedAlignment" / row.dialog_id
        syseg = read_syseg(base / f"{row.audio_id}.syseg", frame_period_s)
        phseg_all = read_phseg(base / f"{row.audio_id}.phseg", frame_period_s, drop_silence=False)

        duration_wav = row.duration_wav
        n_syllables = len(syseg)
        syl_rate_total = n_syllables / duration_wav

        is_sil = (phseg_all["label"] == "SIL").to_numpy()
        seg_durations = (phseg_all["end_s"] - phseg_all["start_s"]).to_numpy()

        sil_ratio_all = seg_durations[is_sil].sum() / duration_wav

        n = len(is_sil)
        lead_end = 0
        while lead_end < n and is_sil[lead_end]:
            lead_end += 1
        trail_start = n
        while trail_start > lead_end and is_sil[trail_start - 1]:
            trail_start -= 1

        internal_mask = is_sil.copy()
        internal_mask[:lead_end] = False
        internal_mask[trail_start:] = False

        internal_durations = seg_durations[internal_mask]
        sil_ratio_internal = internal_durations.sum() / duration_wav
        n_internal_pauses = int((internal_durations >= internal_pause_min_s).sum())

        records.append(
            {
                "audio_id": row.audio_id,
                "n_syllables": n_syllables,
                "syl_rate_total": syl_rate_total,
                "sil_ratio_all": sil_ratio_all,
                "sil_ratio_internal": sil_ratio_internal,
                "n_internal_pauses": n_internal_pauses,
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=["audio_id", "n_syllables", "syl_rate_total", "sil_ratio_all", "sil_ratio_internal", "n_internal_pauses"],
    )


def _merge_contiguous_sil(seg_start: np.ndarray, seg_end: np.ndarray, is_sil: np.ndarray) -> tuple:
    """Gộp các đoạn SIL liền nhau (theo thứ tự trong .phseg) thành 1 run,
    TRƯỚC khi lọc "nằm trong span" + ngưỡng internal_pause_min_s (mục E1-E2,
    docs/decisions.md entry "2026-11-10" — một khoảng lặng liên tục có thể bị
    .phseg cắt thành nhiều đoạn ngắn, mỗi đoạn lọc ngưỡng riêng sẽ bỏ sót).

    "Liền nhau" = start_s đoạn sau == end_s đoạn trước (tương đương CHÍNH XÁC
    start_frame đoạn sau == end_frame đoạn trước + 1 — đã kiểm thực nghiệm
    trên 252.555 cặp .phseg thật của toàn bộ train, 0 lệch, vì cả hai cùng
    suy từ công thức _frames_to_seconds, src/data/iemocap.py:190-194).
    Không gộp qua đoạn không-SIL (vd 1 âm vị thật nằm giữa 2 đoạn lặng không
    làm chúng thành 1 khoảng lặng).
    """
    merged_start, merged_end, merged_is_sil = [], [], []
    n = len(is_sil)
    i = 0
    while i < n:
        if is_sil[i]:
            j = i
            while j + 1 < n and is_sil[j + 1] and seg_start[j + 1] == seg_end[j]:
                j += 1
            merged_start.append(seg_start[i])
            merged_end.append(seg_end[j])
            merged_is_sil.append(True)
            i = j + 1
        else:
            merged_start.append(seg_start[i])
            merged_end.append(seg_end[i])
            merged_is_sil.append(False)
            i += 1
    return np.array(merged_start), np.array(merged_end), np.array(merged_is_sil)


def iemocap_p1_groundtruth_f2(
    metadata: pd.DataFrame,
    root: Union[str, Path],
    frame_period_s: float = 0.01,
    internal_pause_min_s: float = 0.15,
    final_comparison: bool = False,
    splits: tuple = ("train",),
) -> pd.DataFrame:
    """Đáp án P1 + 2 cột f2 (docs/decisions.md entry "2026-11-10 — Định nghĩa
    thay thế RATE, PAUSE (f2)"): syl_rate_artic, sil_ratio_internal_f2.

    5 cột cũ (n_syllables, syl_rate_total, sil_ratio_all, sil_ratio_internal,
    n_internal_pauses) tính GIỐNG NGUYÊN iemocap_p1_groundtruth — xem entry
    "2026-11-10" mục 1 (báo cáo trước khi viết hàm này) về sự khác biệt với
    2 cột mới. Cùng subset/guard (splits, check_test_seal) với
    iemocap_p1_groundtruth.

    2 cột mới, trên "đoạn phát âm" = [bắt đầu âm tiết đầu, kết thúc âm tiết
    cuối] (theo .syseg), KHÁC mẫu số duration_wav (cả file) của 2 cột cũ:
    - syl_rate_artic = n_syllables / (độ dài đoạn phát âm − tổng khoảng lặng
      nội tại ≥ internal_pause_min_s trong đoạn đó).
    - sil_ratio_internal_f2 = tổng khoảng lặng nội tại ≥ internal_pause_min_s
      trong đoạn đó / độ dài đoạn phát âm.
    Cột f2_status ∈ {"ok", "no_syllable", "nonpositive_time"}:
    - "no_syllable": n_syllables=0 (vd chỉ có [BREATHING]) -> không có đoạn
      phát âm để định nghĩa 2 cột trên -> cả 2 = NaN.
    - "nonpositive_time": đoạn phát âm trừ khoảng lặng ≥ internal_pause_min_s
      còn lại <= 0 (khoảng lặng chiếm hết hoặc vượt đoạn phát âm) -> cả 2 =
      NaN. Chưa gặp trên dữ liệu thật (kiểm A2: 0/6.499 câu), giữ lại để
      không chia cho số âm/0 nếu gặp trường hợp này trên dữ liệu khác.
    - "ok": cả 2 cột tính được bình thường.
    """
    for split_value in splits:
        check_test_seal(split_value, final_comparison=final_comparison)

    root = Path(root)
    subset = metadata[metadata["split"].isin(splits) & metadata["has_alignment"]]

    records = []
    for row in subset.itertuples():
        base = root / f"Session{row.session}" / "sentences" / "ForcedAlignment" / row.dialog_id
        syseg = read_syseg(base / f"{row.audio_id}.syseg", frame_period_s)
        phseg_all = read_phseg(base / f"{row.audio_id}.phseg", frame_period_s, drop_silence=False)

        duration_wav = row.duration_wav
        n_syllables = len(syseg)
        syl_rate_total = n_syllables / duration_wav

        is_sil = (phseg_all["label"] == "SIL").to_numpy()
        seg_start = phseg_all["start_s"].to_numpy()
        seg_end = phseg_all["end_s"].to_numpy()
        seg_durations = seg_end - seg_start

        sil_ratio_all = seg_durations[is_sil].sum() / duration_wav

        n = len(is_sil)
        lead_end = 0
        while lead_end < n and is_sil[lead_end]:
            lead_end += 1
        trail_start = n
        while trail_start > lead_end and is_sil[trail_start - 1]:
            trail_start -= 1

        internal_mask = is_sil.copy()
        internal_mask[:lead_end] = False
        internal_mask[trail_start:] = False

        internal_durations = seg_durations[internal_mask]
        sil_ratio_internal = internal_durations.sum() / duration_wav
        n_internal_pauses = int((internal_durations >= internal_pause_min_s).sum())

        if n_syllables == 0:
            syl_rate_artic = float("nan")
            sil_ratio_internal_f2 = float("nan")
            f2_status = "no_syllable"
        else:
            first_start = float(syseg["start_s"].iloc[0])
            last_end = float(syseg["end_s"].iloc[-1])
            artic_span = last_end - first_start

            merged_start, merged_end, merged_is_sil = _merge_contiguous_sil(seg_start, seg_end, is_sil)
            merged_durations = merged_end - merged_start
            contained = (merged_start >= first_start) & (merged_end <= last_end)
            long_pause_mask = merged_is_sil & contained & (merged_durations >= internal_pause_min_s)
            total_long_pause = merged_durations[long_pause_mask].sum()

            artic_duration = artic_span - total_long_pause
            if artic_duration > 0:
                syl_rate_artic = n_syllables / artic_duration
                sil_ratio_internal_f2 = total_long_pause / artic_span
                f2_status = "ok"
            else:
                syl_rate_artic = float("nan")
                sil_ratio_internal_f2 = float("nan")
                f2_status = "nonpositive_time"

        records.append(
            {
                "audio_id": row.audio_id,
                "n_syllables": n_syllables,
                "syl_rate_total": syl_rate_total,
                "sil_ratio_all": sil_ratio_all,
                "sil_ratio_internal": sil_ratio_internal,
                "n_internal_pauses": n_internal_pauses,
                "syl_rate_artic": syl_rate_artic,
                "sil_ratio_internal_f2": sil_ratio_internal_f2,
                "f2_status": f2_status,
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "audio_id",
            "n_syllables",
            "syl_rate_total",
            "sil_ratio_all",
            "sil_ratio_internal",
            "n_internal_pauses",
            "syl_rate_artic",
            "sil_ratio_internal_f2",
            "f2_status",
        ],
    )


def normalize_meld_text(text: str) -> str:
    """Chuẩn hoá text MELD trước khi đếm âm tiết: sửa lỗi mã hoá đã biết, bỏ dấu câu (giữ apostrophe)."""
    for bad, good in _MELD_ENCODING_FIXES.items():
        text = text.replace(bad, good)
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return _PUNCT_RE.sub(" ", text)


def count_syllables_cmu(word: str) -> tuple[int, bool]:
    """Đếm âm tiết 1 từ bằng CMU dict. Trả (n_syllables, is_oov).

    Từ không có trong từ điển: đếm nhóm nguyên âm (tối thiểu 1).
    """
    phones_list = pronouncing.phones_for_word(word.lower())
    if phones_list:
        return pronouncing.syllable_count(phones_list[0]), False
    vowel_groups = _VOWEL_GROUP_RE.findall(word)
    return max(1, len(vowel_groups)), True


def meld_p1_syllables(
    transcript_df: pd.DataFrame, audio_id_col: str = "audio_id", text_col: str = "Utterance"
) -> pd.DataFrame:
    """A2: đếm âm tiết transcript MELD bằng CMU Pronouncing Dictionary.

    Trả cột audio_id, n_syllables, oov_rate. duration_sec lấy từ bảng đặc
    trưng khi ghép ở Phần D, không tính ở đây.
    """
    records = []
    for row in transcript_df.itertuples():
        text = normalize_meld_text(str(getattr(row, text_col)))
        words = text.split()
        n_syllables = 0
        n_oov = 0
        for word in words:
            n, is_oov = count_syllables_cmu(word)
            n_syllables += n
            n_oov += int(is_oov)

        records.append(
            {
                "audio_id": getattr(row, audio_id_col),
                "n_syllables": n_syllables,
                "oov_rate": (n_oov / len(words)) if words else 0.0,
            }
        )

    return pd.DataFrame.from_records(records, columns=["audio_id", "n_syllables", "oov_rate"])
