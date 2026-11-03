"""Phần A — đáp án cho [P1-RATE] (docs/specs/spec_viec2_K_P3_P1rate.md).

A1: IEMOCAP từ forced alignment (chỉ train, chỉ câu has_alignment).
A2: MELD từ transcript (CMU Pronouncing Dictionary).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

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
