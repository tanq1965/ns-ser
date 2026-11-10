"""Đo RATE_f2(R-B)/PAUSE_f2 từ 1 file .wav (docs/decisions.md entry
"2026-11-10 — Thử R-B cho RATE", commit e74fa6e).

R-B (đếm nhân âm tiết, nsyll_all): port NGUYÊN
data/external/praat_scripts/syllable_nuclei_v2_2011.praat
(SHA-256 9e3fc4513e09f4393a22e9094a70556c3d123829fc61c05e6300402792647fba),
tham số mặc định của form (dòng 56-58). Khác R-A (v1, 2010): KHÔNG "Subtract
mean"; ngưỡng đỉnh = Q99 − 25dB (không phải trung vị + 0dB); đỉnh phải vừa qua
lọc mindip vừa hữu thanh (To Pitch) VÀ nằm trong khoảng "sounding" của một
TextGrid(silences) riêng của v2 (threshold3, 0,3s, 0,1s — KHÔNG dùng để tính
mẫu số RATE_f2, chỉ để xét điều kiện "sounding").

P-A (khoảng lặng nội tại), span, mẫu số RATE_f2: GIỮ NGUYÊN R-A — import từ
perception.rate_pause_f2, không chép lại (docs/decisions.md:340-341: "Mẫu số
RATE_f2 giữ nguyên: khoảng lặng của P-A").

Chỉ nhận đường dẫn wav — KHÔNG đọc transcript/alignment/nhãn cảm xúc.
"""

from __future__ import annotations

import math
from typing import List

import parselmouth
from parselmouth.praat import call

from perception.rate_pause_f2 import _measure_internal_silence_v3, _read_wav_scaled, _result

# --- R-B: tham số mặc định form của syllable_nuclei_v2_2011.praat (dòng 56-58) ---
_RB_SILENCE_THRESHOLD_DB = -25.0  # form default Silence_threshold_(dB), dòng 56
_RB_MINDIP = 2.0  # form default Minimum_dip_between_peaks_(dB), dòng 57
_RB_MIN_PAUSE_DURATION_S = 0.3  # form default Minimum_pause_duration_(s), dòng 58 (TextGrid riêng của v2)
_RB_MIN_SOUNDING_INTERVAL_S = 0.1  # hardcode trong lệnh "To TextGrid (silences)", dòng 104
_RB_INTENSITY_MIN_PITCH = 50.0  # dòng 85
_RB_PITCH_ARGS = (0.02, 30, 4, "no", 0.03, 0.25, 0.01, 0.35, 0.25, 450)  # dòng 166, giống R-A


def _count_syllable_nuclei_v2(sound: parselmouth.Sound) -> List[float]:
    """Port syllable_nuclei_v2_2011.praat dòng 55-183 (SHA-256
    9e3fc4513e09f4393a22e9094a70556c3d123829fc61c05e6300402792647fba), tham số
    mặc định form (dòng 56-58). KHÔNG port "Subtract mean" (v2 không có lệnh
    này). KHÔNG port speakingtot/npauses (dòng 110-116) — RATE_f2 dùng mẫu số
    của P-A (decisions.md:340-341), không dùng mẫu số riêng của v2.

    Trả thời điểm (giây, đã nhân timecorrection như dòng 187) của các nhân âm
    tiết -> nsyll_all. `sound` không bị sửa tại chỗ (không lệnh nào mutate nó
    ở đây — khác R-A, v2 không có "Subtract mean")."""
    originaldur = sound.get_total_duration()  # dòng 81
    intensity = call(sound, "To Intensity", _RB_INTENSITY_MIN_PITCH, 0, "yes")  # dòng 85

    minint = call(intensity, "Get minimum", 0, 0, "Parabolic")  # dòng 91
    maxint = call(intensity, "Get maximum", 0, 0, "Parabolic")  # dòng 93
    max99int = call(intensity, "Get quantile", 0, 0, 0.99)  # dòng 95
    threshold = max99int + _RB_SILENCE_THRESHOLD_DB  # dòng 97
    threshold2 = maxint - max99int  # dòng 98
    threshold3 = _RB_SILENCE_THRESHOLD_DB - threshold2  # dòng 99
    if threshold < minint:  # dòng 100-102
        threshold = minint

    # dòng 104: TextGrid riêng của v2, chỉ dùng để xét "sounding" (dòng 177-178)
    # — KHÔNG dùng làm mẫu số RATE_f2 (mẫu số giữ nguyên P-A, xem module docstring).
    textgrid = call(
        intensity,
        "To TextGrid (silences)",
        threshold3,
        _RB_MIN_PAUSE_DURATION_S,
        _RB_MIN_SOUNDING_INTERVAL_S,
        "silent",
        "sounding",
    )

    matrix = call(intensity, "Down to Matrix")  # dòng 118
    sndint = call(matrix, "To Sound (slice)", 1)  # dòng 121
    intdur = call(sndint, "Get total duration")  # dòng 125

    point_process = call(sndint, "To PointProcess (extrema)", "Left", "yes", "no", "Sinc70")  # dòng 128
    numpeaks = int(call(point_process, "Get number of points"))  # dòng 130

    # dòng 132-145: giữ đỉnh cường độ > threshold
    peak_times: List[float] = []
    peak_ints: List[float] = []
    for i in range(1, numpeaks + 1):
        t_i = call(point_process, "Get time from index", i)  # dòng 133
        value = call(sndint, "Get value at time", t_i, "Cubic")  # dòng 139
        if value > threshold:  # dòng 140
            peak_times.append(t_i)
            peak_ints.append(value)

    # dòng 146-163: lọc theo mindip — lõm TRƯỚC đỉnh (một phía, giống R-A)
    valid_times: List[float] = []
    if peak_times:
        preceding_time = peak_times[0]  # dòng 150
        preceding_int = peak_ints[0]  # dòng 151
        for p in range(len(peak_times) - 1):  # dòng 152 — KHÔNG xét đỉnh cuối cùng (giống R-A)
            following_time = peak_times[p + 1]  # dòng 154
            dip = call(intensity, "Get minimum", preceding_time, following_time, "None")  # dòng 155
            diffint = abs(preceding_int - dip)  # dòng 156
            if diffint > _RB_MINDIP:  # dòng 157
                valid_times.append(peak_times[p])  # dòng 159
            preceding_time = following_time  # dòng 161
            preceding_int = call(sndint, "Get value at time", following_time, "Cubic")  # dòng 162

    # dòng 164-183: chỉ giữ đỉnh hữu thanh VÀ nằm trong khoảng "sounding"
    pitch = call(sound, "To Pitch (ac)", *_RB_PITCH_ARGS)  # dòng 166
    voiced_times: List[float] = []
    for t in valid_times:  # dòng 170
        interval_idx = int(call(textgrid, "Get interval at time", 1, t))  # dòng 173
        label = call(textgrid, "Get label of interval", 1, interval_idx)  # dòng 174
        value = call(pitch, "Get value at time", t, "Hertz", "Linear")  # dòng 176
        if not math.isnan(value) and label == "sounding":  # dòng 177-178 (Praat "undefined" -> NaN)
            voiced_times.append(t)

    timecorrection = originaldur / intdur  # dòng 187
    return [t * timecorrection for t in voiced_times]  # dòng 194


def measure_rate_pause_f2_rb(wav_path: str, gain_db: float = 0.0) -> dict:
    """Đo RATE_f2(R-B)/PAUSE_f2 từ 1 file wav. Chỉ nhận đường dẫn wav.

    Thân hàm trùng cấu trúc measure_rate_pause_f2 (R-A, perception/rate_pause_f2.py:171-207);
    KHÔNG import được trực tiếp vì hàm đó hardcode _count_syllable_nuclei_v1 — thay bằng
    _count_syllable_nuclei_v2 ở đây, phần P-A/span/mẫu số dùng lại nguyên hàm import.

    Trả dict: nsyll_all, nsyll, span_s, internal_sil_s, rate_f2, pause_f2,
    status ('ok' | 'no_speech' | 'error:<lý do>') — cùng trường như R-A.
    """
    try:
        samples, sr = _read_wav_scaled(wav_path, gain_db)
    except Exception as exc:
        return _result(0, 0, float("nan"), float("nan"), float("nan"), float("nan"), f"error:read_wav:{exc}")

    try:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sr))

        nuclei_times = _count_syllable_nuclei_v2(sound)
        nsyll_all = len(nuclei_times)
        if nsyll_all == 0:
            return _result(0, 0, float("nan"), float("nan"), float("nan"), float("nan"), "no_speech")

        pa = _measure_internal_silence_v3(sound)
        if not pa:
            return _result(nsyll_all, 0, float("nan"), float("nan"), float("nan"), float("nan"), "no_speech")

        speech_start, speech_end = pa["speech_start"], pa["speech_end"]
        internal_sil_s = pa["internal_sil_s"]
        span_s = speech_end - speech_start
        nsyll = sum(1 for t in nuclei_times if speech_start <= t <= speech_end)
        artic_time = span_s - internal_sil_s

        if span_s <= 0 or artic_time <= 0:
            return _result(nsyll_all, nsyll, span_s, internal_sil_s, float("nan"), float("nan"), "no_speech")

        return _result(
            nsyll_all, nsyll, span_s, internal_sil_s, nsyll / artic_time, internal_sil_s / span_s, "ok"
        )
    except Exception as exc:
        return _result(0, 0, float("nan"), float("nan"), float("nan"), float("nan"), f"error:praat:{exc}")
