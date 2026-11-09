"""Đo RATE_f2/PAUSE_f2 trực tiếp từ 1 file .wav (docs/decisions.md entry
"2026-11-10 — Định nghĩa thay thế RATE, PAUSE (f2)", khoá tại commit
c4b5e72631b4b3add2fb56f73c6fcdb2a3cf2ad0, SHA-256 file
c1092e95427f5c963538eaae0f66308bb9c35647ee9bcf3d65883689a21c55f6).

R-A (đếm nhân âm tiết, nsyll_all): port NGUYÊN
data/external/praat_scripts/syllable_nuclei_v1_2010-09-17.praat
(SHA-256 ced857d913cc52a9e38deb061c22c42344fb919e475b2822c0dce41455a60dda),
iglevel=0, mindip=2 ("bộ không lọc" theo bài báo De Jong & Wempe 2009, tr.
386/388). Giữ đúng thứ tự lệnh và thứ tự lọc của script (mindip TRƯỚC, hữu
thanh SAU) — mỗi khối ghi số dòng script gốc tương ứng.

P-A (khoảng lặng nội tại): port
data/external/praat_scripts/syllable_nuclei_v3_2019-11-01.praat dòng
198-212 (SHA-256
337538264785096c99f5fb666b248d1e056788dbf3a519873366adc3b9755954).
minimum silent interval = 0,15s (nhóm thay 0,3s mặc định của script).

Chỉ nhận đường dẫn wav — KHÔNG đọc transcript/alignment/nhãn cảm xúc.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call

# --- R-A: "bộ không lọc" (iglevel=0, mindip=2) + tham số cố định của script 2010 ---
_RA_IGLEVEL = 0.0  # dòng 35/42, form input
_RA_MINDIP = 2.0  # dòng 36/43, form input
_RA_INTENSITY_MIN_PITCH = 50.0  # dòng 56
_RA_PITCH_ARGS = (0.02, 30, 4, "no", 0.03, 0.25, 0.01, 0.35, 0.25, 450)  # dòng 118

# --- P-A: theo v3 dòng 198-212, minimum silent interval nhóm thay (entry 2026-11-10) ---
_PA_INTENSITY_MIN_PITCH = 50.0  # dòng 198
_PA_SILENCE_THRESHOLD_DB = -25.0  # form default Silence_threshold_(dB), dùng trong threshold3
_PA_MIN_SILENT_INTERVAL_S = 0.15  # nhóm thay cho 0.3 (Minimum_pause_duration_(s) mặc định script)
_PA_MIN_SOUNDING_INTERVAL_S = 0.1  # dòng 212, hardcode trong lệnh To TextGrid (silences)


def _read_wav_scaled(wav_path: str, gain_db: float) -> tuple:
    """Đọc wav thành float [-1,1] (khớp thang Praat "Read from file" cho PCM16:
    chia 32768), nhân gain tuyến tính 10**(gain_db/20), KHÔNG cắt (clip)."""
    samples, sr = sf.read(wav_path, dtype="float64", always_2d=False)
    if samples.ndim > 1:
        raise ValueError(f"{wav_path}: không phải mono (shape={samples.shape})")
    gain_factor = 10.0 ** (gain_db / 20.0)
    return samples * gain_factor, sr


def _count_syllable_nuclei_v1(sound: parselmouth.Sound) -> List[float]:
    """Port syllable_nuclei_v1_2010-09-17.praat dòng 50-151 (SHA-256
    ced857d913cc52a9e38deb061c22c42344fb919e475b2822c0dce41455a60dda).
    Trả thời điểm (giây, đã nhân timecorrection như dòng 138) của các nhân âm
    tiết -> nsyll_all. `sound` không bị sửa (copy trước khi "Subtract mean",
    vì lệnh đó sửa tại chỗ trong Praat)."""
    sound = parselmouth.Sound(sound)  # copy — dòng 54 sửa object tại chỗ

    originaldur = sound.get_total_duration()  # dòng 53
    call(sound, "Subtract mean")  # dòng 54
    intensity = call(sound, "To Intensity", _RA_INTENSITY_MIN_PITCH, 0, "yes")  # dòng 56

    minint = call(intensity, "Get minimum", 0, 0, "Parabolic")  # dòng 62
    medint = call(intensity, "Get quantile", 0, 0, 0.5)  # dòng 66
    threshold = medint + _RA_IGLEVEL  # dòng 68
    if threshold < minint:  # dòng 69-71
        threshold = minint

    matrix = call(intensity, "Down to Matrix")  # dòng 72
    sndint = call(matrix, "To Sound (slice)", 1)  # dòng 75
    intdur = call(sndint, "Get finishing time")  # dòng 77

    point_process = call(sndint, "To PointProcess (extrema)", "Left", "yes", "no", "Sinc70")  # dòng 80
    numpeaks = int(call(point_process, "Get number of points"))  # dòng 82

    # dòng 84-97: giữ đỉnh cường độ > threshold
    peak_times: List[float] = []
    peak_ints: List[float] = []
    for i in range(1, numpeaks + 1):
        t_i = call(point_process, "Get time from index", i)  # dòng 85
        value = call(sndint, "Get value at time", t_i, "Cubic")  # dòng 91
        if value > threshold:  # dòng 92
            peak_times.append(t_i)
            peak_ints.append(value)

    # dòng 98-115: lọc theo mindip — lõm TRƯỚC đỉnh (một phía, "peak-dip")
    valid_times: List[float] = []
    if peak_times:
        preceding_time = peak_times[0]  # dòng 102
        preceding_int = peak_ints[0]  # dòng 103
        for p in range(len(peak_times) - 1):  # dòng 104
            following_time = peak_times[p + 1]  # dòng 106
            dip = call(intensity, "Get minimum", preceding_time, following_time, "None")  # dòng 107
            diffint = abs(preceding_int - dip)  # dòng 108
            if diffint > _RA_MINDIP:  # dòng 109
                valid_times.append(peak_times[p])  # dòng 111
            preceding_time = following_time  # dòng 113
            preceding_int = call(sndint, "Get value at time", following_time, "Cubic")  # dòng 114

    # dòng 117-128: chỉ giữ đỉnh hữu thanh (SAU khi đã lọc mindip)
    pitch = call(sound, "To Pitch (ac)", *_RA_PITCH_ARGS)  # dòng 118
    voiced_times: List[float] = []
    for t in valid_times:  # dòng 121
        value = call(pitch, "Get value at time", t, "Hertz", "Linear")  # dòng 123
        if not math.isnan(value):  # dòng 124 (Praat "undefined" -> NaN)
            voiced_times.append(t)

    timecorrection = originaldur / intdur  # dòng 132
    return [t * timecorrection for t in voiced_times]  # dòng 138


def _measure_internal_silence_v3(sound: parselmouth.Sound) -> dict:
    """Port syllable_nuclei_v3_2019-11-01.praat dòng 198-212 (SHA-256
    337538264785096c99f5fb666b248d1e056788dbf3a519873366adc3b9755954), với
    minimum silent interval = 0,15s (nhóm thay 0,3s của script). `sound`
    không bị sửa (không có lệnh sửa-tại-chỗ nào được gọi trên nó ở đây).
    Trả {} nếu không có khoảng "sound" nào."""
    id_int = call(sound, "To Intensity", _PA_INTENSITY_MIN_PITCH, 0, "yes")  # dòng 198
    db_max = call(id_int, "Get maximum", 0, 0, "Parabolic")  # dòng 200
    db_q99 = call(id_int, "Get quantile", 0, 0, 0.99)  # dòng 201
    threshold3 = _PA_SILENCE_THRESHOLD_DB - (db_max - db_q99)  # dòng 206 (silence_threshold - threshold2)

    tg = call(
        id_int,
        "To TextGrid (silences)",  # dòng 212
        threshold3,
        _PA_MIN_SILENT_INTERVAL_S,
        _PA_MIN_SOUNDING_INTERVAL_S,
        "",
        "sound",
    )
    n_intervals = int(call(tg, "Get number of intervals", 1))

    intervals = []
    for i in range(1, n_intervals + 1):
        label = call(tg, "Get label of interval", 1, i)
        start = call(tg, "Get start time of interval", 1, i)
        end = call(tg, "Get end time of interval", 1, i)
        intervals.append((label, start, end))

    sound_intervals = [(s, e) for label, s, e in intervals if label == "sound"]
    if not sound_intervals:
        return {}

    speech_start = sound_intervals[0][0]
    speech_end = sound_intervals[-1][1]
    internal_sil_s = sum(
        e - s for label, s, e in intervals if label != "sound" and s >= speech_start and e <= speech_end
    )
    return {"speech_start": speech_start, "speech_end": speech_end, "internal_sil_s": internal_sil_s}


def _result(
    nsyll_all: int, nsyll: int, span_s: float, internal_sil_s: float, rate_f2: float, pause_f2: float, status: str
) -> dict:
    return {
        "nsyll_all": nsyll_all,
        "nsyll": nsyll,
        "span_s": span_s,
        "internal_sil_s": internal_sil_s,
        "rate_f2": rate_f2,
        "pause_f2": pause_f2,
        "status": status,
    }


def measure_rate_pause_f2(wav_path: str, gain_db: float = 0.0) -> dict:
    """Đo RATE_f2/PAUSE_f2 từ 1 file wav. Chỉ nhận đường dẫn wav.

    Trả dict: nsyll_all, nsyll, span_s, internal_sil_s, rate_f2, pause_f2,
    status ('ok' | 'no_speech' | 'error:<lý do>').
    """
    try:
        samples, sr = _read_wav_scaled(wav_path, gain_db)
    except Exception as exc:
        return _result(0, 0, float("nan"), float("nan"), float("nan"), float("nan"), f"error:read_wav:{exc}")

    try:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sr))

        nuclei_times = _count_syllable_nuclei_v1(sound)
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
