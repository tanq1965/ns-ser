"""Acoustic feature extraction (docs/speech_to_concept_prototype.md mục 3).

F0 qua librosa.pyin, energy qua librosa RMS (linear). Speaking rate = "voiced-segment-rate"
(số đoạn voiced liên tục / duration) — MELD không có word/syllable timestamp để tính rate
theo nghĩa truyền thống, nên tái dùng trực tiếp output của pitch tracker thay vì một thuật
toán riêng. Pause = ngưỡng percentile động trên chính RMS envelope của từng utterance (MELD
ghi từ nhiều episode, điều kiện âm thanh khác nhau nên ngưỡng dB cố định toàn cục không ổn định).
"""

from typing import Dict, List, Optional

import librosa
import numpy as np

from perception.audio_io import load_audio
from perception.types import AcousticFeatures

_F0_FMIN = 65.0
_F0_FMAX = 400.0
_FRAME_LENGTH = 2048
_HOP_LENGTH = 512
_PAUSE_PERCENTILE = 20
_MIN_PAUSE_SEC = 0.15


def extract_features(audio_path: str, audio_id: Optional[str] = None) -> AcousticFeatures:
    """Contract src/perception (docs/module_interfaces.md). `audio_path` phải là .wav mono
    (dùng `audio_io.mp4_to_wav` trước cho MELD .mp4)."""
    signal, sr = load_audio(audio_path)
    duration_sec = len(signal) / sr

    f0, voiced_flag, _ = librosa.pyin(
        signal, fmin=_F0_FMIN, fmax=_F0_FMAX, sr=sr, frame_length=_FRAME_LENGTH, hop_length=_HOP_LENGTH
    )
    voiced_f0 = f0[~np.isnan(f0)]
    f0_mean = float(np.mean(voiced_f0)) if voiced_f0.size else 0.0
    f0_median = float(np.median(voiced_f0)) if voiced_f0.size else 0.0
    f0_std = float(np.std(voiced_f0)) if voiced_f0.size else 0.0
    voiced_fraction = float(np.mean(voiced_flag)) if voiced_flag.size else 0.0

    rms = librosa.feature.rms(y=signal, frame_length=_FRAME_LENGTH, hop_length=_HOP_LENGTH)[0]
    energy_mean = float(np.mean(rms))
    energy_std = float(np.std(rms))

    voiced_segment_count = _count_true_segments(voiced_flag)
    speaking_rate = voiced_segment_count / duration_sec if duration_sec > 0 else 0.0

    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=_HOP_LENGTH)
    pauses = _detect_pauses(rms, frame_times)

    return AcousticFeatures(
        audio_id=audio_id or audio_path,
        duration_sec=duration_sec,
        sample_rate=sr,
        f0_mean=f0_mean,
        f0_median=f0_median,
        f0_std=f0_std,
        voiced_fraction=voiced_fraction,
        energy_mean=energy_mean,
        energy_std=energy_std,
        voiced_segment_count=voiced_segment_count,
        speaking_rate=speaking_rate,
        num_pauses=pauses["num_pauses"],
        total_pause_duration=pauses["total_pause_duration"],
        mean_pause_duration=pauses["mean_pause_duration"],
        max_pause_duration=pauses["max_pause_duration"],
        pause_ratio=pauses["total_pause_duration"] / duration_sec if duration_sec > 0 else 0.0,
    )


def _count_true_segments(flags: np.ndarray) -> int:
    """Đếm số đoạn `True` liên tục trong mảng boolean."""
    if flags is None or len(flags) == 0:
        return 0
    bool_flags = np.asarray(flags, dtype=bool)
    starts = np.flatnonzero(bool_flags[1:] & ~bool_flags[:-1]) + 1
    if bool_flags[0]:
        starts = np.concatenate(([0], starts))
    return int(starts.size)


def _detect_pauses(rms: np.ndarray, frame_times: np.ndarray) -> Dict[str, float]:
    """Silence = frame RMS <= percentile 20 của chính utterance; gộp đoạn liên tiếp >= _MIN_PAUSE_SEC."""
    empty = {"num_pauses": 0, "total_pause_duration": 0.0, "mean_pause_duration": 0.0, "max_pause_duration": 0.0}
    if rms.size == 0:
        return empty

    threshold = np.percentile(rms, _PAUSE_PERCENTILE)
    is_silence = rms <= threshold
    hop_sec = float(frame_times[1] - frame_times[0]) if len(frame_times) > 1 else 0.0

    durations: List[float] = []
    run_length = 0
    for flag in is_silence:
        if flag:
            run_length += 1
        else:
            if run_length:
                durations.append(run_length * hop_sec)
            run_length = 0
    if run_length:
        durations.append(run_length * hop_sec)

    durations = [d for d in durations if d >= _MIN_PAUSE_SEC]
    if not durations:
        return empty

    return {
        "num_pauses": len(durations),
        "total_pause_duration": float(sum(durations)),
        "mean_pause_duration": float(sum(durations) / len(durations)),
        "max_pause_duration": float(max(durations)),
    }
