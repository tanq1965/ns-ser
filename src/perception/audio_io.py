import subprocess
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf


def mp4_to_wav(mp4_path: str, wav_path: str, sample_rate: int = 16000) -> str:
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", mp4_path, "-ac", "1", "-ar", str(sample_rate), "-vn", wav_path],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to extract audio from '{mp4_path}': {result.stderr.decode(errors='replace')}"
        )
    return wav_path


def load_audio(audio_path: str, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
    signal, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if sr != sample_rate:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate
    return signal, sr
