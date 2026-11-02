import numpy as np
import soundfile as sf

from perception.audio_io import load_audio


def test_load_audio_mono_passthrough(tmp_path):
    sr = 16000
    signal = (0.1 * np.random.randn(sr)).astype(np.float32)
    path = tmp_path / "mono.wav"
    sf.write(str(path), signal, sr)

    loaded_signal, loaded_sr = load_audio(str(path), sample_rate=sr)

    assert loaded_sr == sr
    assert loaded_signal.ndim == 1
    assert len(loaded_signal) == len(signal)


def test_load_audio_downmixes_stereo(tmp_path):
    sr = 16000
    left = (0.1 * np.random.randn(sr)).astype(np.float32)
    right = (0.1 * np.random.randn(sr)).astype(np.float32)
    stereo = np.stack([left, right], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sr)

    loaded_signal, loaded_sr = load_audio(str(path), sample_rate=sr)

    assert loaded_sr == sr
    assert loaded_signal.ndim == 1
    assert len(loaded_signal) == sr


def test_load_audio_resamples_to_target_rate(tmp_path):
    orig_sr = 8000
    target_sr = 16000
    signal = (0.1 * np.random.randn(orig_sr)).astype(np.float32)
    path = tmp_path / "low_sr.wav"
    sf.write(str(path), signal, orig_sr)

    loaded_signal, loaded_sr = load_audio(str(path), sample_rate=target_sr)

    assert loaded_sr == target_sr
    assert abs(len(loaded_signal) - target_sr) < 10
