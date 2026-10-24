import numpy as np
import soundfile as sf

from perception.features import extract_features


def test_extract_features_f0_close_to_known_tone(tmp_path):
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    freq = 150.0
    signal = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)

    path = tmp_path / "tone.wav"
    sf.write(str(path), signal, sr)

    features = extract_features(str(path), audio_id="tone")

    assert features.audio_id == "tone"
    assert features.sample_rate == sr
    assert abs(features.duration_sec - duration) < 0.05
    assert abs(features.f0_mean - freq) < 15.0
    assert features.voiced_fraction > 0.5


def test_extract_features_detects_inserted_silence(tmp_path):
    sr = 16000
    tone_duration = 0.4
    silence_duration = 0.6
    t = np.linspace(0, tone_duration, int(sr * tone_duration), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32)
    silence = np.zeros(int(sr * silence_duration), dtype=np.float32)
    signal = np.concatenate([tone, silence, tone])

    path = tmp_path / "tone_pause_tone.wav"
    sf.write(str(path), signal, sr)

    features = extract_features(str(path), audio_id="pause_sample")

    assert features.num_pauses >= 1
    assert features.total_pause_duration > 0.0
    assert 0.0 < features.pause_ratio < 1.0


def test_extract_features_defaults_audio_id_to_path(tmp_path):
    sr = 16000
    signal = (0.1 * np.random.randn(sr)).astype(np.float32)
    path = tmp_path / "noaudioid.wav"
    sf.write(str(path), signal, sr)

    features = extract_features(str(path))

    assert features.audio_id == str(path)
