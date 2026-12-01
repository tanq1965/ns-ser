import numpy as np
import pytest
import soundfile as sf

from perception.ssl_embeddings import EMBEDDING_DIM, extract_ssl_embedding

# Test nay tai pretrained HuBERT-base thuc (~360MB, cache ~/.cache/huggingface sau lan dau) -
# can internet lan dau chay, giong tinh chat "integration test" cua test_perception_features.py
# nhung voi model thay vi chi librosa. Skip rieng (khong chung marker voi unit test thuan) de
# co the loai ra khoi vong lap nhanh neu can.
pytestmark = pytest.mark.ssl


def _write_tone(tmp_path, freq=150.0, duration=1.0, sr=16000):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    path = tmp_path / "tone.wav"
    sf.write(str(path), signal, sr)
    return str(path)


def test_extract_ssl_embedding_shape(tmp_path):
    path = _write_tone(tmp_path)
    embedding = extract_ssl_embedding(path)

    assert embedding.shape == (EMBEDDING_DIM,)
    assert np.isfinite(embedding).all()


def test_extract_ssl_embedding_deterministic(tmp_path):
    # Model pretrained, eval mode, khong dropout -> cung input phai ra cung output.
    path = _write_tone(tmp_path)
    first = extract_ssl_embedding(path)
    second = extract_ssl_embedding(path)

    np.testing.assert_allclose(first, second)


def test_extract_ssl_embedding_differs_for_different_audio(tmp_path):
    low_dir = tmp_path / "low"
    high_dir = tmp_path / "high"
    low_dir.mkdir()
    high_dir.mkdir()
    low_path = _write_tone(low_dir, freq=100.0)
    high_path = _write_tone(high_dir, freq=350.0)

    low_embedding = extract_ssl_embedding(low_path)
    high_embedding = extract_ssl_embedding(high_path)

    assert not np.allclose(low_embedding, high_embedding)
