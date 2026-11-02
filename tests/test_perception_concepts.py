import pytest

from perception.concepts import fit_thresholds, load_thresholds, predict_concepts, save_thresholds
from perception.types import AcousticFeatures, Thresholds


def _features(**overrides) -> AcousticFeatures:
    base = dict(
        audio_id="sample_001",
        duration_sec=2.0,
        sample_rate=16000,
        f0_mean=200.0,
        f0_median=200.0,
        f0_std=10.0,
        voiced_fraction=0.8,
        energy_mean=0.05,
        energy_std=0.01,
        voiced_segment_count=3,
        speaking_rate=1.5,
        num_pauses=1,
        total_pause_duration=0.3,
        mean_pause_duration=0.3,
        max_pause_duration=0.3,
        pause_ratio=0.15,
    )
    base.update(overrides)
    return AcousticFeatures(**base)


def _thresholds(**overrides) -> Thresholds:
    base = dict(
        f0_mean=180.0,
        energy_mean=0.04,
        speaking_rate=1.2,
        pause_ratio=0.2,
        dataset="MELD",
        split="train",
        n_samples=100,
        fitted_at="2026-09-27",
    )
    base.update(overrides)
    return Thresholds(**base)


def test_predict_concepts_emits_exactly_one_token_per_dimension():
    result = predict_concepts(_features(), _thresholds())

    assert len(result.concepts) == 4
    names = {c.name for c in result.concepts}
    assert names == {"F0_HIGH", "ENERGY_HIGH", "RATE_FAST", "PAUSE_SHORT"}
    assert all(c.confidence == 1.0 for c in result.concepts)


def test_predict_concepts_low_side():
    features = _features(f0_mean=100.0, energy_mean=0.01, speaking_rate=0.5, pause_ratio=0.5)
    result = predict_concepts(features, _thresholds())

    names = {c.name for c in result.concepts}
    assert names == {"F0_LOW", "ENERGY_LOW", "RATE_SLOW", "PAUSE_LONG"}


def test_predict_concepts_boundary_value_goes_to_high_side():
    thresholds = _thresholds()
    features = _features(
        f0_mean=thresholds.f0_mean,
        energy_mean=thresholds.energy_mean,
        speaking_rate=thresholds.speaking_rate,
        pause_ratio=thresholds.pause_ratio,
    )
    result = predict_concepts(features, thresholds)

    names = {c.name for c in result.concepts}
    assert names == {"F0_HIGH", "ENERGY_HIGH", "RATE_FAST", "PAUSE_LONG"}


def test_predict_concepts_audio_id_passthrough():
    result = predict_concepts(_features(audio_id="dia1_utt2"), _thresholds())
    assert result.audio_id == "dia1_utt2"


def test_fit_thresholds_uses_median():
    features_list = [_features(f0_mean=v) for v in (100.0, 200.0, 300.0)]
    thresholds = fit_thresholds(features_list, dataset="MELD", split="train")

    assert thresholds.f0_mean == 200.0
    assert thresholds.n_samples == 3
    assert thresholds.dataset == "MELD"
    assert thresholds.split == "train"


def test_fit_thresholds_empty_raises():
    with pytest.raises(ValueError):
        fit_thresholds([])


def test_save_and_load_thresholds_roundtrip(tmp_path):
    thresholds = _thresholds()
    path = tmp_path / "thresholds.yaml"

    save_thresholds(thresholds, str(path))
    loaded = load_thresholds(str(path))

    assert loaded == thresholds


def test_predict_concepts_loads_default_thresholds_when_none_given(tmp_path, monkeypatch):
    thresholds = _thresholds()
    path = tmp_path / "thresholds.yaml"
    save_thresholds(thresholds, str(path))
    monkeypatch.setattr("perception.concepts._DEFAULT_THRESHOLDS_PATH", str(path))

    result = predict_concepts(_features())

    assert len(result.concepts) == 4
