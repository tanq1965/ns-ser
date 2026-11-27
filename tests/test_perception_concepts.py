import pytest

from perception.concepts import (
    compute_speaker_f0_baseline,
    fit_thresholds,
    load_thresholds,
    predict_concepts,
    save_thresholds,
)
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


def test_compute_speaker_f0_baseline_groups_by_speaker():
    features = [_features(f0_mean=v) for v in (190.0, 200.0, 210.0, 90.0, 100.0, 110.0)]
    speaker_ids = ["A", "A", "A", "B", "B", "B"]

    baselines = compute_speaker_f0_baseline(features, speaker_ids)

    assert baselines == {"A": 200.0, "B": 100.0}


def test_compute_speaker_f0_baseline_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_speaker_f0_baseline([_features()], ["A", "B"])


def test_fit_thresholds_without_speaker_ids_keeps_old_behaviour():
    features_list = [_features(f0_mean=v) for v in (100.0, 200.0, 300.0)]
    thresholds = fit_thresholds(features_list)

    assert thresholds.speaker_normalized is False
    assert thresholds.f0_dev_threshold == 0.0
    assert thresholds.f0_mean == 200.0


def test_fit_thresholds_with_speaker_ids_fits_on_deviation():
    # speaker A dao dong quanh 200Hz, speaker B dao dong quanh 100Hz (vd nu/nam) —
    # neu khong chuan hoa, global median (150Hz) se coi toan bo B la "thap" bat ke
    # arousal thuc, dung chinh vi du nay de khang dinh fit tren DO LECH, khong Hz tho.
    features_list = [_features(f0_mean=v) for v in (190.0, 200.0, 210.0, 90.0, 100.0, 110.0)]
    speaker_ids = ["A", "A", "A", "B", "B", "B"]

    thresholds = fit_thresholds(features_list, speaker_ids=speaker_ids)

    assert thresholds.speaker_normalized is True
    assert thresholds.f0_dev_threshold == 0.0  # deviation quanh baseline rieng tung speaker, trung vi = 0
    assert thresholds.f0_mean == 150.0  # fallback Hz tho khong doi, van tinh nhu cu


def test_predict_concepts_speaker_normalized_flips_result_vs_raw_hz():
    thresholds = fit_thresholds(
        [_features(f0_mean=v) for v in (190.0, 200.0, 210.0, 90.0, 100.0, 110.0)],
        speaker_ids=["A", "A", "A", "B", "B", "B"],
    )
    # speaker A co baseline rieng 200Hz; utterance 195Hz la THAP so voi chinh A
    # (-5 duoi nguong 0), nhung cao hon global median 150Hz tho.
    features = _features(f0_mean=195.0)

    normalized = predict_concepts(features, thresholds, speaker_f0_baseline=200.0)
    raw_fallback = predict_concepts(features, thresholds, speaker_f0_baseline=None)

    f0_token = next(c.name for c in normalized.concepts if c.name.startswith("F0_"))
    f0_token_raw = next(c.name for c in raw_fallback.concepts if c.name.startswith("F0_"))
    assert f0_token == "F0_LOW"
    assert f0_token_raw == "F0_HIGH"
