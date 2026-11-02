import hashlib
from pathlib import Path

import pandas as pd
import pytest

from evaluation import build_features_table as module
from perception.concepts import load_thresholds, predict_concepts
from perception.types import AcousticFeatures, Thresholds

_METADATA_PATH = Path(__file__).resolve().parent.parent / "data" / "iemocap" / "metadata.csv"

_TOKEN_MAP = {
    "F0_HIGH": ("tok_F0", 1),
    "F0_LOW": ("tok_F0", 0),
    "ENERGY_HIGH": ("tok_ENERGY", 1),
    "ENERGY_LOW": ("tok_ENERGY", 0),
    "RATE_FAST": ("tok_RATE", 1),
    "RATE_SLOW": ("tok_RATE", 0),
    "PAUSE_LONG": ("tok_PAUSE", 1),
    "PAUSE_SHORT": ("tok_PAUSE", 0),
}
_TOKEN_COLUMNS = ["tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]


def _feat(audio_id, f0_mean, energy_mean, speaking_rate, pause_ratio, duration_sec=1.0, voiced_segment_count=1):
    return AcousticFeatures(
        audio_id=audio_id,
        duration_sec=duration_sec,
        sample_rate=16000,
        f0_mean=f0_mean,
        f0_median=f0_mean,
        f0_std=0.0,
        voiced_fraction=0.5,
        energy_mean=energy_mean,
        energy_std=0.0,
        voiced_segment_count=voiced_segment_count,
        speaking_rate=speaking_rate,
        num_pauses=1,
        total_pause_duration=pause_ratio * duration_sec,
        mean_pause_duration=pause_ratio * duration_sec,
        max_pause_duration=pause_ratio * duration_sec,
        pause_ratio=pause_ratio,
    )


def _row(audio_id, session, dialog_id, speaker_id, gender, emotion_4class, split):
    return {
        "audio_id": audio_id,
        "session": session,
        "dialog_id": dialog_id,
        "speaker_id": speaker_id,
        "gender": gender,
        "emotion_4class": emotion_4class,
        "split": split,
        "wav_relpath": f"Session{session}/sentences/wav/{dialog_id}/{audio_id}.wav",
    }


def _patch_extract_features(monkeypatch, features_by_id):
    def fake_extract_features(audio_path, audio_id=None):
        if audio_id not in features_by_id:
            raise FileNotFoundError(audio_path)
        return features_by_id[audio_id]

    monkeypatch.setattr(module, "extract_features", fake_extract_features)


def _tokens_from_prediction(pred):
    out = {c: None for c in _TOKEN_COLUMNS}
    for token in pred.concepts:
        column, value = _TOKEN_MAP[token.name]
        out[column] = value
    return out


def test_build_tables_matches_metadata_fits_thresholds_on_train_only_and_tokens_reproducible(tmp_path, monkeypatch):
    rows = [
        _row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train"),
        _row("U2", 1, "D1", "Ses01_F", "F", "HAPPY", "train"),
        _row("U3", 1, "D1", "Ses01_F", "F", "SAD", "train"),
        _row("U4", 1, "D1", "Ses01_F", "F", "NEUTRAL", "train"),
        _row("U5", 1, "D1", "Ses01_F", "F", "ANGER", "train"),
        _row("V1", 1, "D1", "Ses01_F", "F", "HAPPY", "val"),
        _row("V2", 1, "D1", "Ses01_F", "F", "SAD", "val"),
    ]
    metadata = pd.DataFrame(rows)

    features = {
        "U1": _feat("U1", 100.0, 0.01, 1.0, 0.1),
        "U2": _feat("U2", 200.0, 0.02, 2.0, 0.2),
        "U3": _feat("U3", 300.0, 0.03, 3.0, 0.3),
        "U4": _feat("U4", 400.0, 0.04, 4.0, 0.4),
        "U5": _feat("U5", 500.0, 0.05, 5.0, 0.5),
        "V1": _feat("V1", 150.0, 0.015, 1.5, 0.15),
        "V2": _feat("V2", 250.0, 0.025, 2.5, 0.25),
    }
    _patch_extract_features(monkeypatch, features)

    result = module.build_iemocap_features_tables(
        metadata,
        root=tmp_path,
        splits=("train", "val"),
        cache_dir=tmp_path / "cache",
        thresholds_out_path=tmp_path / "thresholds.yaml",
    )

    train_table = result["tables"]["train"]
    val_table = result["tables"]["val"]

    # case 1: train ra đủ 5/5
    assert len(train_table) == 5
    assert set(train_table["audio_id"]) == {"U1", "U2", "U3", "U4", "U5"}

    # case 2: nhãn/dialog/speaker/gender khớp 100% với metadata
    merged = train_table.merge(metadata, on="audio_id", suffixes=("", "_meta"))
    assert (merged["emotion_4class"] == merged["emotion_4class_meta"]).all()
    assert (merged["dialog_id"] == merged["dialog_id_meta"]).all()
    assert (merged["speaker_id"] == merged["speaker_id_meta"]).all()
    assert (merged["gender"] == merged["gender_meta"]).all()

    # case 4: ngưỡng fit đúng 5 câu train, không lẫn val
    assert result["thresholds"].n_samples == 5
    assert result["thresholds"].f0_mean == pytest.approx(300.0)  # median 100..500

    # case 3: token tái tạo được bằng predict_concepts
    for table in (train_table, val_table):
        for _, table_row in table.iterrows():
            pred = predict_concepts(features[table_row["audio_id"]], thresholds=result["thresholds"])
            expected = _tokens_from_prediction(pred)
            for col in _TOKEN_COLUMNS:
                assert table_row[col] == expected[col]

    # case 5: bảng ra chỉ có đúng split của nó
    assert set(train_table["split"].unique()) == {"train"}
    assert set(val_table["split"].unique()) == {"val"}


def test_build_tables_only_checks_requested_splits(tmp_path, monkeypatch):
    metadata = pd.DataFrame(
        [
            _row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train"),
            _row("T1", 5, "D5", "Ses05_F", "F", "SAD", "test"),
        ]
    )
    _patch_extract_features(monkeypatch, {"U1": _feat("U1", 100.0, 0.01, 1.0, 0.1)})

    result = module.build_iemocap_features_tables(
        metadata,
        root=tmp_path,
        splits=("train",),
        cache_dir=tmp_path / "cache",
        thresholds_out_path=tmp_path / "th.yaml",
    )

    assert list(result["tables"]["train"]["audio_id"]) == ["U1"]
    assert "test" not in result["tables"]


def test_build_tables_blocks_requested_test_split_without_final_comparison(tmp_path):
    metadata = pd.DataFrame([_row("T1", 5, "D5", "Ses05_F", "F", "SAD", "test")])

    fake_thresholds = Thresholds(
        f0_mean=150.0, energy_mean=0.02, speaking_rate=1.5, pause_ratio=0.15,
        dataset="IEMOCAP", split="train", n_samples=5, fitted_at="2026-01-01",
    )

    with pytest.raises(RuntimeError):
        module.build_iemocap_features_tables(
            metadata,
            root=tmp_path,
            splits=("test",),
            final_comparison=False,
            thresholds=fake_thresholds,
            threshold_version="fake_v1",
        )


def test_build_tables_allows_requested_test_split_with_final_comparison(tmp_path, monkeypatch):
    metadata = pd.DataFrame([_row("T1", 5, "D5", "Ses05_F", "F", "SAD", "test")])
    _patch_extract_features(monkeypatch, {"T1": _feat("T1", 100.0, 0.01, 1.0, 0.1)})

    fake_thresholds = Thresholds(
        f0_mean=150.0, energy_mean=0.02, speaking_rate=1.5, pause_ratio=0.15,
        dataset="IEMOCAP", split="train", n_samples=5, fitted_at="2026-01-01",
    )

    result = module.build_iemocap_features_tables(
        metadata,
        root=tmp_path,  # Vẫn là thư mục giả trong tmp_path, không phải IEMOCAP_ROOT thật.
        splits=("test",),
        final_comparison=True,
        thresholds=fake_thresholds,
        threshold_version="fake_v1",
    )

    assert list(result["tables"]["test"]["audio_id"]) == ["T1"]


def test_build_tables_raises_when_train_count_mismatches_expected_n_train(tmp_path, monkeypatch):
    metadata = pd.DataFrame([_row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train")])
    _patch_extract_features(monkeypatch, {"U1": _feat("U1", 100.0, 0.01, 1.0, 0.1)})

    with pytest.raises(AssertionError):
        module.build_iemocap_features_tables(
            metadata,
            root=tmp_path,
            splits=("train",),
            expected_n_train=999,
            cache_dir=tmp_path / "cache",
            thresholds_out_path=tmp_path / "th.yaml",
        )


def test_build_tables_raises_when_error_rate_too_high(tmp_path):
    # Khong monkeypatch extract_features -> ca 2 cau deu loi (duong dan khong
    # ton tai trong tmp_path), ti le loi 2/2 = 100% > max_error_rate.
    metadata = pd.DataFrame(
        [
            _row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train"),
            _row("U2", 1, "D1", "Ses01_F", "F", "HAPPY", "train"),
        ]
    )

    with pytest.raises(RuntimeError):
        module.build_iemocap_features_tables(
            metadata,
            root=tmp_path,
            splits=("train",),
            cache_dir=tmp_path / "cache",
            thresholds_out_path=tmp_path / "th.yaml",
        )


def test_cache_reused_when_code_version_matches(tmp_path, monkeypatch):
    metadata = pd.DataFrame([_row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train")])
    cache_dir = tmp_path / "cache"
    feat = _feat("U1", 100.0, 0.01, 1.0, 0.1)
    call_count = {"n": 0}

    def fake_extract_features(audio_path, audio_id=None):
        call_count["n"] += 1
        return feat

    monkeypatch.setattr(module, "extract_features", fake_extract_features)

    module.build_iemocap_features_tables(
        metadata, root=tmp_path, splits=("train",), cache_dir=cache_dir, thresholds_out_path=tmp_path / "th1.yaml"
    )
    assert call_count["n"] == 1

    module.build_iemocap_features_tables(
        metadata, root=tmp_path, splits=("train",), cache_dir=cache_dir, thresholds_out_path=tmp_path / "th2.yaml"
    )
    assert call_count["n"] == 1  # lần 2 đọc từ cache, không gọi extract_features lại


def test_threshold_version_computed_after_label_source_comment(tmp_path, monkeypatch):
    metadata = pd.DataFrame([_row("U1", 1, "D1", "Ses01_F", "F", "ANGER", "train")])
    _patch_extract_features(monkeypatch, {"U1": _feat("U1", 100.0, 0.01, 1.0, 0.1)})
    th_path = tmp_path / "th.yaml"

    result = module.build_iemocap_features_tables(
        metadata, root=tmp_path, splits=("train",), cache_dir=tmp_path / "cache", thresholds_out_path=th_path
    )

    content = th_path.read_text(encoding="utf-8")
    assert content.startswith("# label_source: metadata.csv\n")

    expected_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    assert result["threshold_version"] == f"{th_path.stem}_{expected_digest}"

    reloaded = load_thresholds(str(th_path))  # load_thresholds của perception vẫn đọc được (bỏ qua dòng comment)
    assert reloaded.n_samples == 1


@pytest.mark.skipif(
    not _METADATA_PATH.exists(),
    reason="data/iemocap/metadata.csv không có trong máy này (không commit, theo license IEMOCAP)",
)
def test_real_metadata_train_count_matches_expected_n_train():
    metadata = pd.read_csv(_METADATA_PATH)
    n_train = len(metadata[metadata["emotion_4class"].notna() & (metadata["split"] == "train")])
    assert n_train == 3553
