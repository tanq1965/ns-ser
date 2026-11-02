import os

import pandas as pd
import pytest

from perception.datasets.iemocap import (
    assign_split,
    load_metadata,
    parse_session,
    parse_speaker_id,
    resolve_audio_path,
)


def _write_csv(path):
    df = pd.DataFrame(
        [
            {
                "file_id": "Ses01F_impro01_F000",
                "emotion": "Anger",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav",
            },
            {
                "file_id": "Ses01F_impro01_M001",
                "emotion": "Happiness",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_M001.wav",
            },
            {
                "file_id": "Ses01F_impro01_F002",
                "emotion": "Excited",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F002.wav",
            },
            {
                "file_id": "Ses01F_impro01_M003",
                "emotion": "Sadness",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_M003.wav",
            },
            {
                "file_id": "Ses01F_impro01_F004",
                "emotion": "Neutral",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F004.wav",
            },
            {
                "file_id": "Ses01F_impro01_M005",
                "emotion": "Frustration",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_M005.wav",
            },
            {
                "file_id": "Ses01F_impro01_F006",
                "emotion": "Fear",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F006.wav",
            },
            {
                "file_id": "Ses01F_impro01_M007",
                "emotion": "Surprise",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_M007.wav",
            },
            {
                "file_id": "Ses01F_impro01_F008",
                "emotion": "Disgust",
                "audio_path": "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F008.wav",
            },
            {
                "file_id": "Ses05M_script03_2_M016",
                "emotion": "Neutral",
                "audio_path": "/kaggle/working/audio_files/Session5/sentences/wav/Ses05M_script03_2/Ses05M_script03_2_M016.wav",
            },
        ]
    )
    df.to_csv(path, index=False)
    return path


def test_load_metadata_filters_to_4_classes(tmp_path):
    csv_path = _write_csv(tmp_path / "training_data.csv")

    df = load_metadata(str(csv_path), audio_root=str(tmp_path / "audio_files"))

    assert set(df["emotion_4class"]) == {"ANGER", "HAPPY", "SAD", "NEUTRAL"}


def test_load_metadata_drops_frustration_fear_surprise_disgust(tmp_path):
    csv_path = _write_csv(tmp_path / "training_data.csv")

    df = load_metadata(str(csv_path), audio_root=str(tmp_path / "audio_files"))

    assert not set(df["sample_id"]) & {
        "Ses01F_impro01_M005",  # Frustration
        "Ses01F_impro01_F006",  # Fear
        "Ses01F_impro01_M007",  # Surprise
        "Ses01F_impro01_F008",  # Disgust
    }


def test_load_metadata_merges_excited_into_happy(tmp_path):
    csv_path = _write_csv(tmp_path / "training_data.csv")

    df = load_metadata(str(csv_path), audio_root=str(tmp_path / "audio_files"))

    row = df.set_index("sample_id").loc["Ses01F_impro01_F002"]
    assert row["emotion_4class"] == "HAPPY"


def test_load_metadata_assigns_session_speaker_split(tmp_path):
    csv_path = _write_csv(tmp_path / "training_data.csv")

    df = load_metadata(str(csv_path), audio_root=str(tmp_path / "audio_files"))

    row1 = df.set_index("sample_id").loc["Ses01F_impro01_F000"]
    assert row1["session"] == 1
    assert row1["speaker_id"] == "Ses01F"
    assert row1["split"] == "train"

    row5 = df.set_index("sample_id").loc["Ses05M_script03_2_M016"]
    assert row5["session"] == 5
    assert row5["speaker_id"] == "Ses05M"
    assert row5["split"] == "test"


def test_load_metadata_resolves_local_audio_path(tmp_path):
    audio_root = str(tmp_path / "audio_files")
    csv_path = _write_csv(tmp_path / "training_data.csv")

    df = load_metadata(str(csv_path), audio_root=audio_root)

    row = df.set_index("sample_id").loc["Ses01F_impro01_F000"]
    expected = os.path.join(
        audio_root, "Session1", "sentences", "wav", "Ses01F_impro01", "Ses01F_impro01_F000.wav"
    )
    assert row["audio_path"] == expected


def test_parse_session():
    assert parse_session("Ses01F_impro01_F000") == 1
    assert parse_session("Ses05M_script03_2_M016") == 5


def test_parse_session_invalid_raises():
    with pytest.raises(ValueError):
        parse_session("not_a_valid_id")


def test_parse_speaker_id_uses_utterance_gender_not_dialog_prefix():
    # dialog "Ses05M_..." được thu bằng mocap của diễn viên nam, nhưng utterance này
    # là lượt nói của diễn viên nữ (hậu tố "_F039") -> speaker_id phải là "Ses05F".
    assert parse_speaker_id("Ses05M_script03_2_F039") == "Ses05F"
    assert parse_speaker_id("Ses05M_script03_2_M016") == "Ses05M"


@pytest.mark.parametrize("session,expected", [(1, "train"), (2, "train"), (3, "train"), (4, "train"), (5, "test")])
def test_assign_split(session, expected):
    assert assign_split(session) == expected


def test_assign_split_invalid_session_raises():
    with pytest.raises(ValueError):
        assign_split(6)


def test_resolve_audio_path_strips_kaggle_prefix(tmp_path):
    raw = "/kaggle/working/audio_files/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"
    audio_root = str(tmp_path / "audio_files")

    result = resolve_audio_path(raw, audio_root=audio_root)

    assert result == os.path.join(
        audio_root, "Session1", "sentences", "wav", "Ses01F_impro01", "Ses01F_impro01_F000.wav"
    )


def test_resolve_audio_path_missing_marker_raises():
    with pytest.raises(ValueError):
        resolve_audio_path("/some/other/path.wav", audio_root="/local/data/IEMOCAP/audio_files")
