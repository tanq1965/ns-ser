import pandas as pd
import pytest

from perception.datasets.meld import index_split_videos, load_split_metadata, make_audio_id, resolve_audio_path


def _write_csv(path):
    df = pd.DataFrame(
        [
            {"Dialogue_ID": 1, "Utterance_ID": 1, "Emotion": "anger", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 2, "Emotion": "joy", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 3, "Emotion": "sadness", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 4, "Emotion": "neutral", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 5, "Emotion": "disgust", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 6, "Emotion": "fear", "Utterance": "..."},
            {"Dialogue_ID": 1, "Utterance_ID": 7, "Emotion": "surprise", "Utterance": "..."},
        ]
    )
    df.to_csv(path, index=False)
    return path


def test_load_split_metadata_filters_to_4_classes(tmp_path):
    csv_path = tmp_path / "train_sent_emo.csv"
    _write_csv(csv_path)

    df = load_split_metadata(str(csv_path))

    assert set(df["emotion_4class"]) == {"ANGER", "HAPPY", "SAD", "NEUTRAL"}
    assert len(df) == 4
    assert "dia1_utt1" in set(df["audio_id"])


def test_load_split_metadata_drops_disgust_fear_surprise(tmp_path):
    csv_path = tmp_path / "train_sent_emo.csv"
    _write_csv(csv_path)

    df = load_split_metadata(str(csv_path))

    assert not set(df["audio_id"]) & {"dia1_utt5", "dia1_utt6", "dia1_utt7"}


def test_make_audio_id():
    assert make_audio_id(1, 2) == "dia1_utt2"


def test_index_split_videos_parses_ids_regardless_of_subdir(tmp_path):
    subdir = tmp_path / "train_splits"
    subdir.mkdir()
    (subdir / "dia1_utt1.mp4").write_bytes(b"")
    (subdir / "dia1_utt2.mp4").write_bytes(b"")

    index = index_split_videos(str(tmp_path))

    assert set(index.keys()) == {(1, 1), (1, 2)}


def test_index_split_videos_raises_on_duplicate_key(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "dia1_utt1.mp4").write_bytes(b"")
    (tmp_path / "b" / "dia1_utt1.mp4").write_bytes(b"")

    with pytest.raises(ValueError):
        index_split_videos(str(tmp_path))


def test_resolve_audio_path_missing_raises(tmp_path):
    index = index_split_videos(str(tmp_path))

    with pytest.raises(KeyError):
        resolve_audio_path(index, 99, 99)


def test_resolve_audio_path_found(tmp_path):
    (tmp_path / "dia1_utt1.mp4").write_bytes(b"")
    index = index_split_videos(str(tmp_path))

    path = resolve_audio_path(index, 1, 1)

    assert path.endswith("dia1_utt1.mp4")
