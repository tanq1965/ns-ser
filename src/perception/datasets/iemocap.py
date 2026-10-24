"""IEMOCAP metadata parsing (data/DATA_CARD.md — IEMOCAP là dataset chính).

IEMOCAP gốc có 9 lớp cảm xúc (Anger, Frustration, Excited, Neutral, Sadness,
Happiness, Fear, Surprise, Disgust); project chỉ dùng 4 lớp khớp
`knowledge/ontology.yaml` (anger→ANGER, happiness→HAPPY, excited→HAPPY,
sadness→SAD, neutral→NEUTRAL) — frustration/fear/surprise/disgust bị loại bỏ
hẳn, không map sang lớp nào khác (Excited gộp vào HAPPY theo convention
"IEMOCAP 4-class" chuẩn dùng trong literature SER).

Split: theo Session, Session 1-4 train / Session 5 test (DATA_CARD.md §Dataset
chính — tránh speaker leakage). Ngưỡng acoustic PHẢI refit riêng trên train
split của IEMOCAP, không dùng lại threshold đã tune cho MELD (ngưỡng không
mang được giữa các dataset — DATA_CARD.md §Concept labeling).
"""

import os
import re
from typing import Dict

import pandas as pd

_EMOTION_MAP = {
    "anger": "ANGER",
    "happiness": "HAPPY",
    "excited": "HAPPY",
    "sadness": "SAD",
    "neutral": "NEUTRAL",
}

# vd "Ses05M_script03_2_M016" -> session="05", speaker_gender="M"
# vd "Ses01F_impro01_F000" -> session="01", speaker_gender="F"
_FILE_ID_RE = re.compile(r"^Ses(\d{2})[MF]_.+_([MF])\d+$")

SESSION_SPLIT: Dict[int, str] = {1: "train", 2: "train", 3: "train", 4: "train", 5: "test"}


def parse_session(file_id: str) -> int:
    match = _FILE_ID_RE.match(file_id)
    if not match:
        raise ValueError(f"file_id không đúng format IEMOCAP: '{file_id}'")
    return int(match.group(1))


def parse_speaker_id(file_id: str) -> str:
    """Speaker thật của utterance = (session, gender) — 10 speaker duy nhất trên toàn bộ IEMOCAP.

    Lưu ý: không dùng tiền tố "SesNNx" đứng đầu file_id làm speaker_id — tiền tố đó
    chỉ cho biết diễn viên nào đeo cảm biến mocap trong dialog, không phải người nói
    của riêng utterance này (một dialog chứa lượt nói của cả 2 diễn viên).
    """
    match = _FILE_ID_RE.match(file_id)
    if not match:
        raise ValueError(f"file_id không đúng format IEMOCAP: '{file_id}'")
    session, gender = match.group(1), match.group(2)
    return f"Ses{session}{gender}"


def assign_split(session: int) -> str:
    if session not in SESSION_SPLIT:
        raise ValueError(f"Session không hợp lệ (phải 1-5): {session}")
    return SESSION_SPLIT[session]


def resolve_audio_path(raw_path: str, audio_root: str) -> str:
    """Thay tiền tố gốc trong csv (vd '/kaggle/working/audio_files/...') bằng `audio_root` local."""
    marker = "audio_files"
    idx = raw_path.replace("\\", "/").find(marker)
    if idx == -1:
        raise ValueError(f"audio_path không chứa '{marker}': '{raw_path}'")
    relative = raw_path.replace("\\", "/")[idx + len(marker) :].lstrip("/")
    return os.path.normpath(os.path.join(audio_root, *relative.split("/")))


def load_metadata(csv_path: str, audio_root: str) -> pd.DataFrame:
    """Đọc training_data.csv, lọc 9->4 lớp, thêm cột emotion_4class/session/speaker_id/split/audio_path.

    Trả về DataFrame với các cột: sample_id, emotion, emotion_4class, session,
    speaker_id, split, audio_path — khớp contract `sample_id/speaker_id/emotion/audio_path`
    trong docs/speech_to_concept_prototype.md.
    """
    df = pd.read_csv(csv_path)
    df["emotion_4class"] = df["emotion"].str.lower().map(_EMOTION_MAP)
    df = df.dropna(subset=["emotion_4class"]).copy()

    df["session"] = df["file_id"].map(parse_session)
    df["speaker_id"] = df["file_id"].map(parse_speaker_id)
    df["split"] = df["session"].map(assign_split)
    df["audio_path"] = df["audio_path"].map(lambda p: resolve_audio_path(p, audio_root))

    df = df.rename(columns={"file_id": "sample_id"})
    return df[["sample_id", "emotion", "emotion_4class", "session", "speaker_id", "split", "audio_path"]]
