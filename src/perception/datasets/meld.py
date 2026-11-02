"""MELD metadata parsing (data/DATA_CARD.md — MELD dùng làm dataset dự phòng).

MELD gốc có 7 lớp cảm xúc; project chỉ dùng 4 lớp khớp `knowledge/ontology.yaml`
(anger→ANGER, joy→HAPPY, sadness→SAD, neutral→NEUTRAL) — disgust/fear/surprise
bị loại bỏ hẳn, không map sang lớp nào khác.
"""

import glob
import os
import re
from typing import Dict, Tuple

import pandas as pd

_EMOTION_MAP = {
    "anger": "ANGER",
    "joy": "HAPPY",
    "sadness": "SAD",
    "neutral": "NEUTRAL",
}

_VIDEO_NAME_RE = re.compile(r"dia(\d+)_utt(\d+)\.mp4$", re.IGNORECASE)


def make_audio_id(dialogue_id: int, utterance_id: int) -> str:
    return f"dia{dialogue_id}_utt{utterance_id}"


def load_split_metadata(csv_path: str) -> pd.DataFrame:
    """Đọc {train,dev,test}_sent_emo.csv, lọc 7->4 lớp, thêm cột emotion_4class + audio_id."""
    df = pd.read_csv(csv_path)
    df["emotion_4class"] = df["Emotion"].str.lower().map(_EMOTION_MAP)
    df = df.dropna(subset=["emotion_4class"]).copy()
    df["audio_id"] = [
        make_audio_id(dialogue_id, utterance_id)
        for dialogue_id, utterance_id in zip(df["Dialogue_ID"], df["Utterance_ID"])
    ]
    return df


def index_split_videos(split_dir: str) -> Dict[Tuple[int, int], str]:
    """glob mọi `dia{D}_utt{U}.mp4` dưới `split_dir` (đệ quy), parse id từ tên file.

    Không hardcode tên thư mục con vì cấu trúc thật của MELD.Raw.tar.gz sau giải nén
    chưa verify được (xem plan). Raise ValueError nếu 2 file trùng (dialogue_id, utterance_id).
    """
    index: Dict[Tuple[int, int], str] = {}
    for path in glob.glob(os.path.join(split_dir, "**", "*.mp4"), recursive=True):
        match = _VIDEO_NAME_RE.match(os.path.basename(path))
        if not match:
            continue
        key = (int(match.group(1)), int(match.group(2)))
        if key in index:
            raise ValueError(f"Trùng file cho (dialogue_id, utterance_id)={key}: '{index[key]}' và '{path}'")
        index[key] = path
    return index


def resolve_audio_path(video_index: Dict[Tuple[int, int], str], dialogue_id: int, utterance_id: int) -> str:
    key = (dialogue_id, utterance_id)
    if key not in video_index:
        raise KeyError(f"Không tìm thấy video cho (dialogue_id, utterance_id)={key}")
    return video_index[key]
