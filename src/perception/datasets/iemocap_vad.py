"""Parse nhãn Valence/Activation/Dominance (V/A/D) gốc của IEMOCAP (data/DATA_CARD.md §VAD labels).

Nhãn này do annotator tự rate (thang 1-5), nằm trong các file
`Session{1-5}/dialog/EmoEvaluation/*.txt` của bản release gốc
(`data/IEMOCAP_full_release_withoutVideos_audioOnly/IEMOCAP_full_release/`) —
độc lập hoàn toàn với acoustic feature, không giống 4 concept F0/ENERGY/RATE/PAUSE
hiện có (suy từ ngưỡng trên chính feature). Dòng tiêu đề mỗi utterance có dạng:

    [6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]

`TURN_NAME` (cột thứ 2) cùng format với `audio_id`/`sample_id` đã dùng trong
`iemocap.py`/`processed_clean/*.jsonl`, nên join trực tiếp theo string key.
"""

import glob
import os
import re
from typing import Dict, Tuple

_VAD_LINE_RE = re.compile(
    r"^\[[\d.]+\s*-\s*[\d.]+\]\s+(\S+)\s+\w+\s+\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]"
)

VADLabels = Dict[str, Tuple[float, float, float]]


def parse_emo_evaluation_vad(path: str) -> VADLabels:
    """Đọc 1 file `EmoEvaluation/*.txt`, trả `{turn_name: (valence, activation, dominance)}`.

    Chỉ match dòng tiêu đề (bắt đầu bằng `[start - end]`) — bỏ qua các dòng chi tiết
    từng annotator (`C-E2:`, `A-E3:`...) nằm ngay dưới mỗi dòng tiêu đề.
    """
    labels: VADLabels = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            match = _VAD_LINE_RE.match(line)
            if not match:
                continue
            turn_name, valence, activation, dominance = match.groups()
            labels[turn_name] = (float(valence), float(activation), float(dominance))
    return labels


def load_vad_labels(release_root: str) -> VADLabels:
    """Đọc toàn bộ `Session*/dialog/EmoEvaluation/*.txt` dưới `release_root`.

    `release_root` là thư mục `IEMOCAP_full_release` (chứa `Session1`...`Session5`).
    """
    pattern = os.path.join(release_root, "Session*", "dialog", "EmoEvaluation", "*.txt")
    labels: VADLabels = {}
    for file_path in sorted(glob.glob(pattern)):
        labels.update(parse_emo_evaluation_vad(file_path))
    return labels
