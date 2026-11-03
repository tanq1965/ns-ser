"""IEMOCAP metadata extraction, split assignment, forced-alignment readers
(docs/specs/spec_iemocap_prep.md mục 2-4). Chỉ đọc dữ liệu IEMOCAP, không sửa/di
chuyển/giải nén/copy file nào.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import pandas as pd
import soundfile as sf

LABEL_LINE_RE = re.compile(
    r"^\[(\d+\.\d+) - (\d+\.\d+)\]\s+(\S+)\s+(\w+)\s+\[(\d+\.\d+), (\d+\.\d+), (\d+\.\d+)\]"
)

GENDER_RE = re.compile(r"_([FM])\d{3}$")

SESSION_RE = re.compile(r"^Ses(\d{2})")

# [CLASS-MAP]: neu->NEUTRAL, hap/exc->HAPPY, ang->ANGER, sad->SAD; nhãn khác bỏ.
CLASS_MAP = {
    "neu": "NEUTRAL",
    "hap": "HAPPY",
    "exc": "HAPPY",
    "ang": "ANGER",
    "sad": "SAD",
}

# Xác minh thực nghiệm trên dữ liệu thật (không giả định trước): các nhãn
# này là token im lặng/biên câu, không phải từ/âm vị thật.
WDSEG_SILENCE_LABELS = {"<s>", "</s>", "<sil>"}
PHSEG_SILENCE_LABELS = {"SIL"}


def extract_gender(turn_name: str) -> str:
    """Lấy giới tính NGƯỜI NÓI từ turn_name (vd Ses05M_script01_1_F002 -> 'F').

    Chữ F/M ngay sau "Ses{XX}" KHÔNG phải giới tính người nói — chỉ regex
    hậu tố "_[FM]\\d{3}" ở cuối turn_name mới đúng.
    """
    match = GENDER_RE.search(turn_name)
    if not match:
        raise ValueError(f"Không tìm được giới tính trong turn_name: {turn_name!r}")
    return match.group(1)


def map_emotion_4class(emotion_raw: str) -> Optional[str]:
    """Ánh xạ nhãn gốc IEMOCAP sang 1 trong 4 lớp theo [CLASS-MAP], None nếu bị loại."""
    return CLASS_MAP.get(emotion_raw)


def _parse_emo_evaluation_file(path: Path, session: int) -> list[dict]:
    """Parse 1 file EmoEvaluation/<dialog_id>.txt thành list record (1 record / câu)."""
    dialog_id = path.stem
    dialog_type = "impro" if "impro" in dialog_id else "script"

    records: list[dict] = []
    current: Optional[dict] = None

    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            label_match = LABEL_LINE_RE.match(line)
            if label_match:
                start, end, turn_name, emotion_raw, val, act, dom = label_match.groups()
                gender = extract_gender(turn_name)
                current = {
                    "audio_id": turn_name,
                    "session": session,
                    "dialog_id": dialog_id,
                    "dialog_type": dialog_type,
                    "speaker_id": f"Ses{session:02d}_{gender}",
                    "gender": gender,
                    "emotion_raw": emotion_raw,
                    "emotion_4class": map_emotion_4class(emotion_raw),
                    "val": float(val),
                    "act": float(act),
                    "dom": float(dom),
                    "n_cat_raters": 0,
                    "n_dim_raters": 0,
                    "start": float(start),
                    "end": float(end),
                    "duration_label": float(end) - float(start),
                }
                records.append(current)
                continue

            if current is None:
                continue
            stripped = line.strip()
            if stripped.startswith("C-"):
                current["n_cat_raters"] += 1
            elif stripped.startswith("A-"):
                current["n_dim_raters"] += 1

    return records


def _has_alignment(root: Path, session: int, dialog_id: str, turn_name: str) -> bool:
    base = root / f"Session{session}" / "sentences" / "ForcedAlignment" / dialog_id
    return all((base / f"{turn_name}.{ext}").exists() for ext in ("wdseg", "syseg", "phseg"))


def build_metadata(root: Path) -> pd.DataFrame:
    """Đọc toàn bộ nhãn EmoEvaluation (cấp ngoài cùng, mỗi Session) + đối
    chiếu wav/forced-alignment, trả về 1 dòng / câu (docs/specs/spec_iemocap_prep.md mục 2).
    """
    root = Path(root)
    records: list[dict] = []

    for session in range(1, 6):
        emo_dir = root / f"Session{session}" / "dialog" / "EmoEvaluation"
        for txt_path in sorted(emo_dir.glob("*.txt")):
            records.extend(_parse_emo_evaluation_file(txt_path, session))

    df = pd.DataFrame.from_records(records)

    wav_relpaths: list[str] = []
    durations: list[Optional[float]] = []
    has_alignment: list[bool] = []
    for row in df.itertuples():
        wav_relpath = Path(f"Session{row.session}") / "sentences" / "wav" / row.dialog_id / f"{row.audio_id}.wav"
        wav_relpaths.append(wav_relpath.as_posix())
        wav_abspath = root / wav_relpath
        if wav_abspath.exists():
            info = sf.info(wav_abspath)
            durations.append(info.frames / info.samplerate)
        else:
            durations.append(None)
        has_alignment.append(_has_alignment(root, row.session, row.dialog_id, row.audio_id))

    df["wav_relpath"] = wav_relpaths
    df["duration_wav"] = durations
    df["has_alignment"] = has_alignment
    df["split"] = None

    return df


def assign_splits(metadata: pd.DataFrame, val_fraction: float = 0.15, seed: int = 2026) -> pd.DataFrame:
    """Chia theo dialog_id (docs/specs/spec_iemocap_prep.md mục 3).

    Session 5 -> test. Với mỗi session 1-4: round-half-up(val_fraction *
    số dialog), tối thiểu 1 dialog, chọn ngẫu nhiên (seed) -> val. Phần còn
    lại của session 1-4 -> train.
    """
    df = metadata.copy()
    df["split"] = None
    df.loc[df["session"] == 5, "split"] = "test"

    for session in range(1, 5):
        session_dialogs = sorted(df.loc[df["session"] == session, "dialog_id"].unique())
        if not session_dialogs:
            continue
        n_val = max(1, math.floor(len(session_dialogs) * val_fraction + 0.5))
        val_dialogs = pd.Series(session_dialogs).sample(n=n_val, random_state=seed).tolist()
        df.loc[df["dialog_id"].isin(val_dialogs), "split"] = "val"

    train_mask = (df["session"] != 5) & (df["split"] != "val")
    df.loc[train_mask, "split"] = "train"

    return df


def _read_segments(path: Path, label_index: int) -> pd.DataFrame:
    """Đọc 1 file .wdseg/.syseg/.phseg thành (start_frame, end_frame, label).

    Bỏ qua dòng header và dòng "Total score: ..." vì cột đầu không parse
    được thành int (không cần biết trước format chính xác của 2 loại dòng này).
    """
    rows = []
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            try:
                start_frame = int(tokens[0])
            except ValueError:
                continue
            end_frame = int(tokens[1])
            label = tokens[label_index]
            rows.append((start_frame, end_frame, label))
    return pd.DataFrame(rows, columns=["start_frame", "end_frame", "label"])


def _frames_to_seconds(df: pd.DataFrame, frame_period_s: float) -> pd.DataFrame:
    out = df.copy()
    out["start_s"] = out["start_frame"] * frame_period_s
    out["end_s"] = (out["end_frame"] + 1) * frame_period_s
    return out[["start_s", "end_s", "label"]].reset_index(drop=True)


def read_wdseg(path: Path, frame_period_s: float, drop_silence: bool = True) -> pd.DataFrame:
    """Đọc .wdseg (từ). Nhãn im lặng/biên câu thực nghiệm: <s>, </s>, <sil>."""
    df = _read_segments(path, label_index=3)
    if drop_silence:
        df = df[~df["label"].isin(WDSEG_SILENCE_LABELS)]
    return _frames_to_seconds(df, frame_period_s)


def read_syseg(path: Path, frame_period_s: float) -> pd.DataFrame:
    """Đọc .syseg (âm tiết). Xác minh thực nghiệm: không có nhãn im lặng trong .syseg."""
    df = _read_segments(path, label_index=2)
    return _frames_to_seconds(df, frame_period_s)


def read_phseg(path: Path, frame_period_s: float, drop_silence: bool = True) -> pd.DataFrame:
    """Đọc .phseg (âm vị). Cột label chỉ lấy âm vị chính (tokens[3]), bỏ 3
    cột ngữ cảnh/vị trí tam âm vị (vd "IX SIL K b") nếu có. Nhãn im lặng
    thực nghiệm: SIL.
    """
    df = _read_segments(path, label_index=3)
    if drop_silence:
        df = df[~df["label"].isin(PHSEG_SILENCE_LABELS)]
    return _frames_to_seconds(df, frame_period_s)
