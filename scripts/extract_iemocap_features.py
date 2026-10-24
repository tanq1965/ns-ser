"""Trich xuat acoustic feature cho toan bo IEMOCAP 4-class, cache ra jsonl theo split.

Chay 1 lan duy nhat; ket qua dung lai cho fit_thresholds + chay pipeline reasoning
(data/DATA_CARD.md: audio goc va feature da trich khong commit vao git).
"""

import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perception.datasets.iemocap import load_metadata  # noqa: E402
from perception.features import extract_features  # noqa: E402

CSV_PATH = os.path.join("data", "IEMOCAP", "training_data.csv")
AUDIO_ROOT = os.path.join("data", "IEMOCAP", "audio_files")
OUT_DIR = os.path.join("data", "IEMOCAP", "processed")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_metadata(CSV_PATH, AUDIO_ROOT)

    for split in ("train", "test"):
        split_df = df[df["split"] == split]
        out_path = os.path.join(OUT_DIR, f"{split}_features.jsonl")
        n_ok, n_err = 0, 0
        with open(out_path, "w", encoding="utf-8") as f:
            for _, row in split_df.iterrows():
                try:
                    feat = extract_features(row["audio_path"], audio_id=row["sample_id"])
                    rec = {
                        "audio_id": row["sample_id"],
                        "emotion": row["emotion_4class"],
                        "speaker_id": row["speaker_id"],
                        "features": asdict(feat),
                        "error": None,
                    }
                    n_ok += 1
                except Exception as e:  # boundary: audio decode co the loi theo nhieu kieu khac nhau
                    rec = {
                        "audio_id": row["sample_id"],
                        "emotion": row["emotion_4class"],
                        "speaker_id": row["speaker_id"],
                        "features": None,
                        "error": str(e),
                    }
                    n_err += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{split}: {n_ok} ok, {n_err} loi feature extraction -> {out_path}")


if __name__ == "__main__":
    main()
