"""Trich SSL embedding (HuBERT-base) cho dung sample set da dung o processed_clean (4290 train +
1241 test, xxx-excluded) - de so sanh cong bang voi hand-crafted feature tren affect experiment
hien co (scripts/run_iemocap_affect_experiment.py doc processed_clean/*_features.jsonl).

processed_clean/*.jsonl khong luu audio_path (chi audio_id/emotion/speaker_id/features/error) -
nen phai resolve lai audio_path tu training_data.csv qua load_metadata(), roi filter dung theo
audio_id da co trong processed_clean de giu cung sample set, khong can biet lai tieu chi loc
"xxx" ban dau.

Chay 1 lan duy nhat (nang hon hand-crafted feature nhieu: forward pass qua HuBERT-base cho
moi utterance); ket qua cache ra jsonl cho ssl_affect.py dung lai.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perception.datasets.iemocap import load_metadata  # noqa: E402
from perception.ssl_embeddings import extract_ssl_embedding  # noqa: E402

CSV_PATH = os.path.join("data", "IEMOCAP", "training_data.csv")
AUDIO_ROOT = os.path.join("data", "IEMOCAP", "audio_files")
CLEAN_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
OUT_DIR = os.path.join("data", "IEMOCAP", "processed_clean_ssl")


def _clean_audio_ids(split):
    path = os.path.join(CLEAN_DIR, f"{split}_features.jsonl")
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids.add(json.loads(line)["audio_id"])
    return ids


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_metadata(CSV_PATH, AUDIO_ROOT)

    for split in ("train", "test"):
        keep_ids = _clean_audio_ids(split)
        split_df = df[(df["split"] == split) & (df["sample_id"].isin(keep_ids))]
        n_missing = len(keep_ids) - len(split_df)
        if n_missing:
            missing_ids = sorted(keep_ids - set(split_df["sample_id"]))
            # Lệch nhỏ (vài sample) -> cảnh báo và chạy tiếp với phần giao nhau: processed_clean
            # được build từ 1 phiên bản training_data.csv/mapping cũ hơn hiện tại (xem
            # docs/ontology_design.md mục 7 - không có script builder trong repo để tái lập chính
            # xác), nên lệch 1-2 sample là ĐÃ BIẾT, không phải lỗi CSV_PATH/AUDIO_ROOT. Lệch lớn
            # (>1%) mới raise vì khi đó nhiều khả năng là lỗi path thật.
            if n_missing / len(keep_ids) > 0.01:
                raise ValueError(
                    f"{split}: {len(keep_ids)} audio_id trong processed_clean nhung chi resolve "
                    f"duoc {len(split_df)} tu training_data.csv (thieu {n_missing}, >1%) - "
                    f"kiem tra lai CSV_PATH/AUDIO_ROOT. Vi du thieu: {missing_ids[:5]}"
                )
            print(
                f"{split}: CANH BAO bo {n_missing}/{len(keep_ids)} audio_id khong resolve duoc "
                f"tu training_data.csv hien tai (processed_clean build tu mapping cu hon): {missing_ids}"
            )

        out_path = os.path.join(OUT_DIR, f"{split}_embeddings.jsonl")
        n_ok, n_err = 0, 0
        n_total = len(split_df)
        with open(out_path, "w", encoding="utf-8") as f:
            for i, (_, row) in enumerate(split_df.iterrows(), start=1):
                try:
                    embedding = extract_ssl_embedding(row["audio_path"])
                    rec = {
                        "audio_id": row["sample_id"],
                        "emotion": row["emotion_4class"],
                        "speaker_id": row["speaker_id"],
                        "embedding": embedding.tolist(),
                        "error": None,
                    }
                    n_ok += 1
                except Exception as e:  # boundary: audio decode/model forward co the loi theo nhieu kieu
                    rec = {
                        "audio_id": row["sample_id"],
                        "emotion": row["emotion_4class"],
                        "speaker_id": row["speaker_id"],
                        "embedding": None,
                        "error": str(e),
                    }
                    n_err += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if i % 200 == 0 or i == n_total:
                    print(f"{split}: {i}/{n_total} xong ({n_ok} ok, {n_err} loi)")
        print(f"{split}: {n_ok} ok, {n_err} loi trich SSL embedding -> {out_path}")


if __name__ == "__main__":
    main()
