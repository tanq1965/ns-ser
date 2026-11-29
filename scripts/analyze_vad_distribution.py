"""Thong ke phan phoi nhan Valence/Arousal(Activation) thuc cua IEMOCAP tren
processed_clean train/test, truoc khi quyet dinh nguong discretize cho neural
affect perception (xem plan: gate bat buoc truoc Milestone 2).

Bao gom:
- Thong ke tong the + theo tung emotion class (4 lop) tren TRAIN.
- Ty le roi vao moi bucket theo nguong co dinh (<=2 / (2,4) / >=4) va theo
  median-split (2 muc) de so sanh 2 chinh sach discretize.
"""

import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from perception.datasets.iemocap_vad import load_vad_labels  # noqa: E402

DATA_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
VAD_RELEASE_ROOT = os.path.join(
    "data",
    "IEMOCAP_full_release_withoutVideos_audioOnly",
    "IEMOCAP_full_release",
)
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")


def load_split_rows(split):
    path = os.path.join(DATA_DIR, f"{split}_features.jsonl")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("error"):
                continue
            rows.append(rec)
    return rows


def join_vad(rows, vad_labels):
    joined, missing = [], []
    for row in rows:
        vad = vad_labels.get(row["audio_id"])
        if vad is None:
            missing.append(row["audio_id"])
            continue
        valence, activation, _dominance = vad
        joined.append((row["audio_id"], row["emotion"], valence, activation))
    return joined, missing


def fixed_bucket(value, low_max=2.0, high_min=4.0, low_name="LOW", mid_name="MID", high_name="HIGH"):
    if value <= low_max:
        return low_name
    if value >= high_min:
        return high_name
    return mid_name


def describe(values):
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def bucket_proportions(values, median_threshold, dim_label):
    if dim_label == "valence":
        low_name, mid_name, high_name = "NEGATIVE", "NEUTRAL", "POSITIVE"
    else:
        low_name, mid_name, high_name = "LOW", "MEDIUM", "HIGH"

    fixed = Counter(fixed_bucket(v, low_name=low_name, mid_name=mid_name, high_name=high_name) for v in values)
    median_split = Counter("HIGH" if v >= median_threshold else "LOW" for v in values)
    n = len(values)
    return {
        "fixed_threshold (<=2/2-4/>=4)": {k: f"{c} ({c/n:.1%})" for k, c in fixed.items()},
        f"median_split (threshold={median_threshold:.2f})": {k: f"{c} ({c/n:.1%})" for k, c in median_split.items()},
    }


def main():
    vad_labels = load_vad_labels(VAD_RELEASE_ROOT)
    print(f"Tong so utterance co nhan VAD: {len(vad_labels)}\n")

    for split in ("train", "test"):
        rows = load_split_rows(split)
        joined, missing = join_vad(rows, vad_labels)
        print(f"=== split={split} | n_rows={len(rows)} n_joined={len(joined)} n_missing_vad={len(missing)} ===")
        if missing:
            print("  missing sample ids (dau 5):", missing[:5])

        valences = [v for _, _, v, _ in joined]
        activations = [a for _, _, _, a in joined]

        print(f"  Valence  tong the: {describe(valences)}")
        print(f"  Arousal  tong the: {describe(activations)}")

        if split == "train":
            valence_median = statistics.median(valences)
            arousal_median = statistics.median(activations)

            print(f"\n  --- Bucket proportions (TRAIN, dung de quyet dinh nguong) ---")
            print(f"  Valence: {bucket_proportions(valences, valence_median, 'valence')}")
            print(f"  Arousal: {bucket_proportions(activations, arousal_median, 'arousal')}")

            by_class_valence = defaultdict(list)
            by_class_arousal = defaultdict(list)
            for _, emotion, v, a in joined:
                by_class_valence[emotion].append(v)
                by_class_arousal[emotion].append(a)

            print("\n  --- Theo tung emotion class (TRAIN) ---")
            for emotion in EMOTIONS:
                if emotion not in by_class_valence:
                    continue
                print(f"  [{emotion}] n={len(by_class_valence[emotion])}")
                print(f"    Valence: {describe(by_class_valence[emotion])}")
                print(f"    Arousal: {describe(by_class_arousal[emotion])}")
                v_fixed = Counter(fixed_bucket(v, low_name="NEGATIVE", mid_name="NEUTRAL", high_name="POSITIVE") for v in by_class_valence[emotion])
                a_fixed = Counter(fixed_bucket(a, low_name="LOW", mid_name="MEDIUM", high_name="HIGH") for a in by_class_arousal[emotion])
                n = len(by_class_valence[emotion])
                print(f"    Valence bucket (fixed): {dict(v_fixed)} / n={n}")
                print(f"    Arousal bucket (fixed): {dict(a_fixed)} / n={n}")
        print()


if __name__ == "__main__":
    main()
