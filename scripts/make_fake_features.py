"""Sinh bảng đặc trưng GIẢ đúng hợp đồng mục 1 (docs/specs/spec_viec2_K_P3_P1rate.md),
để chạy thử toàn bộ Phần B-D. KHÔNG phải dữ liệu thật — chỉ dùng để kiểm tra
code chạy đúng logic trước khi có bảng đặc trưng thật.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

MELD_CHARACTERS = ["Chandler", "Joey", "Monica", "Phoebe", "Rachel", "Ross", "Gunther"]
MELD_GENDER = {
    "Chandler": "M",
    "Joey": "M",
    "Ross": "M",
    "Monica": "F",
    "Phoebe": "F",
    "Rachel": "F",
}
EMOTIONS = ["ANGER", "HAPPY", "SAD", "NEUTRAL"]


def make_fake_feature_table(dataset: str, split: str, n_rows: int, seed: int = 2026) -> pd.DataFrame:
    """Sinh 1 bảng giả đúng hợp đồng mục 1 cho (dataset, split).

    tok_* được gán có liên hệ thật với speaker/gender (MELD) để Phần C (P3)
    có số để chạy thử cả 2 nhánh kích hoạt/không kích hoạt.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n_rows):
        if dataset == "MELD":
            dialog_id = f"dial{i // 4}"
            speaker_id = MELD_CHARACTERS[i % len(MELD_CHARACTERS)]
            gender = MELD_GENDER.get(speaker_id, "")
        else:
            session = 1 + (i % 4)
            dialog_id = f"Ses0{session}_fake{i // 8}"
            gender = "F" if i % 2 == 0 else "M"
            speaker_id = f"Ses0{session}_{gender}"

        duration_sec = float(rng.uniform(1.0, 5.0))
        speaking_rate = float(rng.uniform(1.5, 5.0))
        pause_ratio = float(rng.uniform(0.0, 0.4))
        f0_mean = float(rng.uniform(100, 300))
        energy_mean = float(rng.uniform(0.1, 1.0))

        rows.append(
            {
                "audio_id": f"{dataset}_{split}_{i:05d}",
                "dataset": dataset,
                "split": split,
                "dialog_id": dialog_id,
                "speaker_id": speaker_id,
                "gender": gender,
                "emotion_4class": EMOTIONS[i % len(EMOTIONS)],
                "duration_sec": duration_sec,
                "f0_mean": f0_mean,
                "energy_mean": energy_mean,
                "speaking_rate": speaking_rate,
                "pause_ratio": pause_ratio,
                "num_pauses": int(rng.integers(0, 5)),
                "tok_F0": int(f0_mean >= 200),
                "tok_ENERGY": int(energy_mean >= 0.55),
                "tok_RATE": int(speaking_rate >= 3.25),
                "tok_PAUSE": int(pause_ratio >= 0.2),
                "threshold_version": f"{dataset}_{split}_FAKE",
            }
        )

    return pd.DataFrame(rows)


def make_fake_iemocap_groundtruth(features_df: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Groundtruth giả khớp audio_id với make_fake_feature_table("IEMOCAP", ...),
    để Phần D có thể chạy thử thật (không chỉ bị chặn bởi guard merge rỗng).
    syl_rate_total/sil_ratio_* được sinh có tương quan với speaking_rate/pause_ratio
    (cộng nhiễu) để Phần D có ca "đạt" (rho >= 0,30) lẫn ca thực tế để kiểm tra logic.
    """
    rng = np.random.default_rng(seed)
    n = len(features_df)
    noise = rng.normal(0, 0.3, n)
    syl_rate_total = features_df["speaking_rate"].to_numpy() + noise
    sil_ratio_all = features_df["pause_ratio"].to_numpy() + rng.normal(0, 0.02, n)
    sil_ratio_internal = sil_ratio_all * 0.7

    return pd.DataFrame(
        {
            "audio_id": features_df["audio_id"].to_numpy(),
            "n_syllables": rng.integers(1, 20, n),
            "syl_rate_total": syl_rate_total,
            "sil_ratio_all": sil_ratio_all,
            "sil_ratio_internal": sil_ratio_internal,
            "n_internal_pauses": rng.integers(0, 5, n),
        }
    )


def make_fake_meld_groundtruth(features_df: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """Groundtruth giả khớp audio_id với make_fake_feature_table("MELD", ...)."""
    rng = np.random.default_rng(seed)
    n = len(features_df)
    noise = rng.normal(0, 0.3, n)
    n_syllables = np.clip((features_df["speaking_rate"].to_numpy() + noise) * features_df["duration_sec"].to_numpy(), 1, None)

    return pd.DataFrame(
        {
            "audio_id": features_df["audio_id"].to_numpy(),
            "n_syllables": n_syllables.round().astype(int),
            "oov_rate": rng.uniform(0, 0.2, n),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None, help="Mặc định: data/<dataset>/ (đã gitignore)")
    parser.add_argument("--n-rows", type=int, default=240)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for dataset in ["MELD", "IEMOCAP"]:
        df = make_fake_feature_table(dataset, "train", args.n_rows, args.seed)
        out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "data" / dataset.lower()
        out_dir.mkdir(parents=True, exist_ok=True)
        # Hậu tố _FAKE để không bao giờ bị nhầm với bảng đặc trưng thật.
        out_path = out_dir / "features_train_FAKE.csv"
        df.to_csv(out_path, index=False)
        print(f"Đã ghi {out_path} ({len(df)} dòng, FAKE)")

        if dataset == "IEMOCAP":
            groundtruth = make_fake_iemocap_groundtruth(df, args.seed)
            gt_path = out_dir / "p1_groundtruth_train_FAKE.csv"
        else:
            groundtruth = make_fake_meld_groundtruth(df, args.seed)
            gt_path = out_dir / "p1_syllables_train_FAKE.csv"
        groundtruth.to_csv(gt_path, index=False)
        print(f"Đã ghi {gt_path} ({len(groundtruth)} dòng, FAKE)")


if __name__ == "__main__":
    main()
