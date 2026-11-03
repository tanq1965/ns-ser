"""Orchestrator Việc 2 (docs/specs/spec_viec2_K_P3_P1rate.md).

--parts A       (mặc định): chỉ Phần A (đáp án P1), không cần gate prereg.
--parts A,B,C,D : thêm K1-K5/P3/[P1-RATE]. Cần --fake (bảng giả, bỏ gate)
                  hoặc gate prereg pass (dữ liệu thật).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.features import load_feature_table  # noqa: E402
from evaluation.k_checks import audio_id_diff, count_nan_or_sentinel, grep_patterns  # noqa: E402
from evaluation.p1_groundtruth import iemocap_p1_groundtruth, meld_p1_syllables  # noqa: E402
from evaluation.p1_rate_eval import (  # noqa: E402
    evaluate_iemocap_pause_descriptive,
    evaluate_iemocap_speaking_rate,
    evaluate_meld_speaking_rate,
)
from evaluation.p3 import c2_association_table, c2_neutral_sensitivity, c3_spearman_matrix, filter_meld_main_characters  # noqa: E402
from evaluation.prereg_gate import require_prereg_commit  # noqa: E402
from evaluation.stats_utils import spearman_with_ci  # noqa: E402

P1_GROUNDTRUTH_COLUMNS = ["n_syllables", "syl_rate_total", "sil_ratio_all", "sil_ratio_internal", "n_internal_pauses"]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_iemocap_root() -> Path | None:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT")
    if not root_value:
        return None
    root_path = Path(root_value)
    if not root_path.is_absolute():
        root_path = env_path.parent / root_path
    return root_path.resolve()


def run_part_a_iemocap(config: dict, root: Path, final_comparison: bool = False) -> dict:
    """A1: đáp án P1 từ forced alignment IEMOCAP (chỉ train, chỉ has_alignment)."""
    metadata = pd.read_csv(REPO_ROOT / config["iemocap"]["metadata_path"])

    # Chỉ dùng cho số liệu báo cáo in dưới đây — lớp bảo vệ thật nằm trong
    # iemocap_p1_groundtruth (gọi check_test_seal cho mọi split có trong metadata).
    train_all = metadata[metadata["split"] == "train"]
    train_with_alignment = train_all[train_all["has_alignment"]]
    train_without_alignment = train_all[~train_all["has_alignment"]]

    groundtruth = iemocap_p1_groundtruth(
        metadata,
        root,
        frame_period_s=config["frame_period_s"],
        internal_pause_min_s=config["internal_pause_min_s"],
        final_comparison=final_comparison,
        splits=("train",),
    )

    out_path = REPO_ROOT / config["iemocap"]["p1_groundtruth_out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groundtruth.to_csv(out_path, index=False)

    merged = groundtruth.merge(metadata[["audio_id", "emotion_4class"]], on="audio_id", how="left")
    distribution_by_emotion = merged.groupby("emotion_4class")[P1_GROUNDTRUTH_COLUMNS].describe()
    overall_distribution = groundtruth[P1_GROUNDTRUTH_COLUMNS].describe()

    print("\n=== Phần A1 (IEMOCAP, dữ liệu thật) ===")
    print(f"Số câu train: {len(train_all)}")
    print(f"Số câu dùng (has_alignment=True): {len(train_with_alignment)}")
    print(
        f"Số câu bị loại (has_alignment=False): {len(train_without_alignment)} "
        "- lý do: thiếu >=1 trong {.wdseg, .syseg, .phseg}"
    )
    print(f"ID bị loại: {sorted(train_without_alignment['audio_id'].tolist())}")
    print(f"\nĐã ghi {out_path} ({len(groundtruth)} dòng).")
    print("\nPhân bố tổng (5 cột, toàn bộ câu dùng):")
    print(overall_distribution)
    print("\nPhân bố theo emotion_4class (chỉ mô tả):")
    print(distribution_by_emotion)

    return {
        "n_train_total": int(len(train_all)),
        "n_train_used_has_alignment": int(len(train_with_alignment)),
        "n_train_excluded_no_alignment": int(len(train_without_alignment)),
        "excluded_audio_ids": sorted(train_without_alignment["audio_id"].tolist()),
        "out_path": str(out_path),
        "overall_distribution": overall_distribution.to_dict(),
    }


def run_part_a_meld(config: dict) -> dict | None:
    """A2: đếm âm tiết transcript MELD. Bỏ qua (không tạo file) nếu chưa có transcript thật."""
    transcript_path = REPO_ROOT / config["meld"]["transcript_train_path"]
    if not transcript_path.exists():
        print(f"\n=== Phần A2 (MELD) === BỎ QUA: không có {transcript_path} (MELD chưa có trong repo).")
        print("Không tạo file output rỗng — chỉ unit test bằng chuỗi mẫu (xem tests/test_p1_groundtruth.py).")
        return None

    transcript_df = pd.read_csv(transcript_path)
    result = meld_p1_syllables(transcript_df)
    out_path = REPO_ROOT / config["meld"]["p1_syllables_out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"\n=== Phần A2 (MELD) === Đã ghi {out_path} ({len(result)} dòng).")
    print(f"Tỉ lệ OOV trung bình: {result['oov_rate'].mean():.4f}")
    return {"out_path": str(out_path), "n": len(result), "mean_oov_rate": float(result["oov_rate"].mean())}


def run_part_b(features_df: pd.DataFrame, metadata_ids: list) -> dict:
    """K1-K5 (docs/specs/spec_viec2_K_P3_P1rate.md Phần B)."""
    report: dict = {}

    grep_hits = grep_patterns(
        REPO_ROOT, [r"normaliz", r"loudnorm", r"pyloudnorm", r"np\.max\(np\.abs", r"voiced_segment_count", r"energy_mean"]
    )
    report["K1_grep"] = grep_hits
    report["K1_note"] = (
        "Code pipeline chưa có trong repo và hợp đồng mục 1 không có "
        "cột peak/RMS -> chưa phân loại được K1 ở bước này."
    )

    if features_df["num_pauses"].notna().any():
        mask = features_df["num_pauses"].notna()
        proxy = (features_df.loc[mask, "num_pauses"] + 1) / features_df.loc[mask, "duration_sec"]
        report["K2"] = spearman_with_ci(
            features_df.loc[mask, "speaking_rate"], proxy, cluster_ids=features_df.loc[mask, "dialog_id"]
        )
    else:
        report["K2"] = None
        report["K2_note"] = "num_pauses toàn bộ trống -> không tính được."

    report["K3"] = audio_id_diff(metadata_ids, features_df["audio_id"].tolist())

    report["K4"] = spearman_with_ci(
        features_df["energy_mean"], features_df["pause_ratio"], cluster_ids=features_df["dialog_id"]
    )

    report["K5"] = count_nan_or_sentinel(features_df["f0_mean"], sentinel_values=[0.0, -1.0])

    return report


def run_part_c(features_df: pd.DataFrame, dataset: str, n_boot: int, seed: int, activation_threshold: float) -> dict:
    """P3 (docs/specs/spec_viec2_K_P3_P1rate.md Phần C)."""
    df = filter_meld_main_characters(features_df) if dataset == "MELD" else features_df

    c2 = c2_association_table(df, n_boot=n_boot, seed=seed, activation_threshold=activation_threshold)
    c2_neutral = c2_neutral_sensitivity(df, n_boot=n_boot, seed=seed, activation_threshold=activation_threshold)
    c3 = c3_spearman_matrix(df)

    return {
        "c2_association_table": c2.to_dict(orient="records"),
        "c2_neutral_sensitivity": c2_neutral.to_dict(orient="records"),
        "c3_spearman_matrix": c3["matrix"].to_dict(),
        "c3_highlighted_pairs": c3["highlighted_pairs"],
        "any_activated": bool(c2["activated"].any()),
    }


def run_part_d(features_df: pd.DataFrame, dataset: str, groundtruth_path: Path) -> dict | None:
    """[P1-RATE] (docs/specs/spec_viec2_K_P3_P1rate.md Phần D)."""
    if not groundtruth_path.exists():
        print(f"[Phần D] BỎ QUA ({dataset}): không có {groundtruth_path}.")
        return None

    groundtruth_df = pd.read_csv(groundtruth_path)
    if dataset == "IEMOCAP":
        rate = evaluate_iemocap_speaking_rate(features_df, groundtruth_df)
        pause = evaluate_iemocap_pause_descriptive(features_df, groundtruth_df)
        return {"speaking_rate": rate, "pause_descriptive": pause}
    rate = evaluate_meld_speaking_rate(features_df, groundtruth_df)
    return {"speaking_rate": rate}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", default="A", help='vd "A" hoặc "A,B,C,D"')
    parser.add_argument("--fake", action="store_true", help="Dùng bảng đặc trưng giả, bỏ gate prereg")
    parser.add_argument("--final-comparison", action="store_true")
    parser.add_argument("--config", default="experiments/configs/viec2.yaml")
    parser.add_argument("--out-dir", default=None, help="Thư mục chứa output run (mặc định: experiments/runs/)")
    args = parser.parse_args()

    parts = {p.strip().upper() for p in args.parts.split(",")}
    config = load_config(REPO_ROOT / args.config)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"fake_{timestamp}" if args.fake else f"run_{timestamp}"
    runs_base = Path(args.out_dir) if args.out_dir else REPO_ROOT / "experiments" / "runs"
    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"run_id": run_id, "fake": args.fake, "parts_run": sorted(parts), "seed": config["seed"]}

    if "A" in parts:
        root_path = resolve_iemocap_root()
        if root_path is not None and root_path.exists():
            result["part_a_iemocap"] = run_part_a_iemocap(config, root_path, final_comparison=args.final_comparison)
        else:
            print("Thiếu/không tồn tại IEMOCAP_ROOT -> bỏ qua Phần A1.")
        result["part_a_meld"] = run_part_a_meld(config)

    other_parts = sorted(parts - {"A"})
    if other_parts:
        if args.fake:
            print("\n[--fake] Bỏ qua kiểm tra prereg commit (không phải dữ liệu thật).")
            meld_features_path = REPO_ROOT / config["fake"]["meld_features_path"]
            iemocap_features_path = REPO_ROOT / config["fake"]["iemocap_features_path"]
        else:
            commit_hash = require_prereg_commit(REPO_ROOT)
            result["prereg_commit"] = commit_hash
            print(f"\nprereg_commit = {commit_hash}")
            meld_features_path = REPO_ROOT / config["meld"]["features_train_path"]
            iemocap_features_path = REPO_ROOT / config["iemocap"]["features_train_path"]

        for dataset, features_path in [("IEMOCAP", iemocap_features_path), ("MELD", meld_features_path)]:
            if not features_path.exists():
                print(f"\nBỎ QUA {dataset} B/C/D: không có {features_path}.")
                continue

            features_df = load_feature_table(features_path, final_comparison=args.final_comparison)
            features_df = features_df[features_df["split"] == "train"]  # Việc 2 chỉ dùng train

            dataset_key = dataset.lower()

            if "B" in other_parts:
                metadata_path = REPO_ROOT / config[dataset_key]["metadata_path"] if dataset == "IEMOCAP" else None
                metadata_ids = (
                    pd.read_csv(metadata_path)["audio_id"].tolist()
                    if metadata_path and metadata_path.exists()
                    else features_df["audio_id"].tolist()
                )
                result[f"part_b_{dataset_key}"] = run_part_b(features_df, metadata_ids)

            if "C" in other_parts:
                result[f"part_c_{dataset_key}"] = run_part_c(
                    features_df, dataset, config["n_bootstrap"], config["seed"], config["activation_threshold"]
                )

            if "D" in other_parts:
                if args.fake:
                    groundtruth_path = REPO_ROOT / config["fake"][f"{dataset_key}_groundtruth_path"]
                else:
                    groundtruth_path = (
                        REPO_ROOT / config["iemocap"]["p1_groundtruth_out"]
                        if dataset == "IEMOCAP"
                        else REPO_ROOT / config["meld"]["p1_syllables_out"]
                    )
                result[f"part_d_{dataset_key}"] = run_part_d(features_df, dataset, groundtruth_path)

    out_path = run_dir / "viec2.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
