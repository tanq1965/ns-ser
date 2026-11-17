"""Kiểm độc lập kết quả phân rã (docs/decisions.md entry "2026-11-17 — Kiểm
chứng độc lập kết quả chạy", mục 1).

KHÔNG import src/reasoning, src/evaluation — CHỈ pandas/numpy. Đầu vào:
predictions_{train,val}.csv + rule_v2_n0.json của 1 run (Bước 2).

Kiểm:
(a) audio_id không thiếu/thừa/trùng so với metadata.csv (lọc split ngay khi
    đọc, KHÔNG đối chiếu features_*_sylber.csv, KHÔNG đọc/đếm/in dòng test).
(b) nhãn (emotion_4class) trong predictions khớp metadata.csv từng dòng.
(c) luật ĐỘC LẬP (không copy code reasoning) trùng cột pred_infer 100% — mặc
    định luật v1 (nấc 0); `--rule-set <variant>` đổi sang 1 trong 6 bộ luật
    nấc 1 (docs/decisions.md:548-553) viết độc lập ở `independent_rule_v2_label`.
(d) tính lại UA, recall từng lớp cho C16/C4/infer (độc lập, không copy
    ua_score/recall_per_class) trên train và val, so với decomposition_b0
    trong rule_v2_n0.json, lệch phải <= 1e-12.
(e) pred_C16/pred_C4 không có NaN (bộ mapping có fallback đủ 16/4 ô nên lẽ ra
    không bao giờ NaN — NaN ở đây là dấu hiệu lỗi, không phải no_match hợp lệ
    như pred_infer).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASS_ORDER = ["ANGER", "HAPPY", "NEUTRAL", "SAD"]
METRIC_TOLERANCE = 1e-12


def load_metadata_split(metadata_path: Path, split: str) -> pd.DataFrame:
    """Đọc metadata.csv, LỌC split NGAY khi đọc — không giữ, không in, không
    đếm dòng của split khác (đặc biệt 'test') ở bất kỳ bước nào sau đây."""
    meta = pd.read_csv(metadata_path, usecols=["audio_id", "split", "emotion_4class"])
    meta = meta[(meta["split"] == split) & meta["emotion_4class"].notna()][["audio_id", "emotion_4class"]]
    return meta.reset_index(drop=True)


def check_utterance_ids(pred_df: pd.DataFrame, meta_split: pd.DataFrame) -> dict:
    pred_ids = pred_df["audio_id"]
    meta_ids = set(meta_split["audio_id"])
    pred_ids_set = set(pred_ids)

    n_duplicated = int(pred_ids.duplicated().sum())
    missing = meta_ids - pred_ids_set
    extra = pred_ids_set - meta_ids

    return {
        "n_pred": int(len(pred_df)),
        "n_meta": int(len(meta_split)),
        "n_duplicated_in_pred": n_duplicated,
        "n_missing_vs_meta": len(missing),
        "n_extra_vs_meta": len(extra),
        "missing_examples": sorted(missing)[:5],
        "extra_examples": sorted(extra)[:5],
        "passed": n_duplicated == 0 and len(missing) == 0 and len(extra) == 0,
    }


def check_labels_match_metadata(pred_df: pd.DataFrame, meta_split: pd.DataFrame) -> dict:
    merged = pred_df[["audio_id", "emotion_4class"]].merge(
        meta_split, on="audio_id", how="inner", suffixes=("_pred", "_meta")
    )
    mismatch_mask = merged["emotion_4class_pred"] != merged["emotion_4class_meta"]
    return {
        "n_compared": int(len(merged)),
        "n_mismatch": int(mismatch_mask.sum()),
        "mismatch_audio_ids": merged.loc[mismatch_mask, "audio_id"].tolist()[:10],
        "passed": bool(mismatch_mask.sum() == 0),
    }


def independent_infer_rule(tok_f0: np.ndarray, tok_energy: np.ndarray, tok_rate: np.ndarray, tok_pause: np.ndarray) -> np.ndarray:
    """Viết lại ĐỘC LẬP luật v1 (knowledge/rules/emotion.yaml), KHÔNG gọi
    src.reasoning.infer: AROUSAL=HIGH nếu >=2/3 trong {F0,ENERGY,RATE}=1;
    (HIGH,SHORT)->ANGER, (HIGH,LONG)->HAPPY, (LOW,LONG)->SAD, (LOW,SHORT)->NEUTRAL."""
    arousal_high = (tok_f0.astype(int) + tok_energy.astype(int) + tok_rate.astype(int)) >= 2
    pause_long = tok_pause.astype(int) == 1

    labels = np.empty(len(tok_f0), dtype=object)
    labels[arousal_high & ~pause_long] = "ANGER"
    labels[arousal_high & pause_long] = "HAPPY"
    labels[~arousal_high & pause_long] = "SAD"
    labels[~arousal_high & ~pause_long] = "NEUTRAL"
    return labels


def check_rule_v1_independent(pred_df: pd.DataFrame) -> dict:
    recomputed = independent_infer_rule(
        pred_df["tok_F0"].to_numpy(),
        pred_df["tok_ENERGY"].to_numpy(),
        pred_df["tok_RATE"].to_numpy(),
        pred_df["tok_PAUSE"].to_numpy(),
    )
    actual = pred_df["pred_infer"].to_numpy(dtype=object)
    mismatch_mask = recomputed != actual
    return {
        "n_total": int(len(pred_df)),
        "n_mismatch": int(mismatch_mask.sum()),
        "mismatch_audio_ids": pred_df.loc[mismatch_mask, "audio_id"].tolist()[:10],
        "passed": bool(mismatch_mask.sum() == 0),
    }


RULE_V2_VARIANTS = ("r2a", "r2a_prime", "r2b_on_a", "r2b_on_a_prime", "r2c_on_b_a_prime", "r2c_on_b_a")


def independent_rule_v2_label(
    variant: str, f0: np.ndarray, energy: np.ndarray, rate: np.ndarray, pause: np.ndarray, energy_top3: np.ndarray
) -> np.ndarray:
    """Viết lại ĐỘC LẬP (không gọi reasoning.infer, không đọc knowledge/v2/*.yaml)
    1 trong 6 bộ luật nấc 1 (docs/decisions.md:548-553), vector hoá bằng numpy.
    k = số token cao trong {F0,ENERGY,RATE} (không tính PAUSE)."""
    k = f0.astype(int) + energy.astype(int) + rate.astype(int)
    pause_long = pause.astype(int) == 1
    top3 = energy_top3.astype(int) == 1

    labels = np.empty(len(f0), dtype=object)

    if variant == "r2a":
        labels[k == 3] = "ANGER"
        labels[k == 0] = "SAD"
        labels[(k == 1) | (k == 2)] = "NEUTRAL"
    elif variant == "r2a_prime":
        labels[k >= 2] = "ANGER"
        labels[k == 0] = "SAD"
        labels[k == 1] = "NEUTRAL"
    elif variant == "r2b_on_a":
        labels[(k == 3) & top3] = "ANGER"
        labels[(k == 3) & ~top3] = "HAPPY"
        labels[k == 0] = "SAD"
        labels[(k == 1) | (k == 2)] = "NEUTRAL"
    elif variant == "r2b_on_a_prime":
        labels[(k >= 2) & top3] = "ANGER"
        labels[(k >= 2) & ~top3] = "HAPPY"
        labels[k == 0] = "SAD"
        labels[k == 1] = "NEUTRAL"
    elif variant == "r2c_on_b_a_prime":
        labels[(k >= 2) & top3] = "ANGER"
        labels[(k >= 2) & ~top3] = "HAPPY"
        labels[(k == 0) & pause_long] = "SAD"
        labels[(k == 0) & ~pause_long] = "NEUTRAL"
        labels[k == 1] = "NEUTRAL"
    elif variant == "r2c_on_b_a":
        labels[(k == 3) & top3] = "ANGER"
        labels[(k == 3) & ~top3] = "HAPPY"
        labels[(k == 0) & pause_long] = "SAD"
        labels[(k == 0) & ~pause_long] = "NEUTRAL"
        labels[(k == 1) | (k == 2)] = "NEUTRAL"
    else:
        raise ValueError(f"Bộ luật không nhận diện được: {variant!r} (phải thuộc {RULE_V2_VARIANTS})")

    return labels


def check_rule_v2_independent(pred_df: pd.DataFrame, variant: str) -> dict:
    if "energy_top_tertile" not in pred_df.columns:
        raise ValueError(
            f"predictions thiếu cột 'energy_top_tertile' — cần để kiểm độc lập bộ luật nấc 1 {variant!r}."
        )
    recomputed = independent_rule_v2_label(
        variant,
        pred_df["tok_F0"].to_numpy(),
        pred_df["tok_ENERGY"].to_numpy(),
        pred_df["tok_RATE"].to_numpy(),
        pred_df["tok_PAUSE"].to_numpy(),
        pred_df["energy_top_tertile"].to_numpy(),
    )
    actual = pred_df["pred_infer"].to_numpy(dtype=object)
    mismatch_mask = recomputed != actual
    return {
        "rule_set": variant,
        "n_total": int(len(pred_df)),
        "n_mismatch": int(mismatch_mask.sum()),
        "mismatch_audio_ids": pred_df.loc[mismatch_mask, "audio_id"].tolist()[:10],
        "passed": bool(mismatch_mask.sum() == 0),
    }


def check_no_nan_predictions(pred_df: pd.DataFrame) -> dict:
    """pred_C16/pred_C4 luôn có fallback đủ 16/4 ô (c16_mapping_with_fallback/
    c4_mapping_with_fallback) nên KHÔNG BAO GIỜ hợp lệ là NaN — khác pred_infer
    (no_match hợp lệ). NaN ở C16/C4 là dấu hiệu lỗi, không phải kết quả bình thường."""
    n_nan_c16 = int(pred_df["pred_C16"].isna().sum())
    n_nan_c4 = int(pred_df["pred_C4"].isna().sum())
    return {
        "n_total": int(len(pred_df)),
        "n_nan_pred_C16": n_nan_c16,
        "n_nan_pred_C4": n_nan_c4,
        "nan_audio_ids_C16": pred_df.loc[pred_df["pred_C16"].isna(), "audio_id"].tolist()[:10],
        "nan_audio_ids_C4": pred_df.loc[pred_df["pred_C4"].isna(), "audio_id"].tolist()[:10],
        "passed": bool(n_nan_c16 == 0 and n_nan_c4 == 0),
    }


def independent_ua_recall(y_true: np.ndarray, y_pred: np.ndarray, class_order=CLASS_ORDER) -> Tuple[float, Dict[str, float]]:
    """Tính lại UA/recall ĐỘC LẬP (không gọi evaluation.decomposition.ua_score
    / recall_per_class) — recall = số dự đoán đúng / số thật của lớp; UA =
    trung bình recall các lớp có mặt trong y_true."""
    recalls: Dict[str, float] = {}
    for cls in class_order:
        mask = y_true == cls
        n = int(mask.sum())
        if n == 0:
            recalls[cls] = float("nan")
            continue
        correct = int((y_pred[mask] == cls).sum())
        recalls[cls] = correct / n
    values = [v for v in recalls.values() if not np.isnan(v)]
    ua = float(np.mean(values)) if values else float("nan")
    return ua, recalls


def check_decomposition_metrics(
    pred_df: pd.DataFrame, saved_ua: dict, saved_recall: dict, tol: float = METRIC_TOLERANCE
) -> dict:
    y_true = pred_df["emotion_4class"].to_numpy(dtype=object)
    report = {}
    all_passed = True
    for col, name in [("pred_C16", "C16"), ("pred_C4", "C4"), ("pred_infer", "infer")]:
        y_pred = pred_df[col].to_numpy(dtype=object)
        ua, recall = independent_ua_recall(y_true, y_pred)
        ua_diff = abs(ua - saved_ua[name])
        recall_diffs = {
            cls: (abs(recall[cls] - saved_recall[name][cls]) if not (np.isnan(recall[cls]) and np.isnan(saved_recall[name][cls])) else 0.0)
            for cls in CLASS_ORDER
        }
        passed = ua_diff <= tol and all(d <= tol for d in recall_diffs.values())
        all_passed = all_passed and passed
        report[name] = {
            "ua_recomputed": ua,
            "ua_saved": saved_ua[name],
            "ua_abs_diff": ua_diff,
            "recall_recomputed": recall,
            "recall_saved": saved_recall[name],
            "recall_abs_diff": recall_diffs,
            "passed": passed,
        }
    report["passed"] = all_passed
    return report


def verify_run(run_dir: Path, metadata_path: Path, rule_set: str = "v1", result_file: str = "rule_v2_n0.json") -> dict:
    with (run_dir / result_file).open(encoding="utf-8") as f:
        run_json = json.load(f)
    decomposition_b0 = run_json["decomposition_b0"]

    result = {"run_dir": str(run_dir), "b0_chosen": run_json["b0_chosen"], "rule_set_checked": rule_set}
    for split in ("train", "val"):
        pred_df = pd.read_csv(run_dir / f"predictions_{split}.csv")
        meta_split = load_metadata_split(metadata_path, split)

        ids_check = check_utterance_ids(pred_df, meta_split)
        labels_check = check_labels_match_metadata(pred_df, meta_split)
        rule_check = (
            check_rule_v1_independent(pred_df)
            if rule_set == "v1"
            else check_rule_v2_independent(pred_df, rule_set)
        )
        metrics_check = check_decomposition_metrics(
            pred_df,
            decomposition_b0[f"ua_{split}"],
            decomposition_b0[f"recall_{split}"],
        )
        nan_check = check_no_nan_predictions(pred_df)

        result[split] = {
            "a_utterance_ids": ids_check,
            "b_labels_match_metadata": labels_check,
            "c_rule_independent": rule_check,
            "d_ua_recall_recomputed": metrics_check,
            "e_no_nan_c16_c4": nan_check,
        }

    result["overall_passed"] = all(
        result[split][key]["passed"]
        for split in ("train", "val")
        for key in ("a_utterance_ids", "b_labels_match_metadata", "c_rule_independent", "d_ua_recall_recomputed", "e_no_nan_c16_c4")
    )
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--metadata", default="data/iemocap/metadata.csv")
    parser.add_argument(
        "--rule-set",
        default="v1",
        choices=["v1", *RULE_V2_VARIANTS],
        help="Bộ luật để kiểm độc lập ở mục (c) — 'v1' (mặc định, nấc 0) hoặc 1 trong 6 bộ nấc 1.",
    )
    parser.add_argument(
        "--result-file",
        default="rule_v2_n0.json",
        help="Tên file JSON kết quả trong run-dir (mặc định 'rule_v2_n0.json'; dùng 'rule_v2_n1.json' cho run nấc 1).",
    )
    args = parser.parse_args()

    run_dir = (REPO_ROOT / args.run_dir) if not Path(args.run_dir).is_absolute() else Path(args.run_dir)
    metadata_path = (REPO_ROOT / args.metadata) if not Path(args.metadata).is_absolute() else Path(args.metadata)

    result = verify_run(run_dir, metadata_path, rule_set=args.rule_set, result_file=args.result_file)

    for split in ("train", "val"):
        print(f"\n=== {split.upper()} ===")
        for key, label in [
            ("a_utterance_ids", "(a) utterance_id"),
            ("b_labels_match_metadata", "(b) nhãn khớp metadata"),
            ("c_rule_independent", f"(c) luật [{args.rule_set}] độc lập vs infer()"),
            ("e_no_nan_c16_c4", "(e) pred_C16/pred_C4 không NaN"),
        ]:
            check = result[split][key]
            print(f"{label}: {'ĐẠT' if check['passed'] else 'LỆCH'}")
            print(json.dumps(check, ensure_ascii=False, indent=2))
        print("(d) UA/recall tính lại:")
        d = result[split]["d_ua_recall_recomputed"]
        print(f"Tổng: {'ĐẠT' if d['passed'] else 'LỆCH'}")
        print(json.dumps(d, ensure_ascii=False, indent=2))

    print(f"\n=== KẾT LUẬN: {'ĐẠT' if result['overall_passed'] else 'LỆCH — RUN KHÔNG HỢP LỆ'} ===")

    out_path = run_dir / "verify_decomposition_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")

    if not result["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
