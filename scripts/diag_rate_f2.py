"""Chẩn đoán RATE f2 (chỉ mô tả) — docs/decisions.md entry "2026-11-10 — Chẩn
đoán RATE f2 (mô tả) và thứ tự ứng viên RATE", mục (1), commit 2193f01.

CHỈ ĐỌC dữ liệu đã có (train, tập giao N=3.490, tái dùng
scripts/run_gates_f2_rb.py:build_intersection_exclusion_table qua import,
không sửa). KHÔNG đo lại audio, KHÔNG đọc nhãn cảm xúc, KHÔNG dùng để chọn
hay đổi kết luận cổng.

Công thức suy đại số (đáp án p1_groundtruth_train_f2.csv không có cột
span/internal_sil/phonation_time tuyệt đối, chỉ có tốc độ và tỉ lệ):
    phonation_time_gt = n_syllables / syl_rate_artic
    span_gt           = phonation_time_gt / (1 - sil_ratio_internal_f2)
    internal_sil_gt   = span_gt - phonation_time_gt
Đã kiểm công thức này trên 5/6 câu kiểm tay ở bước trước (hàm
verify_formula_on_checked_sentences) trước khi tính ρ; lệch > 0,01s thì DỪNG.

Mẫu số "đo được" (artic_time, span_s, internal_sil_s) lấy từ
rate_pause_f2_train.csv (P-A, R-A) — đã xác nhận trùng tuyệt đối với cột cùng
tên trong rate_pause_f2_rb_train.csv trên dữ liệu đã có (R-B import P-A từ
R-A, không đo lại), nên không đọc lại từ file R-B.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # de import run_gates_f2/run_gates_f2_rb (scripts/)

from run_gates_f2 import N_BOOT, SEED, load_tables  # noqa: E402
from run_gates_f2_rb import build_intersection_exclusion_table  # noqa: E402

from evaluation.stats_utils import spearman_with_ci  # noqa: E402

DURATION_BINS = [(-float("inf"), 2.0, "<2s"), (2.0, 4.0, "2-4s"), (4.0, float("inf"), ">=4s")]

CHECKED_SENTENCES_SPAN_S = {
    "Ses02M_impro05_M000": 0.98,
    "Ses03F_impro06_M008": 0.56,
    "Ses04F_impro07_F079": 0.40,
    "Ses04M_script03_2_M025": 0.66,
    "Ses04M_script03_2_M048": 0.43,
}
SKIPPED_NAN_SENTENCE = "Ses01M_impro04_F023"
FORMULA_CHECK_TOLERANCE_S = 0.01


def git_commit_and_dirty(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def rho_ci(data: pd.DataFrame, col_a: str, col_b: str, dialog_col: str = "dialog_id") -> dict:
    return spearman_with_ci(data[col_a], data[col_b], cluster_ids=data[dialog_col], n_boot=N_BOOT, seed=SEED)


def verify_formula_on_checked_sentences(gt_full: pd.DataFrame) -> dict:
    """Kiểm công thức suy đại số trên 6 câu đã kiểm tay (SKIPPED_NAN_SENTENCE
    có f2_status='no_syllable', syl_rate_artic NaN -> bỏ qua). So span_gt suy
    ra với span_s đã báo ở bước trước. Lệch > FORMULA_CHECK_TOLERANCE_S thì DỪNG."""
    rows = []
    max_abs_diff = 0.0
    for audio_id, expected_span in CHECKED_SENTENCES_SPAN_S.items():
        row = gt_full.loc[gt_full["audio_id"] == audio_id].iloc[0]
        phonation_gt = float(row["n_syllables"]) / float(row["syl_rate_artic"])
        span_gt = phonation_gt / (1.0 - float(row["sil_ratio_internal_f2"]))
        diff = abs(span_gt - expected_span)
        max_abs_diff = max(max_abs_diff, diff)
        rows.append(
            {
                "audio_id": audio_id,
                "span_gt_derived": span_gt,
                "span_s_reported_previously": expected_span,
                "abs_diff": diff,
            }
        )
    return {
        "skipped_nan_sentence": SKIPPED_NAN_SENTENCE,
        "rows": rows,
        "max_abs_diff": max_abs_diff,
        "tolerance_s": FORMULA_CHECK_TOLERANCE_S,
        "passed": bool(max_abs_diff <= FORMULA_CHECK_TOLERANCE_S),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    gt_full = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "p1_groundtruth_train_f2.csv")

    print("=== Kiểm công thức suy đại số trên 6 câu đã kiểm tay (1 câu NaN bỏ qua) ===")
    formula_check = verify_formula_on_checked_sentences(gt_full)
    print(json.dumps(formula_check, ensure_ascii=False, indent=2))
    if not formula_check["passed"]:
        print(f"\n[DỪNG] lệch > {formula_check['tolerance_s']}s — không tính ρ.")
        sys.exit(1)
    print("Khớp — tiếp tục.")

    train_meta_full, merged = load_tables()

    rb = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_rb_train.csv")
    merged_with_rb = merged.merge(
        rb[["audio_id", "status", "nsyll", "rate_f2"]].rename(
            columns={"status": "status_rb", "nsyll": "nsyll_rb", "rate_f2": "rate_f2_rb"}
        ),
        on="audio_id",
        how="left",
    )
    assert len(merged_with_rb) == len(merged), "merge voi R-B doi so dong"

    kept, intersection_report = build_intersection_exclusion_table(merged_with_rb)
    print(f"\nN giao = {len(kept)}")
    if len(kept) != 3490:
        print(f"\n[DỪNG] N giao = {len(kept)} != kỳ vọng 3490.")
        sys.exit(1)

    duration = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "metadata.csv", usecols=["audio_id", "duration_wav"])
    kept = kept.merge(duration, on="audio_id", how="left")
    if kept["duration_wav"].isna().any():
        n_missing = int(kept["duration_wav"].isna().sum())
        print(f"\n[DỪNG] {n_missing} câu thiếu duration_wav trong metadata.csv.")
        sys.exit(1)

    # suy dap an (cong thuc dai so, xem docstring module)
    kept["phonation_time_gt"] = kept["n_syllables"] / kept["syl_rate_artic"]
    kept["span_gt"] = kept["phonation_time_gt"] / (1.0 - kept["sil_ratio_internal_f2"])
    kept["internal_sil_gt"] = kept["span_gt"] - kept["phonation_time_gt"]
    kept["artic_time_measured"] = kept["span_s"] - kept["internal_sil_s"]

    print("\n=== 1. Tử số: số âm tiết đo được (R-A, R-B) vs đáp án (n_syllables) ===")
    numerator = {
        "nsyll_ra_vs_n_syllables": rho_ci(kept, "nsyll", "n_syllables"),
        "nsyll_rb_vs_n_syllables": rho_ci(kept, "nsyll_rb", "n_syllables"),
    }
    print(json.dumps(numerator, ensure_ascii=False, indent=2))

    print("\n=== 2. Mẫu số: đo được (chung R-A/R-B, cùng P-A) vs đáp án suy ra ===")
    denominator = {
        "artic_time_measured_vs_phonation_time_gt": rho_ci(kept, "artic_time_measured", "phonation_time_gt"),
        "span_s_measured_vs_span_gt": rho_ci(kept, "span_s", "span_gt"),
        "internal_sil_s_measured_vs_internal_sil_gt": rho_ci(kept, "internal_sil_s", "internal_sil_gt"),
    }
    print(json.dumps(denominator, ensure_ascii=False, indent=2))

    print("\n=== 3. G1 theo bin thời lượng câu (duration_wav) ===")
    g1_by_duration = {}
    for lo, hi, label in DURATION_BINS:
        bin_mask = (kept["duration_wav"] >= lo) & (kept["duration_wav"] < hi)
        bin_df = kept[bin_mask]
        g1_by_duration[label] = {
            "n": int(len(bin_df)),
            "rate_ra_vs_syl_rate_artic": rho_ci(bin_df, "rate_f2", "syl_rate_artic"),
            "rate_rb_vs_syl_rate_artic": rho_ci(bin_df, "rate_f2_rb", "syl_rate_artic"),
            "rate_old_vs_syl_rate_artic": rho_ci(bin_df, "speaking_rate", "syl_rate_artic"),
        }
    print(json.dumps(g1_by_duration, ensure_ascii=False, indent=2))

    print("\n=== 4. Số câu đáp án có syl_rate_artic > 10 ===")
    n_high_rate = int((kept["syl_rate_artic"] > 10).sum())
    print(f"n = {n_high_rate} / {len(kept)}")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "n_boot": N_BOOT,
        "seed": SEED,
        "decisions_entry_commit": "2193f01",
        "formula_check_on_hand_verified_sentences": formula_check,
        "intersection_exclusion": intersection_report,
        "n": int(len(kept)),
        "formulas": {
            "phonation_time_gt": "n_syllables / syl_rate_artic",
            "span_gt": "phonation_time_gt / (1 - sil_ratio_internal_f2)",
            "internal_sil_gt": "span_gt - phonation_time_gt",
            "artic_time_measured": "span_s - internal_sil_s (rate_pause_f2_train.csv, R-A; xac nhan "
            "trung tuyet doi voi cot cung ten trong rate_pause_f2_rb_train.csv tren du lieu da co, "
            "khong doc lai tu file R-B)",
        },
        "numerator": numerator,
        "denominator": denominator,
        "g1_by_duration_bin": g1_by_duration,
        "n_syl_rate_artic_gt_10": n_high_rate,
        "note": "Chi mo ta, KHONG dung de doi ket luan cong, KHONG de xuat phuong an.",
    }

    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diag_rate_f2_train.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
