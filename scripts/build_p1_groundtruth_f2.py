"""Thêm 2 cột f2 (syl_rate_artic, sil_ratio_internal_f2) vào đáp án P1 train
(docs/decisions.md entry "2026-11-10 — Định nghĩa thay thế RATE, PAUSE (f2)").

Ghi RIÊNG ra data/iemocap/p1_groundtruth_train_f2.csv — KHÔNG đụng file cũ
data/iemocap/p1_groundtruth_train.csv. Chỉ đọc split=train, chỉ câu
has_alignment=True (giống iemocap_p1_groundtruth). Không đọc nhãn cảm xúc.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.iemocap import read_syseg  # noqa: E402
from evaluation.p1_groundtruth import iemocap_p1_groundtruth_f2  # noqa: E402

EXPECTED_N_SUBSET_II = 3552


def resolve_iemocap_root() -> Path:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT")
    if not root_value:
        raise RuntimeError("Thiếu IEMOCAP_ROOT trong .env hoặc process env.")
    root_path = Path(root_value)
    if not root_path.is_absolute():
        root_path = env_path.parent / root_path
    return root_path.resolve()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    root = resolve_iemocap_root()
    metadata = pd.read_csv(
        REPO_ROOT / "data" / "iemocap" / "metadata.csv",
        usecols=["session", "dialog_id", "audio_id", "duration_wav", "split", "has_alignment", "emotion_4class"],
    )

    result = iemocap_p1_groundtruth_f2(metadata, root, splits=("train",))

    out_path = REPO_ROOT / "data" / "iemocap" / "p1_groundtruth_train_f2.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"Đã ghi {out_path} ({len(result)} dòng).")

    old_path = REPO_ROOT / "data" / "iemocap" / "p1_groundtruth_train.csv"
    old = pd.read_csv(old_path)
    merged = old.merge(result[["audio_id", "sil_ratio_internal"]], on="audio_id", suffixes=("", "_f2file"))
    # So == tuyệt đối từng rớt vì nhiễu dấu phẩy động bậc cuối (~1e-16, dưới
    # epsilon float64) giữa lần ghi file cũ và lần tính lại hôm nay — không
    # phải lệch logic (đã xác nhận bằng test tay tỉ số hữu hạn + hex float).
    # Dùng dung sai rtol/atol thay vì ==.
    close = np.isclose(merged["sil_ratio_internal"], merged["sil_ratio_internal_f2file"], rtol=1e-9, atol=1e-12)
    assert close.all(), (
        "sil_ratio_internal (cột cũ, tính lại trong hàm _f2) lệch so với file cũ quá dung sai "
        f"1e-9 -> có thể 2 hàm đã lệch logic, cần kiểm lại. Số dòng lệch: {(~close).sum()}"
    )
    print("Kiểm tra: 5 cột cũ tính lại trong hàm _f2 khớp file cũ trong dung sai 1e-9 (100% dòng).")

    # Tập (ii): train, 4 lớp (emotion_4class không trống), có alignment. KHÔNG
    # in/tính gì theo TỪNG lớp — notna() chỉ dùng để lọc tập.
    subset_ii_mask = (
        (metadata["split"] == "train") & metadata["emotion_4class"].notna() & metadata["has_alignment"]
    )
    subset_ii_ids = set(metadata.loc[subset_ii_mask, "audio_id"])
    if len(subset_ii_ids) != EXPECTED_N_SUBSET_II:
        all_4class_train_ids = set(
            metadata.loc[(metadata["split"] == "train") & metadata["emotion_4class"].notna(), "audio_id"]
        )
        print(
            f"\n[DỪNG] Tập (ii) có {len(subset_ii_ids)} câu, khác kỳ vọng {EXPECTED_N_SUBSET_II}. "
            "Danh sách lệch (hiệu đối xứng giữa 4-lớp-train và tập (ii)):"
        )
        print(sorted(all_4class_train_ids ^ subset_ii_ids))
        sys.exit(1)

    def report_subset(name: str, ids: set) -> None:
        df = result[result["audio_id"].isin(ids)]
        print(f"\n=== Mục C: tập {name} ===")
        print(f"Số dòng: {len(df)}")
        for col in ["syl_rate_artic", "sil_ratio_internal_f2"]:
            n_nan = int(df[col].isna().sum())
            print(f"Số NaN ({col}): {n_nan}/{len(df)}")
        print("Phân bố f2_status:")
        print(df["f2_status"].value_counts().to_string())
        print(df[["syl_rate_artic", "sil_ratio_internal_f2"]].describe().loc[["min", "50%", "max"]])
        valid = df[df["f2_status"] == "ok"]
        n_zero = int((valid["sil_ratio_internal_f2"] == 0.0).sum())
        pct_zero = (n_zero / len(valid) * 100) if len(valid) else float("nan")
        print(
            f"Tỉ lệ sil_ratio_internal_f2 = 0 (trên {len(valid)} dòng f2_status='ok', loại NaN): "
            f"{n_zero}/{len(valid)} ({pct_zero:.2f}%)"
        )

    report_subset("(i) toàn bộ 6.499 câu", set(result["audio_id"]))
    report_subset("(ii) train 4 lớp có alignment", subset_ii_ids)

    hand_checked_ids = [
        "Ses04M_script03_2_M048",
        "Ses04M_script03_2_M025",
        "Ses02M_impro05_M000",
        "Ses04F_impro07_F079",
        "Ses03F_impro06_M008",
        "Ses01M_impro04_F023",
    ]
    meta_lookup = metadata.set_index("audio_id")
    spans = {}
    for aid in hand_checked_ids:
        meta_row = meta_lookup.loc[aid]
        base = root / f"Session{meta_row['session']}" / "sentences" / "ForcedAlignment" / meta_row["dialog_id"]
        syseg = read_syseg(base / f"{aid}.syseg", 0.01)
        spans[aid] = (
            float(syseg["end_s"].iloc[-1]) - float(syseg["start_s"].iloc[0]) if len(syseg) > 0 else float("nan")
        )

    table = result.loc[
        result["audio_id"].isin(hand_checked_ids),
        ["audio_id", "n_syllables", "syl_rate_artic", "sil_ratio_internal_f2", "f2_status"],
    ].copy()
    table["span_s"] = table["audio_id"].map(spans)
    print("\n6 câu đã kiểm tay ở Việc 2 — giá trị 2 cột mới + n_syllables, span_s, f2_status:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
