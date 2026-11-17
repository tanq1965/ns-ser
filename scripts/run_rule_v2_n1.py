"""Luật v2 'làm mịn' — Nấc 1 (docs/decisions.md entry "2026-11-17 — Luật v2
'làm mịn': nấc 0 (nền) và nấc 1 (luật nhiều mức)", dòng 548-559).

Chạy trên TOKEN B0 (F0/ENERGY theo người nói, RATE Sylber, PAUSE_f2) của
run_20261117T170246Z (nấc 0, đã kiểm độc lập ĐẠT — Bước 3).

Bước 1 (mục đích file này lúc này): KIỂM TAY — tính UA của 6 bộ luật trên
TOÀN BỘ train (ngưỡng ENERGY_TOP_TERTILE tính trên toàn train, per_speaker vì
B0 đã chọn per_speaker; in-sample, không fold) — so với số đối chiếu đã cho
(dung sai 1e-4). KHÔNG sửa docs/decisions*.md, knowledge/rules/emotion.yaml
(v1), src/evaluation/x_rule.py, decomposition.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # de import run_rule_v2_n0 (cung thu muc scripts/)

from evaluation.decomposition import ua_score  # noqa: E402
from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

from run_rule_v2_n0 import TertileSplitError, tertile_labels_per_speaker  # noqa: E402

N0_RUN_DIR = REPO_ROOT / "experiments" / "runs" / "run_20261117T170246Z"
V2_VARIANTS = ["r2a", "r2a_prime", "r2b_on_a", "r2b_on_a_prime", "r2c_on_b_a_prime", "r2c_on_b_a"]

# R2-A/A' ko co so doi chieu rieng cho A khi B/C da xay tren no trong bang
# kiem tay — gan dung ten bien trong entry: R2-B(A') va R2-B(A), R2-C (tren B, A').
REFERENCE_UA_TRAIN_INSAMPLE = {
    "R1": 0.3417,
    "r2a": 0.3352,
    "r2a_prime": 0.3779,
    "r2b_on_a_prime": 0.4005,
    "r2b_on_a": 0.3457,
    "r2c_on_b_a_prime": 0.3700,
    # r2c_on_b_a: khong co gia tri doi chieu (bo sung cua nguoi dung) — chi bao so.
}
TOLERANCE = 1e-4


def load_b0_train_with_energy() -> pd.DataFrame:
    """Đọc predictions_train.csv (token B0: tok_F0/ENERGY/RATE/PAUSE, đã kiểm
    độc lập ở Bước 3) + f0_mean/energy_mean/speaker_id từ features_train_sylber.csv
    (f0_mean/energy_mean cần cho Bước 2a — refit ngưỡng theo người nói mỗi fold
    qua per_speaker_thresholds/global_median_thresholds, các hàm đó đọc đúng tên
    cột f0_mean/energy_mean theo DIMENSION_TO_RAW_COL của x_rule.py)."""
    pred = pd.read_csv(N0_RUN_DIR / "predictions_train.csv")
    feat = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "features_train_sylber.csv")
    merged = pred[
        ["audio_id", "dialog_id", "emotion_4class", "tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]
    ].merge(feat[["audio_id", "speaker_id", "f0_mean", "energy_mean"]], on="audio_id", how="left")
    if len(merged) != len(pred):
        raise ValueError("merge voi features_train_sylber.csv doi so dong")
    if merged[["speaker_id", "f0_mean", "energy_mean"]].isna().any().any():
        raise ValueError("thieu speaker_id/f0_mean/energy_mean sau khi ghep")
    return merged


def add_energy_top_tertile(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột energy_top_tertile (bool) — tertile per_speaker trên TOÀN BỘ
    df đưa vào (không lọc theo nhóm k nào). Raise TertileSplitError nếu có
    speaker không chia được đúng 3 nhóm (không lặng lẽ gộp — theo đúng quy
    tắc đã dùng ở nấc 0)."""
    tertile = tertile_labels_per_speaker(df)
    out = df.copy()
    out["energy_top_tertile"] = (tertile == "HIGH").to_numpy()
    return out


def build_concept_rows(df: pd.DataFrame, include_energy_top3: bool) -> List[ConceptPrediction]:
    """include_energy_top3=False cho R1 — ontology v1 (knowledge/ontology.yaml)
    không khai báo ENERGY_TOP_TERTILE/ENERGY_LOWER_TERTILES; truyền fact
    không phải node của kg làm reasoning.py:66 (`kg.nodes[f]`) ném KeyError."""
    rows = []
    for row in df.itertuples():
        names = [
            "F0_HIGH" if row.tok_F0 else "F0_LOW",
            "ENERGY_HIGH" if row.tok_ENERGY else "ENERGY_LOW",
            "RATE_FAST" if row.tok_RATE else "RATE_SLOW",
            "PAUSE_LONG" if row.tok_PAUSE else "PAUSE_SHORT",
        ]
        if include_energy_top3:
            names.append("ENERGY_TOP_TERTILE" if row.energy_top_tertile else "ENERGY_LOWER_TERTILES")
        rows.append(ConceptPrediction(audio_id=row.audio_id, concepts=[ConceptToken(n, 1.0) for n in names]))
    return rows


def run_infer_for_kg(concept_rows: List[ConceptPrediction], kg) -> pd.Series:
    preds = [infer(c, kg).emotion for c in concept_rows]
    return pd.Series(preds, index=range(len(concept_rows)))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    df = load_b0_train_with_energy()
    print(f"Số câu train (B0, in-sample): {len(df)}")

    try:
        df = add_energy_top_tertile(df)
    except TertileSplitError as exc:
        print(f"\n[DỪNG] {exc}")
        sys.exit(1)

    print(f"Tỉ lệ ENERGY_TOP_TERTILE (toàn train, per_speaker): {df['energy_top_tertile'].mean():.4f}")

    concept_rows_r1 = build_concept_rows(df, include_energy_top3=False)
    concept_rows_v2 = build_concept_rows(df, include_energy_top3=True)
    labels = df["emotion_4class"]

    kgs = {"R1": (load_kg(str(REPO_ROOT / "knowledge")), concept_rows_r1)}
    for v in V2_VARIANTS:
        kgs[v] = (load_kg(str(REPO_ROOT / "knowledge" / "v2" / v)), concept_rows_v2)

    ua_results: Dict[str, float] = {}
    for name, (kg, concept_rows) in kgs.items():
        preds = run_infer_for_kg(concept_rows, kg)
        preds.index = df.index
        ua = ua_score(labels, preds)
        ua_results[name] = ua

    print("\n=== UA (toàn train, in-sample) ===")
    all_match = True
    for name, ua in ua_results.items():
        ref = REFERENCE_UA_TRAIN_INSAMPLE.get(name)
        if ref is None:
            print(f"{name}: UA={ua:.6f} (không có giá trị đối chiếu)")
            continue
        diff = abs(ua - ref)
        ok = diff <= TOLERANCE
        all_match = all_match and ok
        print(f"{name}: UA={ua:.6f}  đối chiếu={ref}  lệch={diff:.6f}  {'ĐẠT' if ok else 'LỆCH'}")

    if not all_match:
        print("\n[DỪNG] có bộ luật lệch > 1e-4 so với số đối chiếu — không tự sửa cho khớp.")
        sys.exit(1)

    print("\nTất cả bộ có đối chiếu đều ĐẠT (±1e-4).")


if __name__ == "__main__":
    main()
