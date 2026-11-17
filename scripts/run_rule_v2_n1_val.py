"""Luật v2 'làm mịn' — Nấc 1, Bước 2b: đánh giá val MỘT LẦN cho bộ được chọn
(`r2b_on_a_prime`, Bước 2a) và R1 (docs/decisions.md:561-564). KHÔNG chạy bộ
luật nào khác trên val.

Token val: MỌI ngưỡng fit trên TOÀN train (trung vị F0/ENERGY theo người nói,
tertile ENERGY theo người nói, trung vị RATE, quy tắc PAUSE theo trung vị
train) — tái dùng đúng các hàm đã viết cho Bước 2a
(`build_f0_energy_tokens`, `compute_rate_pause_tokens_eval`,
`speaker_tertile_upper_cutoff`, `energy_top_tertile_from_cutoffs`), gọi 1 lần
với fit=TOÀN train, eval=val (không chia fold).

Quy ước cho tương thích scripts/verify_decomposition.py (không sửa file đó):
cột/khoá "C16" và "C4" trong JSON + predictions đều lưu CÙNG 1 giá trị — dự
đoán của "trần gán theo dữ liệu 8 ô k×PAUSE" (fit train, áp val) — vì nấc 1
không có 2 mức phân rã như nấc 0; "infer" là dự đoán thật của bộ luật đang
xét (R1 hoặc r2b_on_a_prime).
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.decomposition import (  # noqa: E402
    CLASS_ORDER,
    apply_mapping,
    fit_mapping,
    paired_bootstrap_ci,
    recall_per_class,
    ua_score,
)
from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

from run_rule_v2_n1 import build_concept_rows, run_infer_for_kg  # noqa: E402
from run_rule_v2_n1_fold_select import (  # noqa: E402
    build_f0_energy_tokens,
    compute_rate_pause_tokens_eval,
    energy_top_tertile_from_cutoffs,
    speaker_tertile_upper_cutoff,
)

N0_RUN_DIR = REPO_ROOT / "experiments" / "runs" / "run_20261117T170246Z"
CHOSEN_RULE_SET = "r2b_on_a_prime"
REPRO_R1_UA_VAL = 0.2893042200788317
REPRO_TOLERANCE = 1e-12


def git_commit_and_dirty(repo_root: Path) -> Tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def load_split(split: str) -> pd.DataFrame:
    pred = pd.read_csv(N0_RUN_DIR / f"predictions_{split}.csv")
    feat = pd.read_csv(REPO_ROOT / "data" / "iemocap" / f"features_{split}_sylber.csv")
    merged = pred[["audio_id", "dialog_id", "emotion_4class", "tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]].merge(
        feat[["audio_id", "speaker_id", "f0_mean", "energy_mean", "speaking_rate", "pause_ratio"]],
        on="audio_id",
        how="left",
    )
    if len(merged) != len(pred):
        raise ValueError(f"{split}: merge voi features_{split}_sylber.csv doi so dong")
    if merged.isna().any().any():
        raise ValueError(f"{split}: thieu gia tri sau khi ghep")
    return merged


def build_tokens(df_train: pd.DataFrame, df_val: pd.DataFrame):
    """Mọi ngưỡng fit trên TOÀN train (fit=df_train, eval=df_val), rồi áp
    train-fit đó NGƯỢC LẠI cho chính train (tự áp dụng, giống cách B0 của nấc
    0 đã làm) để có token train/val cùng 1 bộ ngưỡng duy nhất."""
    tok_f0_energy_val = build_f0_energy_tokens(df_train, df_val)
    tok_rate_val, tok_pause_val, rate_pause_info = compute_rate_pause_tokens_eval(df_train, df_val)

    cutoffs = speaker_tertile_upper_cutoff(df_train)
    top3_train = energy_top_tertile_from_cutoffs(df_train, cutoffs)
    top3_val = energy_top_tertile_from_cutoffs(df_val, cutoffs)

    # Tu kiem: token F0/ENERGY/RATE/PAUSE vua tinh lai cho VAL phai KHOP TUYET DOI
    # voi tok_* da co san trong predictions_val.csv (deu fit tren toan train).
    mismatch = {
        "tok_F0": int((tok_f0_energy_val["F0"].to_numpy() != df_val["tok_F0"].to_numpy()).sum()),
        "tok_ENERGY": int((tok_f0_energy_val["ENERGY"].to_numpy() != df_val["tok_ENERGY"].to_numpy()).sum()),
        "tok_RATE": int((tok_rate_val.to_numpy() != df_val["tok_RATE"].to_numpy()).sum()),
        "tok_PAUSE": int((tok_pause_val.to_numpy() != df_val["tok_PAUSE"].to_numpy()).sum()),
    }

    df_train2 = df_train.copy()
    df_train2["energy_top_tertile"] = top3_train.astype(int).to_numpy()
    # F0/ENERGY/RATE/PAUSE cua train giu nguyen (da fit-tren-chinh-no tu nac 0, B0)

    df_val2 = df_val.copy()
    df_val2["tok_F0"] = tok_f0_energy_val["F0"].to_numpy()
    df_val2["tok_ENERGY"] = tok_f0_energy_val["ENERGY"].to_numpy()
    df_val2["tok_RATE"] = tok_rate_val.to_numpy()
    df_val2["tok_PAUSE"] = tok_pause_val.to_numpy()
    df_val2["energy_top_tertile"] = top3_val.astype(int).to_numpy()

    return df_train2, df_val2, rate_pause_info, mismatch


def infer_series(df: pd.DataFrame, kg, include_energy_top3: bool) -> pd.Series:
    rows = build_concept_rows(df, include_energy_top3=include_energy_top3)
    preds = run_infer_for_kg(rows, kg)
    preds.index = df.index
    return preds


def trace_samples(df_val: pd.DataFrame, kg, include_energy_top3: bool, n_per_class: int = 1) -> dict:
    samples = {}
    for cls in CLASS_ORDER:
        rows_cls = df_val[df_val["emotion_4class"] == cls]
        found = None
        for row in rows_cls.itertuples():
            names = [
                "F0_HIGH" if row.tok_F0 else "F0_LOW",
                "ENERGY_HIGH" if row.tok_ENERGY else "ENERGY_LOW",
                "RATE_FAST" if row.tok_RATE else "RATE_SLOW",
                "PAUSE_LONG" if row.tok_PAUSE else "PAUSE_SHORT",
            ]
            if include_energy_top3:
                names.append("ENERGY_TOP_TERTILE" if row.energy_top_tertile else "ENERGY_LOWER_TERTILES")
            pred = infer(ConceptPrediction(audio_id=row.audio_id, concepts=[ConceptToken(n, 1.0) for n in names]), kg)
            if pred.emotion == cls:
                found = {
                    "audio_id": row.audio_id,
                    "true_label": cls,
                    "predicted": pred.emotion,
                    "trace": [
                        {"rule_id": s.rule_id, "premise": s.premise, "conclusion": s.conclusion, "explanation": s.explanation}
                        for s in pred.trace
                    ],
                }
                break
        samples[cls] = found
    return samples


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    df_train_raw = load_split("train")
    df_val_raw = load_split("val")
    print(f"Số câu train: {len(df_train_raw)}, val: {len(df_val_raw)}")

    df_train, df_val, rate_pause_info, mismatch = build_tokens(df_train_raw, df_val_raw)
    print(f"\nRATE/PAUSE fit trên toàn train: {rate_pause_info}")
    print(f"Tự kiểm token val tái lập so với predictions_val.csv (B0): mismatch = {mismatch}")
    if any(v > 0 for v in mismatch.values()):
        print("\n[DỪNG] token val tính lại không khớp predictions_val.csv (B0).")
        sys.exit(1)

    kg_r1 = load_kg(str(REPO_ROOT / "knowledge"))
    kg_chosen = load_kg(str(REPO_ROOT / "knowledge" / "v2" / CHOSEN_RULE_SET))

    pred_infer_r1_train = infer_series(df_train, kg_r1, include_energy_top3=False)
    pred_infer_r1_val = infer_series(df_val, kg_r1, include_energy_top3=False)
    pred_infer_chosen_train = infer_series(df_train, kg_chosen, include_energy_top3=True)
    pred_infer_chosen_val = infer_series(df_val, kg_chosen, include_energy_top3=True)

    ua_r1_val = ua_score(df_val["emotion_4class"], pred_infer_r1_val)
    repro_diff = abs(ua_r1_val - REPRO_R1_UA_VAL)
    print(f"\n=== Kiểm tái lập UA val R1 ===")
    print(f"Tính lại: {ua_r1_val}  |  đối chiếu: {REPRO_R1_UA_VAL}  |  lệch: {repro_diff}")
    if repro_diff > REPRO_TOLERANCE:
        print("\n[DỪNG] UA val R1 không tái lập đúng run_20261117T170246Z.")
        sys.exit(1)
    print("Tái lập khớp.")

    # --- tran gan theo du lieu 8 o k x PAUSE (fit train, danh gia val) ---
    def k_pause_cell(df: pd.DataFrame) -> pd.Series:
        k = df["tok_F0"].astype(int) + df["tok_ENERGY"].astype(int) + df["tok_RATE"].astype(int)
        return pd.Series(list(zip(k, df["tok_PAUSE"].astype(int))), index=df.index)

    cells_train = k_pause_cell(df_train)
    cells_val = k_pause_cell(df_val)
    ceiling_map = fit_mapping(cells_train, df_train["emotion_4class"], CLASS_ORDER)
    pred_ceiling_train = apply_mapping(cells_train, ceiling_map)
    pred_ceiling_val = apply_mapping(cells_val, ceiling_map)
    n_cells_fit = len(ceiling_map)
    n_nan_ceiling_val = int(pred_ceiling_val.isna().sum())
    if n_nan_ceiling_val > 0:
        print(f"\nCẢNH BÁO: {n_nan_ceiling_val} câu val rơi vào ô k×PAUSE không có trong train (không có fallback).")

    ua_ceiling_train = ua_score(df_train["emotion_4class"], pred_ceiling_train)
    ua_ceiling_val = ua_score(df_val["emotion_4class"], pred_ceiling_val)
    ua_chosen_infer_val = ua_score(df_val["emotion_4class"], pred_infer_chosen_val)
    gap_ceiling_to_infer = ua_ceiling_val - ua_chosen_infer_val

    print(f"\n=== Trần gán 8 ô k×PAUSE (fit train, n_cells={n_cells_fit}/8) ===")
    print(f"UA val trần = {ua_ceiling_val}")
    print(f"UA val infer({CHOSEN_RULE_SET}) = {ua_chosen_infer_val}")
    print(f"Khoảng cách (trần - infer) = {gap_ceiling_to_infer}")

    # --- UA, recall, confusion matrix cho R1 va bo duoc chon ---
    ua_r1_train = ua_score(df_train["emotion_4class"], pred_infer_r1_train)
    ua_chosen_train = ua_score(df_train["emotion_4class"], pred_infer_chosen_train)
    recall_r1_val = recall_per_class(df_val["emotion_4class"], pred_infer_r1_val)
    recall_chosen_val = recall_per_class(df_val["emotion_4class"], pred_infer_chosen_val)
    recall_r1_train = recall_per_class(df_train["emotion_4class"], pred_infer_r1_train)
    recall_chosen_train = recall_per_class(df_train["emotion_4class"], pred_infer_chosen_train)

    confusion_r1_val = pd.crosstab(df_val["emotion_4class"], pred_infer_r1_val, dropna=False)
    confusion_chosen_val = pd.crosstab(df_val["emotion_4class"], pred_infer_chosen_val, dropna=False)

    print(f"\n=== UA ===")
    print(f"R1: train={ua_r1_train}  val={ua_r1_val}")
    print(f"{CHOSEN_RULE_SET}: train={ua_chosen_train}  val={ua_chosen_infer_val}")
    print(f"\nRecall val R1: {recall_r1_val}")
    print(f"Recall val {CHOSEN_RULE_SET}: {recall_chosen_val}")
    print(f"\nConfusion matrix val R1:\n{confusion_r1_val}")
    print(f"\nConfusion matrix val {CHOSEN_RULE_SET}:\n{confusion_chosen_val}")

    # --- chenh UA (chosen - R1), CI bootstrap ghep cap theo dialog_id ---
    eval_df = df_val.copy()
    eval_df["_label"] = df_val["emotion_4class"]
    eval_df["_pred_chosen"] = pred_infer_chosen_val
    eval_df["_pred_r1"] = pred_infer_r1_val

    def _pair(d: pd.DataFrame):
        return ua_score(d["_label"], d["_pred_chosen"]), ua_score(d["_label"], d["_pred_r1"])

    delta_ci = paired_bootstrap_ci(_pair, eval_df, "dialog_id", n_boot=1000, seed=2026)
    print(f"\nChênh UA ({CHOSEN_RULE_SET} - R1) val: {delta_ci}")

    # --- trace mau tren val ---
    trace_r1 = trace_samples(df_val, kg_r1, include_energy_top3=False)
    trace_chosen = trace_samples(df_val, kg_chosen, include_energy_top3=True)
    print(f"\n=== Trace mẫu (R1) ===")
    print(json.dumps(trace_r1, ensure_ascii=False, indent=2))
    print(f"\n=== Trace mẫu ({CHOSEN_RULE_SET}) ===")
    print(json.dumps(trace_chosen, ensure_ascii=False, indent=2))

    # --- luu predictions + ket qua ---
    def build_pred_df(df, pred_infer_col, split_name) -> pd.DataFrame:
        k = df["tok_F0"].astype(int) + df["tok_ENERGY"].astype(int) + df["tok_RATE"].astype(int)
        return pd.DataFrame(
            {
                "audio_id": df["audio_id"].to_numpy(),
                "dialog_id": df["dialog_id"].to_numpy(),
                "split": split_name,
                "emotion_4class": df["emotion_4class"].to_numpy(),
                "tok_F0": df["tok_F0"].to_numpy(),
                "tok_ENERGY": df["tok_ENERGY"].to_numpy(),
                "tok_RATE": df["tok_RATE"].to_numpy(),
                "tok_PAUSE": df["tok_PAUSE"].to_numpy(),
                "energy_top_tertile": df["energy_top_tertile"].astype(int).to_numpy(),
                "k": k.to_numpy(),
                "pred_C16": (pred_ceiling_train if split_name == "train" else pred_ceiling_val).to_numpy(),
                "pred_C4": (pred_ceiling_train if split_name == "train" else pred_ceiling_val).to_numpy(),
                "pred_infer": pred_infer_col.to_numpy(),
            }
        )

    pred_train_df = build_pred_df(df_train, pred_infer_chosen_train, "train")
    pred_val_df = build_pred_df(df_val, pred_infer_chosen_val, "val")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "decisions_entry": "2026-11-17 Luật v2 làm mịn: nấc 1, Bước 2b (docs/decisions.md:561-564)",
        "chosen_rule_set": CHOSEN_RULE_SET,
        "note_c16_c4_convention": "pred_C16 va pred_C4 CUNG luu du doan tran 8 o k x PAUSE (fit train) — nac 1 khong co 2 muc phan ra nhu nac 0; de tuong thich verify_decomposition.py.",
        "rate_pause_info_fit_on_whole_train": rate_pause_info,
        "token_val_self_check_mismatch_vs_b0": mismatch,
        "reproducibility_check_r1_ua_val": {
            "recomputed": ua_r1_val,
            "reference": REPRO_R1_UA_VAL,
            "abs_diff": repro_diff,
            "passed": bool(repro_diff <= REPRO_TOLERANCE),
        },
        "ceiling_8cell_k_pause": {
            "n_cells_fit": n_cells_fit,
            "n_nan_val": n_nan_ceiling_val,
            "ua_train": ua_ceiling_train,
            "ua_val": ua_ceiling_val,
            "gap_to_chosen_infer_val": gap_ceiling_to_infer,
        },
        "ua_train": {"C16": ua_ceiling_train, "C4": ua_ceiling_train, "infer": ua_chosen_train},
        "ua_val": {"C16": ua_ceiling_val, "C4": ua_ceiling_val, "infer": ua_chosen_infer_val},
        "recall_train": {
            "C16": recall_per_class(df_train["emotion_4class"], pred_ceiling_train),
            "C4": recall_per_class(df_train["emotion_4class"], pred_ceiling_train),
            "infer": recall_chosen_train,
        },
        "recall_val": {
            "C16": recall_per_class(df_val["emotion_4class"], pred_ceiling_val),
            "C4": recall_per_class(df_val["emotion_4class"], pred_ceiling_val),
            "infer": recall_chosen_val,
        },
        "r1_ua_train": ua_r1_train,
        "r1_ua_val": ua_r1_val,
        "r1_recall_train": recall_r1_train,
        "r1_recall_val": recall_r1_val,
        "confusion_val_r1": {str(idx): row.to_dict() for idx, row in confusion_r1_val.iterrows()},
        "confusion_val_chosen": {str(idx): row.to_dict() for idx, row in confusion_chosen_val.iterrows()},
        "delta_chosen_minus_r1_val": delta_ci,
        "trace_samples_r1": trace_r1,
        "trace_samples_chosen": trace_chosen,
    }
    # luu them vao key "decomposition_b0" de verify_decomposition.py --rule-set doc duoc
    result["decomposition_b0"] = {
        "ua_train": result["ua_train"],
        "ua_val": result["ua_val"],
        "recall_train": result["recall_train"],
        "recall_val": result["recall_val"],
    }
    result["b0_chosen"] = CHOSEN_RULE_SET

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    run_dir = REPO_ROOT / "experiments" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    pred_train_df.to_csv(run_dir / "predictions_train.csv", index=False)
    pred_val_df.to_csv(run_dir / "predictions_val.csv", index=False)
    out_path = run_dir / "rule_v2_n1.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nĐã ghi {out_path}")
    print(f"Đã ghi {run_dir / 'predictions_train.csv'}")
    print(f"Đã ghi {run_dir / 'predictions_val.csv'}")
    print(f"\nRUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
