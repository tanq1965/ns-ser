"""Luật v2 'làm mịn' — Nấc 1, Bước 2a: chọn bộ luật bằng 5 fold trên TRAIN
(docs/decisions.md:556-559). KHÔNG đụng val.

Trong mỗi fold: MỌI ngưỡng chỉ tính trên phần fit — F0/ENERGY theo người nói,
tertile ENERGY theo người nói (tái dùng per_speaker_thresholds/
tokens_from_speaker_thresholds/global_median_thresholds/make_folds từ
src/evaluation/x_rule.py qua import, không sửa), VÀ CẢ trung vị toàn cục RATE
(speaking_rate) + quyết định quy tắc PAUSE (dự phòng ">0" nếu trung vị fit = 0,
ngược lại ">= trung vị") — không dùng tok_RATE/tok_PAUSE có sẵn trong
predictions_train.csv/features_train_sylber.csv cho vòng fold (những cột đó
fit trên TOÀN train, không phải trên fit của từng fold). Metric = UA của
infer() trên phần eval.

Quy tắc chọn (docs/decisions.md:556-559):
1. R2-A vs R2-A': chọn bản thắng >=4/5 fold; không ai thắng -> R2-A.
2. Chuỗi R1 < R2-A(') < R2-B < R2-C: mỗi bước chỉ thay bộ liền trước khi
   thắng >=4/5 fold; dừng ở bộ đầu tiên không được thay.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.decomposition import ua_score  # noqa: E402
from evaluation.x_rule import (  # noqa: E402
    DIMENSION_TO_RAW_COL,
    X_ACTIVATED_DIMENSIONS,
    global_median_thresholds,
    make_folds,
    per_speaker_thresholds,
    tokens_from_speaker_thresholds,
    tokens_ge_threshold,
)
from knowledge.kg import load_kg  # noqa: E402

from run_rule_v2_n0 import TertileSplitError  # noqa: E402
from run_rule_v2_n1 import V2_VARIANTS, build_concept_rows, run_infer_for_kg  # noqa: E402

N_FOLDS = 5
X_RULE_SEED = 2026  # khong co hang so module o x_rule.py — gia tri mac dinh cua make_folds (x_rule.py:88)
WIN_THRESHOLD = 4
ALL_VARIANTS = ["R1", "r2a", "r2a_prime", "r2b_on_a", "r2b_on_a_prime", "r2c_on_b_a", "r2c_on_b_a_prime"]


def git_commit_and_dirty(repo_root: Path) -> Tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def load_train_raw_for_fold_cv() -> pd.DataFrame:
    """Đọc trực tiếp features_train_sylber.csv — audio_id, dialog_id,
    speaker_id, emotion_4class, f0_mean, energy_mean (cho F0/ENERGY theo người
    nói + tertile), speaking_rate, pause_ratio (giá trị THÔ của RATE Sylber/
    PAUSE_f2 — để tự tính ngưỡng RATE/PAUSE riêng trên phần fit mỗi fold,
    KHÔNG dùng tok_RATE/tok_PAUSE đã fit trên toàn train)."""
    feat = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "features_train_sylber.csv")
    cols = ["audio_id", "dialog_id", "speaker_id", "emotion_4class", "f0_mean", "energy_mean", "speaking_rate", "pause_ratio"]
    df = feat[cols].copy()
    if df.isna().any().any():
        raise ValueError("features_train_sylber.csv có giá trị thiếu ở cột cần dùng cho fold CV.")
    return df


def compute_rate_pause_tokens_eval(df_fit: pd.DataFrame, df_eval: pd.DataFrame) -> Tuple[pd.Series, pd.Series, dict]:
    """RATE: ngưỡng toàn cục = trung vị speaking_rate trên FIT, token eval =
    tokens_ge_threshold (>=, như v1/nấc 0). PAUSE: nếu trung vị pause_ratio
    trên FIT = 0 -> quy tắc dự phòng '>0'; ngược lại '>= trung vị fit' — áp
    đúng quy tắc đó cho eval."""
    rate_threshold = float(df_fit["speaking_rate"].median())
    tok_rate_eval = tokens_ge_threshold(df_eval["speaking_rate"], rate_threshold)

    pause_median_fit = float(df_fit["pause_ratio"].median())
    if pause_median_fit == 0.0:
        pause_rule = ">0 (du phong, trung vi fit = 0)"
        tok_pause_eval = (df_eval["pause_ratio"] > 0.0).astype(int)
    else:
        pause_rule = f">= trung vi fit ({pause_median_fit})"
        tok_pause_eval = tokens_ge_threshold(df_eval["pause_ratio"], pause_median_fit)

    info = {"rate_threshold_fit": rate_threshold, "pause_median_fit": pause_median_fit, "pause_rule": pause_rule}
    return tok_rate_eval, tok_pause_eval, info


def speaker_tertile_upper_cutoff(df_fit: pd.DataFrame, energy_col: str = "energy_mean", speaker_col: str = "speaker_id") -> Dict[str, float]:
    """Ngưỡng 2/3 (ranh trên của tertile cao nhất) riêng từng speaker, tính
    CHỈ trên df_fit. Raise TertileSplitError nếu 1 speaker không chia được
    (q1==q2) — không lặng lẽ bỏ qua, cùng tinh thần nấc 0."""
    out: Dict[str, float] = {}
    for speaker, group in df_fit.groupby(speaker_col):
        q1 = group[energy_col].quantile(1 / 3)
        q2 = group[energy_col].quantile(2 / 3)
        if q1 == q2:
            raise TertileSplitError(f"Speaker {speaker!r} (fit, n={len(group)}): không chia được tertile (q1==q2).")
        out[speaker] = float(q2)
    return out


def energy_top_tertile_from_cutoffs(
    df: pd.DataFrame, cutoffs: Dict[str, float], energy_col: str = "energy_mean", speaker_col: str = "speaker_id"
) -> pd.Series:
    thr = df[speaker_col].map(cutoffs)
    if thr.isna().any():
        missing = sorted(set(df.loc[thr.isna(), speaker_col]))
        raise TertileSplitError(f"Speaker không có cutoff tertile tính từ fit: {missing}")
    return df[energy_col] >= thr


def build_f0_energy_tokens(df_fit: pd.DataFrame, df_eval: pd.DataFrame):
    speaker_cols = [DIMENSION_TO_RAW_COL[dim] for dim in X_ACTIVATED_DIMENSIONS]
    global_thr = global_median_thresholds(df_fit, speaker_cols)
    speaker_thr = per_speaker_thresholds(df_fit, speaker_cols)
    tok_eval = {}
    for dim in X_ACTIVATED_DIMENSIONS:
        col = DIMENSION_TO_RAW_COL[dim]
        tok_eval[dim] = tokens_from_speaker_thresholds(df_eval, col, speaker_thr, global_thr[col])
    return tok_eval


def run_fold_n1(df_fit: pd.DataFrame, df_eval: pd.DataFrame, kgs: Dict[str, object]) -> Tuple[Dict[str, float], dict]:
    tok_eval = build_f0_energy_tokens(df_fit, df_eval)
    cutoffs = speaker_tertile_upper_cutoff(df_fit)
    top3_eval = energy_top_tertile_from_cutoffs(df_eval, cutoffs)
    tok_rate_eval, tok_pause_eval, rate_pause_info = compute_rate_pause_tokens_eval(df_fit, df_eval)

    df_eval2 = df_eval.copy()
    df_eval2["tok_F0"] = tok_eval["F0"].to_numpy()
    df_eval2["tok_ENERGY"] = tok_eval["ENERGY"].to_numpy()
    df_eval2["tok_RATE"] = tok_rate_eval.to_numpy()
    df_eval2["tok_PAUSE"] = tok_pause_eval.to_numpy()
    df_eval2["energy_top_tertile"] = top3_eval.to_numpy()

    results = {}
    for name, kg in kgs.items():
        rows = build_concept_rows(df_eval2, include_energy_top3=(name != "R1"))
        preds = run_infer_for_kg(rows, kg)
        preds.index = df_eval2.index
        results[name] = ua_score(df_eval2["emotion_4class"], preds)
    return results, rate_pause_info


def count_wins(challenger: List[float], incumbent: List[float]) -> int:
    return sum(1 for c, i in zip(challenger, incumbent) if c > i)


def select_a_variant(ua_a: List[float], ua_a_prime: List[float]) -> tuple[str, int]:
    """Quy tắc 1: chọn A' nếu thắng A >=4/5 fold; nếu không, giữ A."""
    wins = count_wins(ua_a_prime, ua_a)
    return ("r2a_prime", wins) if wins >= WIN_THRESHOLD else ("r2a", wins)


def chain_select(sequence: List[tuple]) -> dict:
    """sequence: [(name0, ua_list0), (name1, ua_list1), ...] theo thứ tự
    R1 -> A(đã chọn) -> B(trên A đã chọn) -> C(trên B đã chọn). Mỗi bước chỉ
    thay khi challenger thắng >=4/5 fold vs bộ ĐANG được giữ; dừng ở bộ đầu
    tiên không được thay."""
    current_name, current_ua = sequence[0]
    steps = []
    for name, ua in sequence[1:]:
        wins = count_wins(ua, current_ua)
        replaced = wins >= WIN_THRESHOLD
        steps.append({"incumbent": current_name, "challenger": name, "n_wins": wins, "replaced": replaced})
        if replaced:
            current_name, current_ua = name, ua
        else:
            break
    return {"chosen": current_name, "steps": steps}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    df = load_train_raw_for_fold_cv()
    print(f"Số câu train: {len(df)}")

    kgs = {"R1": load_kg(str(REPO_ROOT / "knowledge"))}
    for v in V2_VARIANTS:
        kgs[v] = load_kg(str(REPO_ROOT / "knowledge" / "v2" / v))

    fold_val_groups = make_folds(df["dialog_id"].unique(), n_folds=N_FOLDS, seed=X_RULE_SEED)
    print(f"n_folds={N_FOLDS}, seed={X_RULE_SEED} (cùng make_folds/seed với [X])")

    per_fold_ua: Dict[str, List[float]] = {name: [] for name in ALL_VARIANTS}
    rate_pause_info_per_fold = []
    for fold_idx, val_ids in enumerate(fold_val_groups, start=1):
        val_mask = df["dialog_id"].isin(val_ids)
        df_fit = df[~val_mask]
        df_eval = df[val_mask]
        try:
            fold_ua, rate_pause_info = run_fold_n1(df_fit, df_eval, kgs)
        except TertileSplitError as exc:
            print(f"\n[DỪNG] fold {fold_idx}: {exc}")
            sys.exit(1)
        for name in ALL_VARIANTS:
            per_fold_ua[name].append(fold_ua[name])
        rate_pause_info_per_fold.append(rate_pause_info)
        print(f"fold {fold_idx} (n_fit={len(df_fit)}, n_eval={len(df_eval)}): {fold_ua}")
        print(f"  RATE/PAUSE (chỉ tính trên fit): {rate_pause_info}")

    print("\n=== UA từng fold, trung bình ± độ lệch chuẩn (7 bộ) ===")
    summary = {}
    for name in ALL_VARIANTS:
        vals = per_fold_ua[name]
        summary[name] = {"per_fold": vals, "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        print(f"{name}: {['%.6f' % v for v in vals]}  mean={summary[name]['mean']:.6f}  std={summary[name]['std']:.6f}")

    print("\n=== Quy tắc 1: R2-A vs R2-A' ===")
    a_variant, a_wins = select_a_variant(per_fold_ua["r2a"], per_fold_ua["r2a_prime"])
    chosen_a_label = "R2-A'" if a_variant == "r2a_prime" else "R2-A"
    print(f"R2-A' thắng {a_wins}/5 fold -> chọn {chosen_a_label} ({a_variant})")

    b_variant = "r2b_on_a_prime" if a_variant == "r2a_prime" else "r2b_on_a"
    c_variant = "r2c_on_b_a_prime" if a_variant == "r2a_prime" else "r2c_on_b_a"

    print("\n=== Quy tắc 2: chuỗi R1 < R2-A(') < R2-B < R2-C ===")
    chain_sequence = [
        ("R1", per_fold_ua["R1"]),
        (a_variant, per_fold_ua[a_variant]),
        (b_variant, per_fold_ua[b_variant]),
        (c_variant, per_fold_ua[c_variant]),
    ]
    chain_result = chain_select(chain_sequence)
    for step in chain_result["steps"]:
        print(
            f"{step['challenger']} vs {step['incumbent']}: thắng {step['n_wins']}/5 "
            f"-> {'THAY' if step['replaced'] else 'KHÔNG THAY (dừng chuỗi)'}"
        )
    print(f"\nBộ được chọn: {chain_result['chosen']}")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "n_folds": N_FOLDS,
        "seed": X_RULE_SEED,
        "rate_pause_info_per_fold": rate_pause_info_per_fold,
        "per_fold_ua": summary,
        "rule_1_a_vs_a_prime": {"a_prime_wins": a_wins, "chosen": a_variant},
        "rule_2_chain": chain_result,
        "final_chosen_rule_set": chain_result["chosen"],
    }
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rule_v2_n1_fold_select.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
