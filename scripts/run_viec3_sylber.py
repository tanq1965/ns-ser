"""Orchestrator: phân rã C16/C4/infer() trên IEMOCAP train (fit)/val
(đánh giá) với RATE Sylber + PAUSE_f2 (docs/decisions.md entry "2026-11-10 —
Tiêu chí thử RATE bằng Sylber", commit e5a1b06, mục "Đạt →"; cổng RATE Sylber
ĐẠT cả 4 cổng, xem experiments/results/gates_sylber_train.json).

Mirror scripts/run_viec3_f2.py (từng bước): chỉ thay bước "Kiểm nhất quán
token" bằng check_token_consistency_sylber() — PAUSE vẫn quy tắc dự phòng
"> 0" như f2; RATE dùng NGƯỠNG CỐ ĐỊNH (trung vị rate_sylber trên câu 'ok'
của train, khớp threshold_sylber_used_for_g3_global — xem
scripts/build_features_sylber_table.py), KHÔNG dùng
x_rule.global_median_thresholds cho RATE (khác F0/ENERGY vẫn dùng x_rule như
cũ, không sửa x_rule.py).

KHÔNG chạy lại 5 fold [X] (như Việc 4/f2). KHÔNG chạy split test.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.decomposition import run_decomposition  # noqa: E402
from evaluation.features import load_feature_table  # noqa: E402
from evaluation.prereg_gate import require_prereg_commit  # noqa: E402
from evaluation.x_rule import global_median_thresholds, tokens_ge_threshold  # noqa: E402
from knowledge.kg import load_kg  # noqa: E402

RAW_COLS_MEDIAN = {"F0": "f0_mean", "ENERGY": "energy_mean"}  # RATE khong dung median o day
GATES_SYLBER_TRAIN_JSON = REPO_ROOT / "experiments" / "results" / "gates_sylber_train.json"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_rate_threshold() -> float:
    """Ngưỡng RATE_sylber cố định: trung vị rate trên câu 'ok' của train (gain
    0), PHẢI khớp threshold_sylber_used_for_g3_global đã ghi trong
    gates_sylber_train.json (giống cách build_features_sylber_table.py tự
    kiểm) — lệch thì DỪNG, không tự điều chỉnh."""
    rp = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv")
    threshold = float(rp.loc[rp["status"] == "ok", "rate"].median())

    with GATES_SYLBER_TRAIN_JSON.open(encoding="utf-8") as f:
        gates = json.load(f)
    expected = gates["descriptive"]["kappa_rate_sylber_vs_groundtruth"]["threshold_sylber_used_for_g3_global"]
    if threshold != expected:
        raise ValueError(
            f"Ngưỡng RATE_sylber tính lại ({threshold!r}) khác threshold_sylber_used_for_g3_global "
            f"đã ghi trong {GATES_SYLBER_TRAIN_JSON.name} ({expected!r})."
        )
    return threshold


def check_token_consistency_sylber(df: pd.DataFrame, rate_threshold: float) -> Dict[str, dict]:
    """F0/ENERGY: nguyên x_rule.global_median_thresholds/tokens_ge_threshold
    (không sửa x_rule.py). RATE: ngưỡng cố định rate_threshold (>=, không
    phải trung vị của df này — khác F0/ENERGY). PAUSE: quy tắc dự phòng
    "pause_ratio (= pause_f2) > 0" như f2."""
    thresholds = global_median_thresholds(df, list(RAW_COLS_MEDIAN.values()))

    report: Dict[str, dict] = {}
    mismatches: Dict[str, list] = {}

    for dim, raw_col in RAW_COLS_MEDIAN.items():
        tok_col = f"tok_{dim}"
        recomputed = tokens_ge_threshold(df[raw_col], thresholds[raw_col])
        mismatch_mask = recomputed.to_numpy() != df[tok_col].astype(int).to_numpy()
        n_mismatch = int(mismatch_mask.sum())
        report[dim] = {"threshold": thresholds[raw_col], "n_mismatch": n_mismatch, "n_total": len(df)}
        if n_mismatch > 0:
            mismatches[dim] = df.loc[mismatch_mask, "audio_id"].tolist()

    recomputed_rate = tokens_ge_threshold(df["speaking_rate"], rate_threshold)
    mismatch_mask = recomputed_rate.to_numpy() != df["tok_RATE"].astype(int).to_numpy()
    n_mismatch = int(mismatch_mask.sum())
    report["RATE"] = {"threshold": rate_threshold, "n_mismatch": n_mismatch, "n_total": len(df)}
    if n_mismatch > 0:
        mismatches["RATE"] = df.loc[mismatch_mask, "audio_id"].tolist()

    recomputed_pause = (df["pause_ratio"] > 0.0).astype(int)
    mismatch_mask = recomputed_pause.to_numpy() != df["tok_PAUSE"].astype(int).to_numpy()
    n_mismatch = int(mismatch_mask.sum())
    report["PAUSE"] = {"rule": "pause_ratio (= pause_f2) > 0", "n_mismatch": n_mismatch, "n_total": len(df)}
    if n_mismatch > 0:
        mismatches["PAUSE"] = df.loc[mismatch_mask, "audio_id"].tolist()

    if mismatches:
        raise RuntimeError(
            "Kiểm nhất quán token (sylber) thất bại: số dòng lệch theo chiều: "
            f"{ {k: len(v) for k, v in mismatches.items()} }. "
            f"audio_id ví dụ (tối đa 5 mỗi chiều): { {k: v[:5] for k, v in mismatches.items()} }"
        )
    return report


def git_commit_and_dirty(repo_root: Path) -> Tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/configs/viec3_sylber.yaml")
    parser.add_argument("--final-comparison", action="store_true")
    parser.add_argument("--out-dir", default=None, help="Thư mục chứa output run (mặc định: experiments/runs/)")
    args = parser.parse_args()

    config = load_config(REPO_ROOT / args.config)

    commit_hash = require_prereg_commit(REPO_ROOT)

    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    rate_threshold = resolve_rate_threshold()
    print(f"Ngưỡng RATE_sylber (cố định, khớp gates_sylber_train.json) = {rate_threshold}")

    kg = load_kg(str(REPO_ROOT / config["kg_path"]))

    train_path = REPO_ROOT / config["iemocap"]["features_train_path"]
    val_path = REPO_ROOT / config["iemocap"]["features_val_path"]

    df_train = load_feature_table(train_path, final_comparison=args.final_comparison)
    df_train = df_train[df_train["split"] == "train"]
    df_val = load_feature_table(val_path, final_comparison=args.final_comparison)
    df_val = df_val[df_val["split"] == "val"]

    print(f"\nprereg_commit = {commit_hash}")
    print(f"Số câu train: {len(df_train)}, val: {len(df_val)}")

    print("\n=== Kiểm nhất quán token (F0/ENERGY: >= trung vị; RATE: >= ngưỡng cố định; PAUSE: > 0) ===")
    token_consistency = check_token_consistency_sylber(df_train, rate_threshold)
    print(token_consistency)

    print("\n=== Phân rã C16/C4/infer() ===")
    decomposition = run_decomposition(df_train, df_val, kg, n_boot=config["n_bootstrap"], seed=config["seed"])
    print(f"UA train: {decomposition['ua_train']}")
    print(f"UA val: {decomposition['ua_val']}")

    print(
        "\n=== 5 fold [X]: BỎ QUA (như Việc 4/f2 — docs/decisions.md:263) ==="
    )

    result = {
        "seed": config["seed"],
        "prereg_commit": commit_hash,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "token_consistency": token_consistency,
        "decomposition": decomposition,
        "feature_version": "sylber",
        "rate_threshold_sylber": rate_threshold,
        "pause_rule": "pause_f2 > 0 (quy uoc du phong, docs/decisions.md:226-227,275-278)",
        "gates_sylber_train_path": "experiments/results/gates_sylber_train.json",
        "x_rule_5fold": None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    runs_base = Path(args.out_dir) if args.out_dir else REPO_ROOT / "experiments" / "runs"
    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    out_path = run_dir / "viec3_sylber.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
