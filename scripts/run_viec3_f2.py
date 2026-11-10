"""Orchestrator Việc 4: phân rã C16/C4/infer() trên IEMOCAP train (fit)/val
(đánh giá) với PAUSE_f2 (RATE giữ đặc trưng cũ — RATE_f2 trượt G1, xem commit
c764be9 và experiments/results/gates_f2_train.json).

Mirror scripts/run_viec3.py (từng bước file:dòng, xem báo cáo kế hoạch Việc 4):
chỉ thay bước "Kiểm nhất quán token" bằng check_token_consistency_f2() vì PAUSE
dùng quy tắc dự phòng "pause_f2 > 0" (docs/decisions.md:226-227) — trung vị
train của pause_f2 = 0 nên x_rule.check_token_consistency() (>= trung vị) sẽ
luôn cho PAUSE=1 ở mọi dòng, không khớp được. F0/ENERGY/RATE vẫn kiểm bằng
đúng x_rule.global_median_thresholds/tokens_ge_threshold (không sửa x_rule.py).

KHÔNG chạy lại 5 fold [X] (docs/decisions.md:263: "Chưa chạy lại 5 fold [X]";
người dùng xác nhận bỏ qua bước này cho Việc 4). KHÔNG chạy split test.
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

RAW_COLS_NON_PAUSE = {"F0": "f0_mean", "ENERGY": "energy_mean", "RATE": "speaking_rate"}


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_token_consistency_f2(df: pd.DataFrame) -> Dict[str, dict]:
    """Như x_rule.check_token_consistency (src/evaluation/x_rule.py:62-85) cho
    F0/ENERGY/RATE (nguyên hàm, không sửa). PAUSE: quy tắc dự phòng
    "pause_ratio (= pause_f2) > 0" thay vì ">= trung vị" (trung vị train = 0).
    Raise RuntimeError nếu lệch — không tự điều chỉnh cách tính."""
    thresholds = global_median_thresholds(df, list(RAW_COLS_NON_PAUSE.values()))

    report: Dict[str, dict] = {}
    mismatches: Dict[str, list] = {}

    for dim, raw_col in RAW_COLS_NON_PAUSE.items():
        tok_col = f"tok_{dim}"
        recomputed = tokens_ge_threshold(df[raw_col], thresholds[raw_col])
        mismatch_mask = recomputed.to_numpy() != df[tok_col].astype(int).to_numpy()
        n_mismatch = int(mismatch_mask.sum())
        report[dim] = {"threshold": thresholds[raw_col], "n_mismatch": n_mismatch, "n_total": len(df)}
        if n_mismatch > 0:
            mismatches[dim] = df.loc[mismatch_mask, "audio_id"].tolist()

    recomputed_pause = (df["pause_ratio"] > 0.0).astype(int)
    mismatch_mask = recomputed_pause.to_numpy() != df["tok_PAUSE"].astype(int).to_numpy()
    n_mismatch = int(mismatch_mask.sum())
    report["PAUSE"] = {"rule": "pause_ratio (= pause_f2) > 0", "n_mismatch": n_mismatch, "n_total": len(df)}
    if n_mismatch > 0:
        mismatches["PAUSE"] = df.loc[mismatch_mask, "audio_id"].tolist()

    if mismatches:
        raise RuntimeError(
            "Kiểm nhất quán token (f2) thất bại: số dòng lệch theo chiều: "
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
    parser.add_argument("--config", default="experiments/configs/viec3_f2.yaml")
    parser.add_argument("--final-comparison", action="store_true")
    parser.add_argument("--out-dir", default=None, help="Thư mục chứa output run (mặc định: experiments/runs/)")
    args = parser.parse_args()

    config = load_config(REPO_ROOT / args.config)

    commit_hash = require_prereg_commit(REPO_ROOT)

    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    kg = load_kg(str(REPO_ROOT / config["kg_path"]))

    train_path = REPO_ROOT / config["iemocap"]["features_train_path"]
    val_path = REPO_ROOT / config["iemocap"]["features_val_path"]

    df_train = load_feature_table(train_path, final_comparison=args.final_comparison)
    df_train = df_train[df_train["split"] == "train"]
    df_val = load_feature_table(val_path, final_comparison=args.final_comparison)
    df_val = df_val[df_val["split"] == "val"]

    print(f"\nprereg_commit = {commit_hash}")
    print(f"Số câu train: {len(df_train)}, val: {len(df_val)}")

    print("\n=== Kiểm nhất quán token (F0/ENERGY/RATE: >= trung vị; PAUSE: > 0) ===")
    token_consistency = check_token_consistency_f2(df_train)
    print(token_consistency)

    print("\n=== Phân rã C16/C4/infer() ===")
    decomposition = run_decomposition(df_train, df_val, kg, n_boot=config["n_bootstrap"], seed=config["seed"])
    print(f"UA train: {decomposition['ua_train']}")
    print(f"UA val: {decomposition['ua_val']}")

    print(
        "\n=== 5 fold [X]: BỎ QUA (docs/decisions.md:263 'Chưa chạy lại 5 fold [X]'; "
        "xác nhận người dùng cho Việc 4) ==="
    )

    result = {
        "seed": config["seed"],
        "prereg_commit": commit_hash,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "token_consistency": token_consistency,
        "decomposition": decomposition,
        "feature_version": "f2",
        "pause_rule": "pause_f2 > 0 (quy uoc du phong, docs/decisions.md:226-227,275-278)",
        "gates_f2_train_path": "experiments/results/gates_f2_train.json",
        "note_num_pauses": "num_pauses giu theo cach do cu, khong dung trong phan ra",
        "x_rule_5fold": None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    runs_base = Path(args.out_dir) if args.out_dir else REPO_ROOT / "experiments" / "runs"
    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    out_path = run_dir / "viec3_f2.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
