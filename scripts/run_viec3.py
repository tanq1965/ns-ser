"""Orchestrator Việc 3 (docs/specs/spec_viec3_decomposition_5fold.md).

Phân rã UA 3 mức (C16/C4/infer()) trên IEMOCAP train (fit) + val (đánh giá),
và quy tắc chấp nhận 5 fold cho [X] (chỉ báo cáo, không áp dụng).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.decomposition import run_decomposition  # noqa: E402
from evaluation.features import load_feature_table  # noqa: E402
from evaluation.prereg_gate import require_prereg_commit  # noqa: E402
from evaluation.x_rule import check_token_consistency, run_5fold_x_rule  # noqa: E402
from knowledge.kg import load_kg  # noqa: E402


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/configs/viec3.yaml")
    parser.add_argument("--final-comparison", action="store_true")
    parser.add_argument("--out-dir", default=None, help="Thư mục chứa output run (mặc định: experiments/runs/)")
    args = parser.parse_args()

    config = load_config(REPO_ROOT / args.config)

    commit_hash = require_prereg_commit(REPO_ROOT)

    kg = load_kg(str(REPO_ROOT / config["kg_path"]))

    train_path = REPO_ROOT / config["iemocap"]["features_train_path"]
    val_path = REPO_ROOT / config["iemocap"]["features_val_path"]

    df_train = load_feature_table(train_path, final_comparison=args.final_comparison)
    df_train = df_train[df_train["split"] == "train"]
    df_val = load_feature_table(val_path, final_comparison=args.final_comparison)
    df_val = df_val[df_val["split"] == "val"]

    print(f"\nprereg_commit = {commit_hash}")
    print(f"Số câu train: {len(df_train)}, val: {len(df_val)}")

    print("\n=== Kiểm nhất quán token (mục 5 spec) ===")
    token_consistency = check_token_consistency(df_train)
    print(token_consistency)

    print("\n=== Phân rã C16/C4/infer() ===")
    decomposition = run_decomposition(df_train, df_val, kg, n_boot=config["n_bootstrap"], seed=config["seed"])
    print(f"UA train: {decomposition['ua_train']}")
    print(f"UA val: {decomposition['ua_val']}")

    print("\n=== Quy tắc 5 fold cho [X] (chỉ báo cáo) ===")
    x_rule = run_5fold_x_rule(df_train, kg, n_folds=config["n_folds"], seed=config["seed"])
    print(f"UA(i) từng fold: {x_rule['ua_global_per_fold']}")
    print(f"UA(ii) từng fold: {x_rule['ua_per_speaker_per_fold']}")
    print(f"Số fold (ii) thắng: {x_rule['n_folds_per_speaker_wins']}/{x_rule['n_folds']}")

    result = {
        "seed": config["seed"],
        "prereg_commit": commit_hash,
        "n_train": len(df_train),
        "n_val": len(df_val),
        "token_consistency": token_consistency,
        "decomposition": decomposition,
        "x_rule_5fold": x_rule,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    runs_base = Path(args.out_dir) if args.out_dir else REPO_ROOT / "experiments" / "runs"
    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    out_path = run_dir / "viec3.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
