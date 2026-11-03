"""CLI adapter đặc trưng IEMOCAP (docs/specs/spec_features_adapter.md).

Sinh data/iemocap/features_train.csv + features_val.csv từ
data/iemocap/metadata.csv, dùng extract_features/fit_thresholds/
predict_concepts của module perception.

--splits test (không có --final-comparison) sẽ bị check_test_seal chặn.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.build_features_table import build_iemocap_features_tables  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "configs" / "features_adapter_iemocap.yaml"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_iemocap_root(config: dict) -> Path:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT") or config["iemocap_root_fallback"]
    root_path = Path(root_value)
    if not root_path.is_absolute():
        root_path = REPO_ROOT / root_path
    return root_path.resolve()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--splits", default="train,val", help='vd "train,val" hoặc "val"')
    parser.add_argument("--final-comparison", action="store_true")
    parser.add_argument("--out-dir", default=None, help="Ghi đè thư mục chứa 2 file CSV đầu ra")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())

    root = resolve_iemocap_root(config)
    metadata = pd.read_csv(REPO_ROOT / config["metadata_path"])

    result = build_iemocap_features_tables(
        metadata,
        root,
        splits=splits,
        final_comparison=args.final_comparison,
        expected_n_train=config["expected_n_train"] if "train" in splits else None,
        cache_dir=REPO_ROOT / config["cache_dir"],
        thresholds_out_path=REPO_ROOT / config["thresholds_path"] if "train" in splits else None,
        max_error_rate=config["max_error_rate"],
    )

    out_dir = Path(args.out_dir) if args.out_dir else None
    for split_value, table in result["tables"].items():
        configured_path = REPO_ROOT / config[f"out_{split_value}_path"]
        out_path = (out_dir / configured_path.name) if out_dir else configured_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_path, index=False)
        print(f"Đã ghi {out_path} ({len(table)} dòng).")

    if result["errors"]:
        print(f"\nSố câu lỗi: {len(result['errors'])}")
        for err in result["errors"]:
            print(f"  {err['audio_id']} (split={err['split']}): {err['error']}")

    if result["report"]:
        print("\n=== Báo cáo mô tả (train, mục 9) ===")
        for key, value in result["report"].items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
