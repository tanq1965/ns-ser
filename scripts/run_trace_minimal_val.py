"""Trace tối thiểu — Bước 2: áp dụng trên val (docs/decisions.md entry
"2026-11-18 — Trace tối thiểu theo chuỗi suy diễn", mục kiểm).

Đọc predictions_val.csv có sẵn (run_20261117T181641Z, nấc 1) — KHÔNG đánh
giá lại UA. Với mỗi câu, gọi lại `infer()` (token đã có, không đo lại audio)
để lấy trace ĐẦY ĐỦ, rồi áp `minimal_trace` — so độ dài 2 loại trace, theo k
(0-3) cho r2b_on_a_prime và tổng cho R1.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402
from reasoning.trace_utils import format_minimal_trace, minimal_trace  # noqa: E402

RUN_DIR = REPO_ROOT / "experiments" / "runs" / "run_20261117T181641Z"
CLASS_ORDER = ["ANGER", "HAPPY", "NEUTRAL", "SAD"]

EXPECTED_BY_K = {3: (4, 2), 2: (5, 2), 1: (6, 4), 0: (4, 2)}
EXPECTED_R1 = (2, 2)


def git_commit_and_dirty(repo_root: Path) -> Tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def build_facts(row, include_energy_top3: bool) -> ConceptPrediction:
    names = [
        "F0_HIGH" if row.tok_F0 else "F0_LOW",
        "ENERGY_HIGH" if row.tok_ENERGY else "ENERGY_LOW",
        "RATE_FAST" if row.tok_RATE else "RATE_SLOW",
        "PAUSE_LONG" if row.tok_PAUSE else "PAUSE_SHORT",
    ]
    if include_energy_top3:
        names.append("ENERGY_TOP_TERTILE" if row.energy_top_tertile else "ENERGY_LOWER_TERTILES")
    return ConceptPrediction(audio_id=row.audio_id, concepts=[ConceptToken(n, 1.0) for n in names])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    df = pd.read_csv(RUN_DIR / "predictions_val.csv")
    print(f"Số câu val: {len(df)}")

    kg_r1 = load_kg(str(REPO_ROOT / "knowledge"))
    kg_chosen = load_kg(str(REPO_ROOT / "knowledge" / "v2" / "r2b_on_a_prime"))

    # --- r2b_on_a_prime: theo k ---
    len_full_by_k = defaultdict(list)
    len_min_by_k = defaultdict(list)
    n_by_k = defaultdict(int)
    examples_by_k = {}
    minimal_samples_chosen = {}

    # --- R1: tong ---
    len_full_r1 = []
    len_min_r1 = []
    example_r1 = None

    for row in df.itertuples():
        k = int(row.k)

        facts_chosen = build_facts(row, include_energy_top3=True)
        result_chosen = infer(facts_chosen, kg_chosen)
        m_trace_chosen = minimal_trace(result_chosen.trace, result_chosen.emotion)
        len_full_by_k[k].append(len(result_chosen.trace))
        len_min_by_k[k].append(len(m_trace_chosen))
        n_by_k[k] += 1
        if k not in examples_by_k:
            examples_by_k[k] = {
                "audio_id": row.audio_id,
                "len_full": len(result_chosen.trace),
                "len_minimal": len(m_trace_chosen),
            }

        facts_r1 = build_facts(row, include_energy_top3=False)
        result_r1 = infer(facts_r1, kg_r1)
        m_trace_r1 = minimal_trace(result_r1.trace, result_r1.emotion)
        len_full_r1.append(len(result_r1.trace))
        len_min_r1.append(len(m_trace_r1))
        if example_r1 is None:
            example_r1 = {"audio_id": row.audio_id, "len_full": len(result_r1.trace), "len_minimal": len(m_trace_r1)}

        if row.emotion_4class in CLASS_ORDER and result_chosen.emotion == row.emotion_4class and row.emotion_4class not in minimal_samples_chosen:
            minimal_samples_chosen[row.emotion_4class] = {
                "audio_id": row.audio_id,
                "k": k,
                "true_label": row.emotion_4class,
                "predicted": result_chosen.emotion,
                "readable": format_minimal_trace(m_trace_chosen, kg_chosen),
                "minimal_trace": [
                    {"rule_id": s.rule_id, "premise": s.premise, "conclusion": s.conclusion} for s in m_trace_chosen
                ],
            }

    print("\n=== Độ dài trace theo k (r2b_on_a_prime) — trung bình (đầy đủ / tối thiểu), đối chiếu kỳ vọng ===")
    by_k_summary = {}
    deviations = []
    for k in sorted(n_by_k.keys()):
        avg_full = sum(len_full_by_k[k]) / len(len_full_by_k[k])
        avg_min = sum(len_min_by_k[k]) / len(len_min_by_k[k])
        expected = EXPECTED_BY_K.get(k)
        matches = expected is not None and avg_full == expected[0] and avg_min == expected[1]
        by_k_summary[k] = {
            "n": n_by_k[k],
            "avg_full": avg_full,
            "avg_minimal": avg_min,
            "expected": expected,
            "matches_expected": matches,
        }
        print(
            f"k={k}: n={n_by_k[k]}  đầy_đủ={avg_full}  tối_thiểu={avg_min}  "
            f"kỳ_vọng={expected}  {'ĐẠT' if matches else 'LỆCH'}"
        )
        if not matches:
            deviations.append({"k": k, "got": (avg_full, avg_min), "expected": expected, "example": examples_by_k[k]})

    print("\n=== Độ dài trace tổng (R1) — trung bình (đầy đủ / tối thiểu), đối chiếu kỳ vọng 2/2 ===")
    avg_full_r1 = sum(len_full_r1) / len(len_full_r1)
    avg_min_r1 = sum(len_min_r1) / len(len_min_r1)
    r1_matches = avg_full_r1 == EXPECTED_R1[0] and avg_min_r1 == EXPECTED_R1[1]
    print(f"R1: n={len(len_full_r1)}  đầy_đủ={avg_full_r1}  tối_thiểu={avg_min_r1}  kỳ_vọng={EXPECTED_R1}  {'ĐẠT' if r1_matches else 'LỆCH'}")
    if not r1_matches:
        deviations.append({"rule_set": "R1", "got": (avg_full_r1, avg_min_r1), "expected": EXPECTED_R1, "example": example_r1})

    if deviations:
        print("\n=== LỆCH so với kỳ vọng (chỉ báo, KHÔNG sửa) ===")
        print(json.dumps(deviations, ensure_ascii=False, indent=2))

    print("\n=== 4 trace tối thiểu mẫu (r2b_on_a_prime, mỗi lớp 1 câu, dạng đọc được) ===")
    for cls in CLASS_ORDER:
        sample = minimal_samples_chosen.get(cls)
        if sample is None:
            print(f"{cls}: (không có câu nào dự đoán đúng lớp này)")
        else:
            print(f"{cls} ({sample['audio_id']}, k={sample['k']}): {sample['readable']}")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "source_predictions_val": str(RUN_DIR.relative_to(REPO_ROOT) / "predictions_val.csv"),
        "trace_length_by_k_chosen": by_k_summary,
        "trace_length_r1": {
            "n": len(len_full_r1),
            "avg_full": avg_full_r1,
            "avg_minimal": avg_min_r1,
            "expected": EXPECTED_R1,
            "matches_expected": r1_matches,
        },
        "deviations_from_expected": deviations,
        "minimal_trace_samples_chosen": minimal_samples_chosen,
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    out_run_dir = REPO_ROOT / "experiments" / "runs" / run_id
    out_run_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_run_dir / "trace_minimal_val.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
