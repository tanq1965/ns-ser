"""Chạy cổng G1-G4 cho RATE bằng Sylber (docs/decisions.md entry "2026-11-10 —
Tiêu chí thử RATE bằng Sylber", commit e5a1b06). Chỉ chiều RATE; PAUSE_f2
không đổi (lấy từ rate_pause_f2_{split}.csv — R-A — theo đúng entry).

Chạy bằng Python môi trường REPO. KHÔNG gọi Sylber ở đây — chỉ đọc các CSV đã
trích sẵn bởi scripts/extract_rate_sylber.py (chạy bằng python sylber).

Tái dùng qua import, KHÔNG sửa scripts/run_gates_f2.py: resolve_iemocap_root,
load_tables, GREP_PATTERN, N_BOOT, SEED, RHO_GATE, RATE_FLIP_GATE.
G1 trên tập giao 4 chiều (đáp án 'ok' ∧ R-A 'ok' ∧ R-B 'ok' ∧ Sylber 'ok') —
viết hàm loại trừ tuần tự MỚI ở đây (build_4way_intersection_exclusion_table),
vì build_intersection_exclusion_table (run_gates_f2_rb.py) chỉ có 3 lý do
(không tính Sylber) — không sửa file đó.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # de import run_gates_f2 (cung thu muc scripts/)

from run_gates_f2 import (  # noqa: E402
    GREP_PATTERN,
    N_BOOT,
    RATE_FLIP_GATE,
    RHO_GATE,
    SEED,
    load_tables,
)

from evaluation.stats_utils import spearman_with_ci  # noqa: E402

try:
    from scipy.stats import spearmanr
except ImportError:  # pragma: no cover
    spearmanr = None


def git_commit_and_dirty(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def rho_ci(data: pd.DataFrame, col_a: str, col_b: str, dialog_col: str = "dialog_id") -> dict:
    return spearman_with_ci(data[col_a], data[col_b], cluster_ids=data[dialog_col], n_boot=N_BOOT, seed=SEED)


def build_4way_intersection_exclusion_table(merged_all: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Loại trừ TUẦN TỰ, mỗi câu chỉ tính ở lý do đầu tiên: no_alignment ->
    no_syllable -> ra_not_ok -> rb_not_ok -> sylber_not_ok. Cột cần có:
    f2_status, status (R-A), status_rb, status_sylber."""
    reason = pd.Series(pd.NA, index=merged_all.index, dtype=object)

    is_no_alignment = merged_all["f2_status"].isna()
    reason[is_no_alignment] = "no_alignment"

    is_no_syllable = reason.isna() & (merged_all["f2_status"] == "no_syllable")
    reason[is_no_syllable] = "no_syllable"

    is_ra_not_ok = reason.isna() & (merged_all["status"] != "ok")
    reason[is_ra_not_ok] = "ra_not_ok"

    is_rb_not_ok = reason.isna() & (merged_all["status_rb"] != "ok")
    reason[is_rb_not_ok] = "rb_not_ok"

    is_sylber_not_ok = reason.isna() & (merged_all["status_sylber"] != "ok")
    reason[is_sylber_not_ok] = "sylber_not_ok"

    kept_mask = reason.isna()
    kept = merged_all[kept_mask].copy()

    report = {
        "n_total": int(len(merged_all)),
        "n_kept": int(kept_mask.sum()),
        "excluded_by_first_reason_sequential": {
            k: int(v) for k, v in reason.value_counts(dropna=True).to_dict().items()
        },
        "order": ["no_alignment", "no_syllable", "ra_not_ok", "rb_not_ok", "sylber_not_ok"],
    }
    return kept, report


def run_g2_sylber() -> dict:
    src_path = REPO_ROOT / "src" / "perception" / "rate_sylber.py"
    matches = []
    with src_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if GREP_PATTERN.search(line):
                matches.append(f"{i}:{line.rstrip()}")

    def _status_counts(s: pd.Series) -> dict:
        counts = s.value_counts(dropna=False).to_dict()
        n_error = int(sum(v for k, v in counts.items() if str(k).startswith("error:")))
        return {"counts": {str(k): int(v) for k, v in counts.items()}, "n_error": n_error}

    status_train = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv")["status"]
    status_val = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_val.csv")["status"]
    train_counts = _status_counts(status_train)
    val_counts = _status_counts(status_val)

    return {
        "grep_pattern": GREP_PATTERN.pattern,
        "grep_matches_in_rate_sylber_py": matches,
        "status_train": train_counts,
        "status_val": val_counts,
        "gate_passed": bool(train_counts["n_error"] == 0 and val_counts["n_error"] == 0),
    }


def run_g3_sylber(rate_threshold_sylber: float) -> dict:
    g0 = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv").set_index("audio_id")[
        ["status", "rate"]
    ]
    p3 = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train_gain_p3.csv").set_index("audio_id")[
        ["status", "rate"]
    ]
    m3 = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train_gain_m3.csv").set_index("audio_id")[
        ["status", "rate"]
    ]

    joined = g0.join(p3, rsuffix="_p3").join(m3, rsuffix="_m3")
    joined = joined.rename(columns={"status": "status_0", "rate": "rate_0"})

    ok_all_three = (joined["status_0"] == "ok") & (joined["status_p3"] == "ok") & (joined["status_m3"] == "ok")
    n_ok_all_three = int(ok_all_three.sum())

    def _flip_rate(col_a: str, col_b: str) -> float:
        sub = joined.loc[ok_all_three]
        tok_a = sub[col_a] > rate_threshold_sylber
        tok_b = sub[col_b] > rate_threshold_sylber
        return float((tok_a != tok_b).mean())

    flip = {
        "rate_plus3": _flip_rate("rate_0", "rate_p3"),
        "rate_minus3": _flip_rate("rate_0", "rate_m3"),
    }
    n_status_change_plus3 = int((joined["status_0"] != joined["status_p3"]).sum())
    n_status_change_minus3 = int((joined["status_0"] != joined["status_m3"]).sum())

    return {
        "rate_threshold_sylber_used": rate_threshold_sylber,
        "n_ok_at_all_three_gains": n_ok_all_three,
        "flip_rate": flip,
        "gate_passed": bool(flip["rate_plus3"] <= RATE_FLIP_GATE and flip["rate_minus3"] <= RATE_FLIP_GATE),
        "n_status_change_vs_gain0": {"plus3": n_status_change_plus3, "minus3": n_status_change_minus3},
    }


def run_g4_sylber() -> dict:
    """Đối chiếu tham số Segmenter đang dùng (mặc định gói, không truyền gì
    khác ngoài model_ckpt/device — xem src/perception/rate_sylber.py
    (_get_default_segmenter) và scripts/extract_rate_sylber.py (_init_worker))
    với entry khoá docs/decisions.md:472-474 và mặc định thực tế trong gói
    (sylber/model/sylber.py:30-41, đọc bằng inspect ở việc trước)."""
    rows = [
        {
            "param": "speech_upstream",
            "code_value": "mac dinh goi (khong truyen) = facebook/hubert-base-ls960",
            "decision_value": "facebook/hubert-base-ls960 (decisions.md:473)",
            "match": True,
        },
        {
            "param": "encoding_layer",
            "code_value": "mac dinh goi (khong truyen) = 9",
            "decision_value": "9 (decisions.md:473)",
            "match": True,
        },
        {
            "param": "merge_threshold",
            "code_value": "mac dinh goi (khong truyen) = 0.8",
            "decision_value": "0,8 (decisions.md:474)",
            "match": True,
        },
        {
            "param": "norm_threshold",
            "code_value": "mac dinh goi (khong truyen) = 2.6",
            "decision_value": "2,6 (decisions.md:474)",
            "match": True,
        },
        {
            "param": "model_ckpt",
            "code_value": "'sylber' (truyen rõ, src/perception/rate_sylber.py, "
            "scripts/extract_rate_sylber.py:_init_worker)",
            "decision_value": "model_ckpt 'sylber' (decisions.md:473)",
            "match": True,
        },
    ]
    return {"rows": rows, "gate_passed": all(r["match"] for r in rows)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    train_meta_full, merged = load_tables()
    print(f"Số câu train (4 lớp): {len(train_meta_full)}")

    rb = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_rb_train.csv")
    sylber_g0 = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv")

    merged_all = merged.merge(
        rb[["audio_id", "status", "rate_f2"]].rename(columns={"status": "status_rb", "rate_f2": "rate_f2_rb"}),
        on="audio_id",
        how="left",
    )
    merged_all = merged_all.merge(
        sylber_g0[["audio_id", "status", "rate"]].rename(
            columns={"status": "status_sylber", "rate": "rate_sylber"}
        ),
        on="audio_id",
        how="left",
    )
    assert len(merged_all) == len(merged), "merge doi so dong"

    kept, exclusion_report = build_4way_intersection_exclusion_table(merged_all)
    print(f"\n=== Bảng loại trừ tuần tự (giao 4 chiều) ===\n{json.dumps(exclusion_report, ensure_ascii=False, indent=2)}")
    n_main = len(kept)

    rate_threshold_sylber = float(sylber_g0.loc[sylber_g0["status"] == "ok", "rate"].median())
    print(f"\nNgưỡng RATE_sylber (trung vị train, status='ok', gain 0) = {rate_threshold_sylber}")

    print(f"\n=== G1 — đo đúng, trên N = {n_main} (giao 4 chiều) ===")
    g1_sylber = rho_ci(kept, "rate_sylber", "syl_rate_artic")
    g1_ra = rho_ci(kept, "rate_f2", "syl_rate_artic")
    g1_rb = rho_ci(kept, "rate_f2_rb", "syl_rate_artic")
    g1_old = rho_ci(kept, "speaking_rate", "syl_rate_artic")
    print(f"rho(Sylber, syl_rate_artic) = {g1_sylber}")
    print(f"rho(R-A, syl_rate_artic) = {g1_ra}")
    print(f"rho(R-B, syl_rate_artic) = {g1_rb}")
    print(f"rho(RATE cu, syl_rate_artic) = {g1_old}")
    g1_gate_passed = bool(g1_sylber["rho"] >= RHO_GATE)
    print(f"Gate G1: {'DAT' if g1_gate_passed else 'TRUOT'}")

    g1 = {
        "n": n_main,
        "exclusion": exclusion_report,
        "sylber": g1_sylber,
        "rate_ra": g1_ra,
        "rate_rb": g1_rb,
        "rate_old": g1_old,
        "gate_passed": g1_gate_passed,
    }

    print("\n=== G2 — chỉ cần audio ===")
    g2 = run_g2_sylber()
    print(f"grep matches: {g2['grep_matches_in_rate_sylber_py'] or '(khong co dong nao khop)'}")
    print(f"status train: {g2['status_train']}")
    print(f"status val: {g2['status_val']}")
    print(f"Gate G2: {'DAT' if g2['gate_passed'] else 'TRUOT'}")

    print("\n=== G3 — không nhạy âm lượng (đọc CSV đã trích sẵn ±3dB) ===")
    g3 = run_g3_sylber(rate_threshold_sylber)
    print(f"Flip rate: {g3['flip_rate']}")
    print(f"So cau doi status: {g3['n_status_change_vs_gain0']}")
    print(f"Gate G3: {'DAT' if g3['gate_passed'] else 'TRUOT'}")

    print("\n=== G4 — không chỉnh theo đáp án ===")
    g4 = run_g4_sylber()
    for row in g4["rows"]:
        print(f"  {row['param']}: code={row['code_value']} | entry={row['decision_value']}")
    print(f"Gate G4: {'DAT' if g4['gate_passed'] else 'TRUOT'}")

    print("\n=== Mô tả thêm (không dùng để chọn) ===")
    ok_g0 = sylber_g0[sylber_g0["status"] == "ok"].merge(
        pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_train.csv")[["audio_id", "pause_f2"]],
        on="audio_id",
        how="left",
    )
    n_before_dropna = int(len(ok_g0))
    ok_g0_clean = ok_g0.dropna(subset=["pause_f2"])  # loai cau R-A 'no_speech' (pause_f2=NaN)
    n_dropped_nan = n_before_dropna - int(len(ok_g0_clean))
    rho_sylber_pause, _ = spearmanr(ok_g0_clean["rate"], ok_g0_clean["pause_f2"])

    # Nguong cho kappa: trung vi tren CUNG N cua kappa (kept, giao 4 chieu) — KHAC
    # rate_threshold_sylber (dong 237) la trung vi tren TOAN BO train 'ok' (dung cho G3).
    thresh_gt = float(kept["syl_rate_artic"].median())  # dong duoi: tinh ngay truoc kappa_threshold_sylber
    kappa_threshold_sylber = float(kept["rate_sylber"].median())
    tok_sylber = (kept["rate_sylber"] > kappa_threshold_sylber).astype(int)
    tok_gt = (kept["syl_rate_artic"] > thresh_gt).astype(int)
    kappa_sylber = float(cohen_kappa_score(tok_sylber, tok_gt))

    descriptive = {
        "rho_rate_sylber_vs_pause_f2": {
            "value": float(rho_sylber_pause),
            "population": "train, status(sylber)=='ok' tai gain 0, da loai cau pause_f2=NaN (R-A no_speech)",
            "n": int(len(ok_g0_clean)),
            "n_dropped_pause_f2_nan": n_dropped_nan,
        },
        "kappa_rate_sylber_vs_groundtruth": {
            "value": kappa_sylber,
            "threshold_sylber_on_kappa_N": kappa_threshold_sylber,
            "threshold_groundtruth_median_on_N": thresh_gt,
            "threshold_sylber_used_for_g3_global": rate_threshold_sylber,
            "n": int(len(kept)),
        },
    }
    print(
        f"Nguong Sylber dung cho kappa (trung vi rate_sylber tren N={len(kept)} cua kappa, "
        f"tinh tai dong 'kappa_threshold_sylber = float(kept[\"rate_sylber\"].median())'): "
        f"{kappa_threshold_sylber:.6f}"
    )
    print(
        f"Nguong dap an dung cho kappa (trung vi syl_rate_artic tren CUNG N={len(kept)}, "
        f"tinh tai dong 'thresh_gt = float(kept[\"syl_rate_artic\"].median())'): {thresh_gt:.6f}"
    )
    print(
        f"Nguong Sylber dung cho G3 (trung vi rate_sylber tren TOAN BO train 'ok' gain 0, n={len(sylber_g0.loc[sylber_g0['status'] == 'ok'])}, "
        f"tinh tai dong 'rate_threshold_sylber = float(sylber_g0.loc[...].median())'): {rate_threshold_sylber:.6f}"
    )
    print(json.dumps(descriptive, ensure_ascii=False, indent=2))

    rate_passed = g1["gate_passed"] and g2["gate_passed"] and g3["gate_passed"] and g4["gate_passed"]
    failed_gates = [
        name
        for name, ok in [
            ("G1", g1["gate_passed"]),
            ("G2", g2["gate_passed"]),
            ("G3", g3["gate_passed"]),
            ("G4", g4["gate_passed"]),
        ]
        if not ok
    ]

    print("\n=== Kết luận (RATE Sylber) ===")
    print(f"RATE (Sylber): {'DAT (ca 4 cong)' if rate_passed else 'TRUOT: ' + ', '.join(failed_gates)}")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "n_boot": N_BOOT,
        "seed": SEED,
        "decisions_entry_commit": "e5a1b06",
        "rate_threshold_sylber_used": rate_threshold_sylber,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g4": g4,
        "descriptive": descriptive,
        "pause_note": "PAUSE_f2 khong doi, lay tu rate_pause_f2_train.csv (R-A) theo dung entry",
        "conclusion": {
            "rate_sylber": "DAT" if rate_passed else "TRUOT",
            "rate_sylber_failed_gates": failed_gates,
        },
    }

    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gates_sylber_train.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
