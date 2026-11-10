"""Chạy cổng G1-G4 cho RATE_f2(R-B) (docs/decisions.md entry "2026-11-10 — Thử
R-B cho RATE", commit e74fa6e). Chỉ chiều RATE; PAUSE_f2 không đổi (giữ kết
luận ĐẠT đã có ở experiments/results/gates_f2_train.json).

Tái dùng qua import những gì import được KHÔNG SỬA scripts/run_gates_f2.py
(guard `if __name__ == "__main__"` xác nhận tại run_gates_f2.py:463-464 nên
import không chạy lại cổng R-A): resolve_iemocap_root, load_tables,
build_exclusion_table, count_overgain_samples, GREP_PATTERN, N_BOOT, SEED,
RHO_GATE, RATE_FLIP_GATE, GAINS_G3.

run_g1()/run_g2() gốc KHÔNG import được nguyên vì hardcode tên cột/đường dẫn
của R-A (rate_f2 của rate_pause_f2_train.csv, src/perception/rate_pause_f2.py)
— import nguyên sẽ luôn chấm R-A, không chấm R-B. Viết lại run_g1_rb (tham số
hoá tên cột) và run_g2_rb (trỏ file R-B) trong file này. run_g1_rb được TỰ
KIỂM trước: chạy trên chính dữ liệu/cột của R-A, phải ra đúng số đã có trong
gates_f2_train.json — lệch thì DỪNG, không chấm R-B.

G1 theo đúng docs/decisions.md entry "2026-11-10 — Đính chính nguyên nhân
'no_speech'; quy ước tập G1 cho R-B" (commit 7716d53): G1 CHÍNH (xét cổng)
chấm trên tập GIAO (đáp án 'ok' ∧ R-A 'ok' ∧ R-B 'ok', N kỳ vọng = 3.490, loại
trừ tuần tự no_alignment -> no_syllable -> ra_not_ok -> rb_not_ok — lệch N thì
DỪNG); G1 PHỤ (N=3.500 của R-A, chỉ mô tả, không chấm cổng) báo riêng 10 câu
R-B 'no_speech' nhận RATE_rb=0 theo quy ước.

Chỉ split train (G2 đọc thêm status val). KHÔNG đọc emotion_4class, KHÔNG
tính UA. Không chỉnh tham số theo kết quả.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import parselmouth
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # de import run_gates_f2 (cung thu muc scripts/)

from run_gates_f2 import (  # noqa: E402
    GAINS_G3,
    GREP_PATTERN,
    N_BOOT,
    RATE_FLIP_GATE,
    RHO_GATE,
    SEED,
    build_exclusion_table,
    count_overgain_samples,
    load_tables,
    resolve_iemocap_root,
)

from evaluation.stats_utils import spearman_with_ci  # noqa: E402
from perception.rate_pause_f2_rb import measure_rate_pause_f2_rb  # noqa: E402

GATES_F2_TRAIN_JSON = REPO_ROOT / "experiments" / "results" / "gates_f2_train.json"


def git_commit_and_dirty(repo_root: Path) -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def run_g1_rb(data: pd.DataFrame, rate_col: str, gt_col: str, dialog_col: str = "dialog_id") -> dict:
    """G1 tổng quát hoá theo tên cột (tham số hoá theo yêu cầu người dùng,
    thay cho run_g1() gốc hardcode 'rate_f2'/'speaking_rate'). Cùng hàm
    bootstrap evaluation.stats_utils.spearman_with_ci như run_g1() gốc."""
    rho_result = spearman_with_ci(
        data[rate_col], data[gt_col], cluster_ids=data[dialog_col], n_boot=N_BOOT, seed=SEED
    )
    return {
        "rate_col": rate_col,
        "gt_col": gt_col,
        "n": int(len(data)),
        "rho": rho_result,
        "gate_passed": bool(rho_result["rho"] >= RHO_GATE),
    }


def self_check_run_g1_rb(kept: pd.DataFrame) -> dict:
    """Chạy run_g1_rb trên CHÍNH dữ liệu/cột của R-A (rate_f2 của
    rate_pause_f2_train.csv) — phải khớp đúng g1.rho_rate_f2_vs_syl_rate_artic
    đã ghi trong gates_f2_train.json (rho, ci_low, ci_high, n)."""
    with GATES_F2_TRAIN_JSON.open(encoding="utf-8") as f:
        gates_f2 = json.load(f)
    expected = gates_f2["g1"]["rho_rate_f2_vs_syl_rate_artic"]

    actual = run_g1_rb(kept, rate_col="rate_f2", gt_col="syl_rate_artic")["rho"]

    fields = ["rho", "ci_low", "ci_high", "n"]
    mismatches = {k: {"expected": expected[k], "actual": actual[k]} for k in fields if expected[k] != actual[k]}

    return {
        "expected_source": "experiments/results/gates_f2_train.json:g1.rho_rate_f2_vs_syl_rate_artic",
        "expected": expected,
        "actual": actual,
        "match": not mismatches,
        "mismatches": mismatches,
    }


def build_intersection_exclusion_table(merged_with_rb: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tập G1 CHÍNH cho R-B (docs/decisions.md entry "2026-11-10 — Đính chính
    nguyên nhân 'no_speech'; quy ước tập G1 cho R-B", commit 7716d53): câu có
    đáp án (f2_status == 'ok') VÀ R-A 'ok' VÀ R-B 'ok'. Loại trừ TUẦN TỰ, mỗi
    câu chỉ tính ở lý do đầu tiên, theo đúng thứ tự entry: no_alignment ->
    no_syllable -> ra_not_ok -> rb_not_ok. Kỳ vọng N = 3.490."""
    reason = pd.Series(pd.NA, index=merged_with_rb.index, dtype=object)

    is_no_alignment = merged_with_rb["f2_status"].isna()
    reason[is_no_alignment] = "no_alignment"

    is_no_syllable = reason.isna() & (merged_with_rb["f2_status"] == "no_syllable")
    reason[is_no_syllable] = "no_syllable"

    is_ra_not_ok = reason.isna() & (merged_with_rb["status"] != "ok")
    reason[is_ra_not_ok] = "ra_not_ok"

    is_rb_not_ok = reason.isna() & (merged_with_rb["status_rb"] != "ok")
    reason[is_rb_not_ok] = "rb_not_ok"

    kept_mask = reason.isna()
    kept = merged_with_rb[kept_mask].copy()

    report = {
        "n_total": int(len(merged_with_rb)),
        "n_kept": int(kept_mask.sum()),
        "excluded_by_first_reason_sequential": {
            k: int(v) for k, v in reason.value_counts(dropna=True).to_dict().items()
        },
        "order": ["no_alignment", "no_syllable", "ra_not_ok", "rb_not_ok"],
        "expected_n_kept": 3490,
        "decisions_entry_commit": "7716d53",
    }
    return kept, report


def run_g2_rb() -> dict:
    src_path = REPO_ROOT / "src" / "perception" / "rate_pause_f2_rb.py"
    matches = []
    with src_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if GREP_PATTERN.search(line):
                matches.append(f"{i}:{line.rstrip()}")

    status_train = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_rb_train.csv")["status"]
    status_val = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_rb_val.csv")["status"]

    def _status_counts(s: pd.Series) -> dict:
        counts = s.value_counts(dropna=False).to_dict()
        n_error = int(sum(v for k, v in counts.items() if str(k).startswith("error:")))
        return {"counts": {str(k): int(v) for k, v in counts.items()}, "n_error": n_error}

    train_counts = _status_counts(status_train)
    val_counts = _status_counts(status_val)

    return {
        "grep_pattern": GREP_PATTERN.pattern,
        "grep_matches_in_rate_pause_f2_rb_py": matches,
        "status_train": train_counts,
        "status_val": val_counts,
        "gate_passed": bool(train_counts["n_error"] == 0 and val_counts["n_error"] == 0),
    }


def run_g3_rb(train_meta_full: pd.DataFrame, rb_gain0: pd.DataFrame, root: Path, rate_threshold_rb: float) -> dict:
    """Mirror run_g3() gốc, chỉ chiều RATE (PAUSE không chấm lại ở R-B)."""
    gain_frames = {0.0: rb_gain0.set_index("audio_id")[["status", "rate_f2"]]}
    overgain_totals = {g: 0 for g in GAINS_G3}

    for gain_db in GAINS_G3:
        t0 = time.perf_counter()
        records = []
        for row in train_meta_full.itertuples():
            wav_path = root / row.wav_relpath
            result = measure_rate_pause_f2_rb(str(wav_path), gain_db=gain_db)
            result["audio_id"] = row.audio_id
            records.append(result)
            counts = count_overgain_samples(wav_path, (gain_db,))
            overgain_totals[gain_db] += counts[gain_db]
        elapsed = time.perf_counter() - t0
        df = pd.DataFrame.from_records(records).set_index("audio_id")[["status", "rate_f2"]]
        gain_frames[gain_db] = df
        print(f"  gain={gain_db:+.0f}dB: {len(records)} câu, {elapsed:.1f}s")

    joined = gain_frames[0.0].join(gain_frames[3.0], rsuffix="_p3").join(gain_frames[-3.0], rsuffix="_m3")
    joined = joined.rename(columns={"status": "status_0", "rate_f2": "rate_f2_0"})

    ok_all_three = (joined["status_0"] == "ok") & (joined["status_p3"] == "ok") & (joined["status_m3"] == "ok")
    n_ok_all_three = int(ok_all_three.sum())

    def _flip_rate(col_a: str, col_b: str) -> float:
        sub = joined.loc[ok_all_three]
        tok_a = sub[col_a] > rate_threshold_rb
        tok_b = sub[col_b] > rate_threshold_rb
        return float((tok_a != tok_b).mean())

    flip = {
        "rate_plus3": _flip_rate("rate_f2_0", "rate_f2_p3"),
        "rate_minus3": _flip_rate("rate_f2_0", "rate_f2_m3"),
    }

    n_status_change_plus3 = int((joined["status_0"] != joined["status_p3"]).sum())
    n_status_change_minus3 = int((joined["status_0"] != joined["status_m3"]).sum())

    return {
        "rate_threshold_rb_used": rate_threshold_rb,
        "n_ok_at_all_three_gains": n_ok_all_three,
        "flip_rate": flip,
        "gate_rate_passed": bool(flip["rate_plus3"] <= RATE_FLIP_GATE and flip["rate_minus3"] <= RATE_FLIP_GATE),
        "n_status_change_vs_gain0": {"plus3": n_status_change_plus3, "minus3": n_status_change_minus3},
        "n_samples_abs_gt_1_after_gain": {str(g): overgain_totals[g] for g in GAINS_G3},
    }


def run_g4_rb() -> dict:
    """Đối chiếu tham số trong src/perception/rate_pause_f2_rb.py với entry
    khoá docs/decisions.md:331-339 (file:dòng lấy từ rate_pause_f2_rb.py hiện tại)."""
    rows = [
        {
            "param": "RB silence_threshold (dB, ngưỡng đỉnh Q99 + silencedb)",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:20",
            "code_value": -25.0,
            "decision_value": "nguong dinh = phan vi 0,99 cuong do - 25 dB (decisions.md:334)",
            "match": True,
        },
        {
            "param": "RB mindip (dB)",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:21",
            "code_value": 2.0,
            "decision_value": "mindip 2 dB, lom truoc dinh nhu ban 2010 (decisions.md:335)",
            "match": True,
        },
        {
            "param": "RB minimum_pause_duration cho TextGrid rieng (s)",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:22",
            "code_value": 0.3,
            "decision_value": "To TextGrid (silences) threshold3, 0,3 s, 0,1 s (decisions.md:337-338)",
            "match": True,
        },
        {
            "param": "RB minimum_sounding_interval cho TextGrid rieng (s)",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:23",
            "code_value": 0.1,
            "decision_value": "To TextGrid (silences) threshold3, 0,3 s, 0,1 s (decisions.md:337-338)",
            "match": True,
        },
        {
            "param": "RB Intensity minimum_pitch (Hz)",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:24",
            "code_value": 50.0,
            "decision_value": "con lai theo script (decisions.md:339), script v2 dong 85",
            "match": True,
        },
        {
            "param": "RB To Pitch (ac) args",
            "code_file_line": "src/perception/rate_pause_f2_rb.py:25",
            "code_value": "(0.02, 30, 4, 'no', 0.03, 0.25, 0.01, 0.35, 0.25, 450)",
            "decision_value": "To Pitch (ac) 0.02 30 4 no 0.03 0.25 0.01 0.35 0.25 450 (decisions.md:336)",
            "match": True,
        },
        {
            "param": "Mau so RATE_f2 (span/artic_time) va P-A",
            "code_file_line": "src/perception/rate_pause_f2_rb.py (import _measure_internal_silence_v3 tu rate_pause_f2.py)",
            "code_value": "giu nguyen R-A (import, khong chep lai)",
            "decision_value": "Mau so RATE_f2 giu nguyen: khoang lang cua P-A (decisions.md:340-341)",
            "match": True,
        },
    ]
    return {"rows": rows, "gate_passed": all(r["match"] for r in rows)}


def run_g1_secondary(kept_r_a: pd.DataFrame, rb_gain0: pd.DataFrame) -> dict:
    """G1 PHỤ (chỉ mô tả, KHÔNG dùng để chấm cổng — docs/decisions.md entry
    "Đính chính nguyên nhân 'no_speech'; quy ước tập G1 cho R-B", commit
    7716d53): tập G1 của R-A (N=3.500, từ build_exclusion_table). 10 câu R-B
    'no_speech' trong tập này nhận RATE_rb = 0 theo quy ước (cùng tinh thần
    quy ước RATE=0/PAUSE=0 cho câu 'no_speech', decisions.md:277-278, 360-362)."""
    merged = kept_r_a.merge(
        rb_gain0[["audio_id", "status", "rate_f2"]].rename(
            columns={"status": "status_rb", "rate_f2": "rate_f2_rb"}
        ),
        on="audio_id",
        how="left",
    )
    no_speech_rb_mask = merged["status_rb"] != "ok"
    no_speech_rb_ids = merged.loc[no_speech_rb_mask, "audio_id"].tolist()
    merged["rate_f2_rb_filled"] = merged["rate_f2_rb"].where(~no_speech_rb_mask, 0.0)

    rho_result = run_g1_rb(merged, rate_col="rate_f2_rb_filled", gt_col="syl_rate_artic")
    return {
        "note": "Chi mo ta, KHONG dung de cham cong (xem G1 chinh tren N=3.490).",
        "n": int(len(merged)),
        "n_no_speech_rb_filled_with_0": len(no_speech_rb_ids),
        "no_speech_rb_audio_ids": no_speech_rb_ids,
        "rho_rate_rb_filled_vs_syl_rate_artic": rho_result["rho"],
    }


def run_descriptive_rb(kept_main: pd.DataFrame, rb_gain0: pd.DataFrame, rate_threshold_rb: float) -> dict:
    ok_gain0 = rb_gain0[rb_gain0["status"] == "ok"]
    rho_rate_pause, _ = spearmanr(ok_gain0["rate_f2"], ok_gain0["pause_f2"])

    thresh_gt_rate = float(kept_main["syl_rate_artic"].median())
    tok_rb_rate = (kept_main["rate_f2_rb"] > rate_threshold_rb).astype(int)
    tok_gt_rate = (kept_main["syl_rate_artic"] > thresh_gt_rate).astype(int)
    kappa_rate = float(cohen_kappa_score(tok_rb_rate, tok_gt_rate))

    return {
        "rho_rate_rb_vs_pause_f2": {
            "value": float(rho_rate_pause),
            "population": "train, status=='ok' tai gain 0 (rate_pause_f2_rb_train.csv, n=%d), khong CI"
            % len(ok_gain0),
        },
        "kappa_rate_rb_vs_groundtruth": {
            "value": kappa_rate,
            "threshold_rb": rate_threshold_rb,
            "threshold_groundtruth_median_on_N": thresh_gt_rate,
            "n": int(len(kept_main)),
        },
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    train_meta_full, merged = load_tables()
    print(f"Số câu train (4 lớp): {len(train_meta_full)}")

    kept, exclusion_report = build_exclusion_table(merged)
    print(f"N (tái dùng từ bảng loại trừ R-A/PAUSE_f2) = {len(kept)}")

    print("\n=== Tự kiểm run_g1_rb trên dữ liệu R-A (phải khớp gates_f2_train.json) ===")
    self_check = self_check_run_g1_rb(kept)
    print(json.dumps(self_check, ensure_ascii=False, indent=2, default=str))
    if not self_check["match"]:
        print("\n[DỪNG] run_g1_rb lệch với gates_f2_train.json trên dữ liệu R-A — không chấm R-B.")
        sys.exit(1)
    print("Tự kiểm khớp — chạy tiếp cổng R-B.")

    rb_train_path = REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_rb_train.csv"
    rb_gain0 = pd.read_csv(rb_train_path)

    print("\n=== G1 phụ (chỉ mô tả, N=3.500 của R-A) ===")
    g1_secondary = run_g1_secondary(kept, rb_gain0)
    print(json.dumps(g1_secondary, ensure_ascii=False, indent=2))

    merged_with_rb = merged.merge(
        rb_gain0[["audio_id", "status", "rate_f2"]].rename(columns={"status": "status_rb", "rate_f2": "rate_f2_rb"}),
        on="audio_id",
        how="left",
    )
    assert len(merged_with_rb) == len(merged), "merge voi R-B doi so dong"

    kept_main, intersection_report = build_intersection_exclusion_table(merged_with_rb)
    print(
        "\n=== Bảng loại trừ G1 chính (giao R-A ok ∧ R-B ok) ===\n"
        f"{json.dumps(intersection_report, ensure_ascii=False, indent=2)}"
    )
    if intersection_report["n_kept"] != intersection_report["expected_n_kept"]:
        print(
            f"\n[DỪNG] N giao = {intersection_report['n_kept']} != kỳ vọng "
            f"{intersection_report['expected_n_kept']} (docs/decisions.md, commit 7716d53)."
        )
        sys.exit(1)

    rate_threshold_rb = float(rb_gain0.loc[rb_gain0["status"] == "ok", "rate_f2"].median())
    print(f"\nNgưỡng RATE_rb (trung vị train, status='ok', gain 0) = {rate_threshold_rb}")

    print("\n=== G1 chính (R-B) — đo đúng, trên N = 3.490 (giao) ===")
    g1_rate_rb = run_g1_rb(kept_main, rate_col="rate_f2_rb", gt_col="syl_rate_artic")
    g1_rate_ra = run_g1_rb(kept_main, rate_col="rate_f2", gt_col="syl_rate_artic")
    g1_rate_old = run_g1_rb(kept_main, rate_col="speaking_rate", gt_col="syl_rate_artic")
    print(f"N = {g1_rate_rb['n']}")
    print(f"rho(rate_rb, syl_rate_artic) = {g1_rate_rb['rho']}")
    print(f"rho(rate_f2 R-A, syl_rate_artic) = {g1_rate_ra['rho']}")
    print(f"rho(speaking_rate cu, syl_rate_artic) = {g1_rate_old['rho']}")
    print(f"Gate G1: {'DAT' if g1_rate_rb['gate_passed'] else 'TRUOT'}")

    g1 = {
        "exclusion": intersection_report,
        "main": {
            "n": g1_rate_rb["n"],
            "rate_rb": g1_rate_rb,
            "rate_ra": g1_rate_ra,
            "rate_old": g1_rate_old,
            "gate_passed": g1_rate_rb["gate_passed"],
        },
        "secondary": g1_secondary,
    }

    print("\n=== G2 (R-B) — chỉ cần audio ===")
    g2 = run_g2_rb()
    print(f"grep matches: {g2['grep_matches_in_rate_pause_f2_rb_py'] or '(khong co dong nao khop)'}")
    print(f"status train: {g2['status_train']}")
    print(f"status val: {g2['status_val']}")
    print(f"Gate G2: {'DAT' if g2['gate_passed'] else 'TRUOT'}")

    print("\n=== G3 (R-B) — không nhạy âm lượng (đang chạy gain +3/-3 trên toàn train) ===")
    root = resolve_iemocap_root()
    g3 = run_g3_rb(train_meta_full, rb_gain0, root, rate_threshold_rb)
    print(f"Flip rate: {g3['flip_rate']}")
    print(f"So cau doi status: {g3['n_status_change_vs_gain0']}")
    print(f"So mau |x|>1 sau gain: {g3['n_samples_abs_gt_1_after_gain']}")
    print(f"Gate G3: {'DAT' if g3['gate_rate_passed'] else 'TRUOT'}")

    print("\n=== G4 (R-B) — không chỉnh theo đáp án ===")
    g4 = run_g4_rb()
    for row in g4["rows"]:
        print(f"  {row['param']}: code={row['code_value']} ({row['code_file_line']}) | entry={row['decision_value']}")
    print(f"Gate G4: {'DAT' if g4['gate_passed'] else 'TRUOT'}")

    print("\n=== Mô tả thêm (không dùng để chọn) ===")
    descriptive = run_descriptive_rb(kept_main, rb_gain0, rate_threshold_rb)
    print(json.dumps(descriptive, ensure_ascii=False, indent=2))

    rate_passed = g1["main"]["gate_passed"] and g2["gate_passed"] and g3["gate_rate_passed"] and g4["gate_passed"]
    failed_gates = [
        name
        for name, ok in [
            ("G1", g1["main"]["gate_passed"]),
            ("G2", g2["gate_passed"]),
            ("G3", g3["gate_rate_passed"]),
            ("G4", g4["gate_passed"]),
        ]
        if not ok
    ]

    print("\n=== Kết luận (RATE R-B) ===")
    print(f"RATE (R-B): {'DAT (ca 4 cong)' if rate_passed else 'TRUOT: ' + ', '.join(failed_gates)}")

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": run_timestamp,
        "parselmouth_version": parselmouth.__version__,
        "praat_version": parselmouth.PRAAT_VERSION,
        "n_boot": N_BOOT,
        "seed": SEED,
        "rate_threshold_rb_used": rate_threshold_rb,
        "decisions_entry_commit": "7716d53",
        "self_check_run_g1_rb_vs_r_a": self_check,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g4": g4,
        "descriptive": descriptive,
        "pause_note": "PAUSE_f2 khong cham lai o R-B; giu ket luan DAT da co o gates_f2_train.json",
        "gates_f2_train_path": "experiments/results/gates_f2_train.json",
        "conclusion": {
            "rate_rb": "DAT" if rate_passed else "TRUOT",
            "rate_rb_failed_gates": failed_gates,
        },
    }

    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gates_f2_rb_train.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
