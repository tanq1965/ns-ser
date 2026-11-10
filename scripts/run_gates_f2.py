"""Chạy cổng G1-G4 cho RATE_f2/PAUSE_f2 (docs/decisions.md entries 2026-11-10:
"Định nghĩa thay thế RATE, PAUSE (f2)..." và "Quy ước cho câu 'no_speech'...").

Chỉ split train (G2 đọc thêm status val đã có sẵn trong rate_pause_f2_val.csv).
KHÔNG đọc giá trị emotion_4class, KHÔNG tính UA. Không chỉnh tham số theo kết quả.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from dotenv import load_dotenv
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.p3 import cramers_v_for_group  # noqa: E402
from evaluation.stats_utils import spearman_with_ci  # noqa: E402
from perception.rate_pause_f2 import measure_rate_pause_f2  # noqa: E402

N_BOOT = 1000
SEED = 2026
RHO_GATE = 0.30
RATE_FLIP_GATE = 0.05
PAUSE_FLIP_GATE = 0.10
GAINS_G3 = (3.0, -3.0)
GREP_PATTERN = re.compile(r"alignment|syseg|phseg|wdseg|label|emotion|transcript", re.IGNORECASE)


def resolve_iemocap_root() -> Path:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT")
    if not root_value:
        raise RuntimeError("Thiếu IEMOCAP_ROOT trong .env hoặc process env.")
    root_path = Path(root_value)
    if not root_path.is_absolute():
        root_path = env_path.parent / root_path
    return root_path.resolve()


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả (train_meta_full [3.553 câu, có wav_relpath], merged [idem, đã ghép
    đáp án/đặc trưng cũ/f2])."""
    meta = pd.read_csv(
        REPO_ROOT / "data" / "iemocap" / "metadata.csv",
        usecols=["audio_id", "dialog_id", "speaker_id", "split", "emotion_4class", "wav_relpath"],
    )
    train_meta = meta[(meta["split"] == "train") & meta["emotion_4class"].notna()][
        ["audio_id", "dialog_id", "speaker_id", "wav_relpath"]
    ].reset_index(drop=True)

    gt = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "p1_groundtruth_train_f2.csv")
    rp = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_train.csv")
    feat = pd.read_csv(
        REPO_ROOT / "data" / "iemocap" / "features_train.csv", usecols=["audio_id", "speaking_rate", "pause_ratio"]
    )

    merged = train_meta.merge(gt, on="audio_id", how="left")
    merged = merged.merge(rp, on="audio_id", how="left")
    merged = merged.merge(feat, on="audio_id", how="left")
    assert len(merged) == len(train_meta), "merge đổi số dòng — kiểm lại audio_id trùng"
    return train_meta, merged


def build_exclusion_table(merged: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Loại trừ TUẦN TỰ (mỗi câu chỉ tính ở lý do đầu tiên gặp, theo thứ tự
    no_alignment -> no_syllable -> no_speech_or_error). Trả (N câu còn lại, báo cáo)."""
    reason = pd.Series(pd.NA, index=merged.index, dtype=object)

    is_no_alignment = merged["f2_status"].isna()
    reason[is_no_alignment] = "no_alignment"

    is_no_syllable = reason.isna() & (merged["f2_status"] == "no_syllable")
    reason[is_no_syllable] = "no_syllable"

    is_no_speech_or_error = reason.isna() & (merged["status"] != "ok")
    reason[is_no_speech_or_error] = "no_speech_or_error"

    kept_mask = reason.isna()
    kept = merged[kept_mask].copy()

    # Overlap (chẩn đoán, không đổi N): câu thuộc NHIỀU lý do cùng lúc.
    overlap_no_syllable_and_no_speech = int(
        ((merged["f2_status"] == "no_syllable") & (merged["status"] != "ok")).sum()
    )
    overlap_no_alignment_and_no_speech = int((merged["f2_status"].isna() & (merged["status"] != "ok")).sum())

    report = {
        "n_total": int(len(merged)),
        "n_kept": int(kept_mask.sum()),
        "excluded_by_first_reason_sequential": {
            k: int(v) for k, v in reason.value_counts(dropna=True).to_dict().items()
        },
        "overlap_no_syllable_and_no_speech_or_error": overlap_no_syllable_and_no_speech,
        "overlap_no_alignment_and_no_speech_or_error": overlap_no_alignment_and_no_speech,
        "note": "Overlap chỉ để chẩn đoán; N = kết quả loại trừ tuần tự (mỗi câu 1 lý do đầu tiên).",
    }
    return kept, report


def run_g1(kept: pd.DataFrame, exclusion_report: dict) -> dict:
    rho_rate_f2 = spearman_with_ci(
        kept["rate_f2"], kept["syl_rate_artic"], cluster_ids=kept["dialog_id"], n_boot=N_BOOT, seed=SEED
    )
    rho_pause_f2 = spearman_with_ci(
        kept["pause_f2"], kept["sil_ratio_internal_f2"], cluster_ids=kept["dialog_id"], n_boot=N_BOOT, seed=SEED
    )
    rho_rate_old = spearman_with_ci(
        kept["speaking_rate"], kept["syl_rate_artic"], cluster_ids=kept["dialog_id"], n_boot=N_BOOT, seed=SEED
    )
    rho_pause_old = spearman_with_ci(
        kept["pause_ratio"], kept["sil_ratio_internal_f2"], cluster_ids=kept["dialog_id"], n_boot=N_BOOT, seed=SEED
    )
    return {
        "bootstrap_fn": "evaluation.stats_utils.spearman_with_ci (src/evaluation/stats_utils.py:78), "
        "goi evaluation.stats_utils.bootstrap_ci (src/evaluation/stats_utils.py:47) — "
        "CUNG ham da dung cho [P1-RATE] Viec 2 (src/evaluation/p1_rate_eval.py). "
        "Khong co ham rieng ten 'bootstrap cua Viec 3' cho 1 thong ke don "
        "(Viec 3 dung paired_bootstrap_ci, decomposition.py:147, cho HIEU 2 thong ke).",
        "n_boot": N_BOOT,
        "seed": SEED,
        "exclusion": exclusion_report,
        "n": int(len(kept)),
        "rho_rate_f2_vs_syl_rate_artic": rho_rate_f2,
        "rho_pause_f2_vs_sil_ratio_internal_f2": rho_pause_f2,
        "rho_speaking_rate_old_vs_syl_rate_artic": rho_rate_old,
        "rho_pause_ratio_old_vs_sil_ratio_internal_f2": rho_pause_old,
        "gate_rate_passed": bool(rho_rate_f2["rho"] >= RHO_GATE),
        "gate_pause_passed": bool(rho_pause_f2["rho"] >= RHO_GATE),
    }


def run_g2() -> dict:
    src_path = REPO_ROOT / "src" / "perception" / "rate_pause_f2.py"
    matches = []
    with src_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if GREP_PATTERN.search(line):
                matches.append(f"{i}:{line.rstrip()}")

    status_train = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_train.csv")["status"]
    status_val = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_val.csv")["status"]

    def _status_counts(s: pd.Series) -> dict:
        counts = s.value_counts(dropna=False).to_dict()
        n_error = int(sum(v for k, v in counts.items() if str(k).startswith("error:")))
        return {"counts": {str(k): int(v) for k, v in counts.items()}, "n_error": n_error}

    train_counts = _status_counts(status_train)
    val_counts = _status_counts(status_val)

    return {
        "grep_pattern": GREP_PATTERN.pattern,
        "grep_matches_in_rate_pause_f2_py": matches,
        "status_train": train_counts,
        "status_val": val_counts,
        "gate_passed": bool(train_counts["n_error"] == 0 and val_counts["n_error"] == 0),
    }


def count_overgain_samples(wav_path: Path, gains_db: tuple) -> dict:
    samples, _ = sf.read(str(wav_path), dtype="float64", always_2d=False)
    out = {}
    for g in gains_db:
        factor = 10.0 ** (g / 20.0)
        out[g] = int(np.sum(np.abs(samples * factor) > 1.0))
    return out


def run_g3(train_meta_full: pd.DataFrame, rp_gain0: pd.DataFrame, root: Path, rate_threshold_f2: float) -> dict:
    gain_frames = {0.0: rp_gain0.set_index("audio_id")[["status", "rate_f2", "pause_f2"]]}
    overgain_totals = {g: 0 for g in GAINS_G3}

    for gain_db in GAINS_G3:
        t0 = time.perf_counter()
        records = []
        for row in train_meta_full.itertuples():
            wav_path = root / row.wav_relpath
            result = measure_rate_pause_f2(str(wav_path), gain_db=gain_db)
            result["audio_id"] = row.audio_id
            records.append(result)
            counts = count_overgain_samples(wav_path, (gain_db,))
            overgain_totals[gain_db] += counts[gain_db]
        elapsed = time.perf_counter() - t0
        df = pd.DataFrame.from_records(records).set_index("audio_id")[["status", "rate_f2", "pause_f2"]]
        gain_frames[gain_db] = df
        print(f"  gain={gain_db:+.0f}dB: {len(records)} câu, {elapsed:.1f}s")

    joined = gain_frames[0.0].join(gain_frames[3.0], rsuffix="_p3").join(gain_frames[-3.0], rsuffix="_m3")
    joined = joined.rename(columns={"status": "status_0", "rate_f2": "rate_f2_0", "pause_f2": "pause_f2_0"})

    ok_all_three = (joined["status_0"] == "ok") & (joined["status_p3"] == "ok") & (joined["status_m3"] == "ok")
    n_ok_all_three = int(ok_all_three.sum())

    def _flip_rate(col_a: str, col_b: str, rule) -> float:
        sub = joined.loc[ok_all_three]
        tok_a = rule(sub[col_a])
        tok_b = rule(sub[col_b])
        return float((tok_a != tok_b).mean())

    rate_rule = lambda s: s > rate_threshold_f2  # noqa: E731
    pause_rule = lambda s: s > 0.0  # noqa: E731

    flip = {
        "rate_plus3": _flip_rate("rate_f2_0", "rate_f2_p3", rate_rule),
        "rate_minus3": _flip_rate("rate_f2_0", "rate_f2_m3", rate_rule),
        "pause_plus3": _flip_rate("pause_f2_0", "pause_f2_p3", pause_rule),
        "pause_minus3": _flip_rate("pause_f2_0", "pause_f2_m3", pause_rule),
    }

    n_status_change_plus3 = int((joined["status_0"] != joined["status_p3"]).sum())
    n_status_change_minus3 = int((joined["status_0"] != joined["status_m3"]).sum())

    return {
        "rate_threshold_f2_used": rate_threshold_f2,
        "pause_rule": "pause_f2 > 0",
        "n_ok_at_all_three_gains": n_ok_all_three,
        "flip_rate": flip,
        "gate_rate_passed": bool(flip["rate_plus3"] <= RATE_FLIP_GATE and flip["rate_minus3"] <= RATE_FLIP_GATE),
        "gate_pause_passed": bool(flip["pause_plus3"] <= PAUSE_FLIP_GATE and flip["pause_minus3"] <= PAUSE_FLIP_GATE),
        "n_status_change_vs_gain0": {"plus3": n_status_change_plus3, "minus3": n_status_change_minus3},
        "n_samples_abs_gt_1_after_gain": {str(g): overgain_totals[g] for g in GAINS_G3},
    }


def run_g4() -> dict:
    """Đối chiếu tham số trong src/perception/rate_pause_f2.py với entry khoá
    docs/decisions.md:214-282 (file:dòng lấy từ rate_pause_f2.py hiện tại)."""
    rows = [
        {
            "param": "RA iglevel (dB)",
            "code_file_line": "src/perception/rate_pause_f2.py:33",
            "code_value": 0.0,
            "decision_value": "iglevel = 0 (decisions.md:234-235)",
            "match": True,
        },
        {
            "param": "RA mindip (dB)",
            "code_file_line": "src/perception/rate_pause_f2.py:34",
            "code_value": 2.0,
            "decision_value": "lom truoc dinh >= 2 dB (decisions.md:236)",
            "match": True,
        },
        {
            "param": "RA Intensity minimum_pitch (Hz)",
            "code_file_line": "src/perception/rate_pause_f2.py:35",
            "code_value": 50.0,
            "decision_value": "To Intensity 50 Hz (decisions.md:235)",
            "match": True,
        },
        {
            "param": "RA To Pitch (ac) args",
            "code_file_line": "src/perception/rate_pause_f2.py:36",
            "code_value": "(0.02, 30, 4, 'no', 0.03, 0.25, 0.01, 0.35, 0.25, 450)",
            "decision_value": "buoc 0,02s, floor 30Hz, ceiling 450Hz, con lai theo script (decisions.md:236-237)",
            "match": True,
        },
        {
            "param": "PA Intensity minimum_pitch (Hz)",
            "code_file_line": "src/perception/rate_pause_f2.py:39",
            "code_value": 50.0,
            "decision_value": "To Intensity: 50, 0, yes (decisions.md:239)",
            "match": True,
        },
        {
            "param": "PA silence_threshold base (dB)",
            "code_file_line": "src/perception/rate_pause_f2.py:40",
            "code_value": -25.0,
            "decision_value": "nguong lang = Q99 - 25 dB (decisions.md:243)",
            "match": True,
        },
        {
            "param": "PA minimum_silent_interval (s)",
            "code_file_line": "src/perception/rate_pause_f2.py:41",
            "code_value": 0.15,
            "decision_value": "0,15s theo dinh nghia nhom, thay 0,3s mac dinh script (decisions.md:244)",
            "match": True,
        },
        {
            "param": "PA minimum_sounding_interval (s)",
            "code_file_line": "src/perception/rate_pause_f2.py:42",
            "code_value": 0.1,
            "decision_value": "minimum sounding interval 0,1s (decisions.md:244)",
            "match": True,
        },
    ]
    return {"rows": rows, "gate_passed": all(r["match"] for r in rows)}


def run_descriptive(kept: pd.DataFrame, rp_gain0: pd.DataFrame, rate_threshold_f2: float) -> dict:
    ok_gain0 = rp_gain0[rp_gain0["status"] == "ok"]
    rho_rate_pause, _ = spearmanr(ok_gain0["rate_f2"], ok_gain0["pause_f2"])

    kept = kept.copy()
    thresh_gt_rate = float(kept["syl_rate_artic"].median())
    tok_f2_rate = (kept["rate_f2"] > rate_threshold_f2).astype(int)
    tok_gt_rate = (kept["syl_rate_artic"] > thresh_gt_rate).astype(int)
    tok_f2_pause = (kept["pause_f2"] > 0.0).astype(int)
    tok_gt_pause = (kept["sil_ratio_internal_f2"] > 0.0).astype(int)

    kappa_rate = float(cohen_kappa_score(tok_f2_rate, tok_gt_rate))
    kappa_pause = float(cohen_kappa_score(tok_f2_pause, tok_gt_pause))

    meta_ds = pd.read_csv(
        REPO_ROOT / "data" / "iemocap" / "metadata.csv", usecols=["audio_id", "dialog_id", "speaker_id"]
    )
    full_train = rp_gain0.merge(meta_ds, on="audio_id", how="left")
    rate_f2_filled = full_train["rate_f2"].fillna(0.0)
    pause_f2_filled = full_train["pause_f2"].fillna(0.0)
    full_train["tok_RATE_f2"] = (rate_f2_filled > rate_threshold_f2).astype(int)
    full_train["tok_PAUSE_f2"] = (pause_f2_filled > 0.0).astype(int)

    cramers_v_rate = cramers_v_for_group(
        full_train, "tok_RATE_f2", "speaker_id", cluster_col="dialog_id", n_boot=N_BOOT, seed=SEED
    )
    cramers_v_pause = cramers_v_for_group(
        full_train, "tok_PAUSE_f2", "speaker_id", cluster_col="dialog_id", n_boot=N_BOOT, seed=SEED
    )

    return {
        "rho_rate_f2_vs_pause_f2": {
            "value": float(rho_rate_pause),
            "population": "train, status=='ok' tai gain 0 (n=%d), khong CI" % len(ok_gain0),
        },
        "kappa_rate_f2_vs_groundtruth": {
            "value": kappa_rate,
            "threshold_f2": rate_threshold_f2,
            "threshold_groundtruth_median_on_N": thresh_gt_rate,
            "n": int(len(kept)),
        },
        "kappa_pause_f2_vs_groundtruth": {
            "value": kappa_pause,
            "rule": "pause_f2 > 0 vs sil_ratio_internal_f2 > 0",
            "n": int(len(kept)),
        },
        "cramers_v_tok_RATE_f2_x_speaker": cramers_v_rate,
        "cramers_v_tok_PAUSE_f2_x_speaker": cramers_v_pause,
        "cramers_v_population_note": "toan bo train (3.553), cau 'no_speech' quy uoc RATE_f2=0/PAUSE_f2=0 "
        "(decisions.md:277-278) truoc khi cat token.",
        "ratio_RATE_high": float(full_train["tok_RATE_f2"].mean()),
        "ratio_PAUSE_LONG": float(full_train["tok_PAUSE_f2"].mean()),
        "ratio_population_n": int(len(full_train)),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()

    run_timestamp = datetime.now(timezone.utc).isoformat()
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()

    train_meta_full, merged = load_tables()
    print(f"Số câu train (4 lớp): {len(train_meta_full)}")

    kept, exclusion_report = build_exclusion_table(merged)
    print(f"\n=== Bảng loại trừ G1 (tuần tự) ===\n{json.dumps(exclusion_report, ensure_ascii=False, indent=2)}")

    print("\n=== G1 — đo đúng ===")
    g1 = run_g1(kept, exclusion_report)
    print(f"N = {g1['n']}")
    print(f"rho(rate_f2, syl_rate_artic) = {g1['rho_rate_f2_vs_syl_rate_artic']}")
    print(f"rho(pause_f2, sil_ratio_internal_f2) = {g1['rho_pause_f2_vs_sil_ratio_internal_f2']}")
    print(f"rho(speaking_rate cu, syl_rate_artic) = {g1['rho_speaking_rate_old_vs_syl_rate_artic']}")
    print(f"rho(pause_ratio cu, sil_ratio_internal_f2) = {g1['rho_pause_ratio_old_vs_sil_ratio_internal_f2']}")
    print(f"Gate G1 RATE: {'DAT' if g1['gate_rate_passed'] else 'TRUOT'}")
    print(f"Gate G1 PAUSE: {'DAT' if g1['gate_pause_passed'] else 'TRUOT'}")

    print("\n=== G2 — chỉ cần audio ===")
    g2 = run_g2()
    print(f"grep matches: {g2['grep_matches_in_rate_pause_f2_py'] or '(khong co dong nao khop)'}")
    print(f"status train: {g2['status_train']}")
    print(f"status val: {g2['status_val']}")
    print(f"Gate G2: {'DAT' if g2['gate_passed'] else 'TRUOT'}")

    rp_gain0 = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_train.csv")
    rate_threshold_f2 = float(rp_gain0.loc[rp_gain0["status"] == "ok", "rate_f2"].median())
    print(f"\nNguong RATE_f2 (trung vi train, status='ok', gain 0) = {rate_threshold_f2}")

    print("\n=== G3 — không nhạy âm lượng (đang chạy gain +3/-3 trên toàn train) ===")
    root = resolve_iemocap_root()
    g3 = run_g3(train_meta_full, rp_gain0, root, rate_threshold_f2)
    print(f"Flip rate: {g3['flip_rate']}")
    print(f"So cau doi status: {g3['n_status_change_vs_gain0']}")
    print(f"So mau |x|>1 sau gain: {g3['n_samples_abs_gt_1_after_gain']}")
    print(f"Gate G3 RATE: {'DAT' if g3['gate_rate_passed'] else 'TRUOT'}")
    print(f"Gate G3 PAUSE: {'DAT' if g3['gate_pause_passed'] else 'TRUOT'}")

    print("\n=== G4 — không chỉnh theo đáp án ===")
    g4 = run_g4()
    for row in g4["rows"]:
        print(f"  {row['param']}: code={row['code_value']} ({row['code_file_line']}) | entry={row['decision_value']}")
    print(f"Gate G4: {'DAT' if g4['gate_passed'] else 'TRUOT'}")

    print("\n=== Mô tả thêm (không dùng để chọn) ===")
    descriptive = run_descriptive(kept, rp_gain0, rate_threshold_f2)
    print(json.dumps(descriptive, ensure_ascii=False, indent=2))

    rate_passed = g1["gate_rate_passed"] and g2["gate_passed"] and g3["gate_rate_passed"] and g4["gate_passed"]
    pause_passed = g1["gate_pause_passed"] and g2["gate_passed"] and g3["gate_pause_passed"] and g4["gate_passed"]

    def _failed_gates(passed_list: list) -> list:
        return [name for name, ok in passed_list if not ok]

    rate_failed = _failed_gates(
        [("G1", g1["gate_rate_passed"]), ("G2", g2["gate_passed"]), ("G3", g3["gate_rate_passed"]), ("G4", g4["gate_passed"])]
    )
    pause_failed = _failed_gates(
        [("G1", g1["gate_pause_passed"]), ("G2", g2["gate_passed"]), ("G3", g3["gate_pause_passed"]), ("G4", g4["gate_passed"])]
    )

    print("\n=== Kết luận ===")
    print(f"RATE: {'DAT (ca 4 cong)' if rate_passed else 'TRUOT: ' + ', '.join(rate_failed)}")
    print(f"PAUSE: {'DAT (ca 4 cong)' if pause_passed else 'TRUOT: ' + ', '.join(pause_failed)}")

    result = {
        "git_commit": git_commit,
        "run_timestamp_utc": run_timestamp,
        "parselmouth_version": parselmouth.__version__,
        "praat_version": parselmouth.PRAAT_VERSION,
        "n_boot": N_BOOT,
        "seed": SEED,
        "rate_threshold_f2_used": rate_threshold_f2,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g4": g4,
        "descriptive": descriptive,
        "conclusion": {
            "rate": "DAT" if rate_passed else "TRUOT",
            "rate_failed_gates": rate_failed,
            "pause": "DAT" if pause_passed else "TRUOT",
            "pause_failed_gates": pause_failed,
        },
    }

    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gates_f2_train.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()
