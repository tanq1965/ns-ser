"""Luật v2 'làm mịn' — Nấc 0 (docs/decisions.md entry "2026-11-17 — Luật v2
'làm mịn': nấc 0 (nền) và nấc 1 (luật nhiều mức)", dòng 539-564, mục nấc 0
dòng 543-546).

Token nấc 0 = RATE_FAST từ rate_sylber, PAUSE_LONG từ pause_f2 (quy tắc dự
phòng >0 vì trung vị train = 0), F0_HIGH/ENERGY_HIGH như cũ — CHÍNH LÀ
data/iemocap/features_{train,val}_sylber.csv đã có sẵn (không trích lại).

Tái dùng qua import, KHÔNG sửa: evaluation.decomposition (cells_c16, cells_c4,
infer_labels, c4_mapping_with_fallback, c16_mapping_with_fallback,
apply_mapping, ua_score, run_decomposition, DIMENSIONS), evaluation.features
(load_feature_table), evaluation.prereg_gate (require_prereg_commit),
evaluation.x_rule (run_5fold_x_rule, per_speaker_thresholds,
tokens_from_speaker_thresholds, global_median_thresholds,
X_ACTIVATED_DIMENSIONS, DIMENSION_TO_RAW_COL), knowledge.kg (load_kg).

Luồng:
1. 5 fold [X] (run_5fold_x_rule) trên token mới — CHỈ BÁO, quyết định theo
   n_wins >= 4/5 (prereg dòng 69).
2. Bản "global": dùng nguyên tok_F0/tok_ENERGY/tok_RATE/tok_PAUSE đã có sẵn
   trong CSV (đều tính theo ngưỡng toàn cục). PHẢI tái lập đúng
   experiments/runs/run_20261110T135310Z/viec3_sylber.json:decomposition.ua_val
   tới 1e-12 — lệch thì DỪNG (token F0/ENERGY/RATE/PAUSE không đổi so với lần
   chạy đó, chỉ đổi code refactor nên phải trùng tuyệt đối).
3. Nếu 5 fold thắng >=4/5: xây token F0/ENERGY theo ngưỡng riêng người nói
   (fit trên TOÀN BỘ train, person_speaker_thresholds/tokens_from_speaker_thresholds),
   RATE/PAUSE giữ nguyên (X_ACTIVATED_DIMENSIONS chỉ có F0, ENERGY) — chạy
   decomposition lần 2 cho bản này = mốc B0. Nếu không thắng: B0 = bản global.
4. Ghi dự đoán từng câu (audio_id, dialog_id, split, emotion_4class, 4 token,
   k, pred C16/C4/infer) cho CẢ train (in-sample) và val, của bản B0.
5. Bảng chẩn đoán CHỈ TRÊN TRAIN: (i) k x PAUSE x lớp; (ii) trong nhóm k=3 và
   k>=2: tertile ENERGY x lớp — tertile theo TỪNG SPEAKER nếu B0 dùng ngưỡng
   riêng người nói (khớp ngưỡng F0/ENERGY đã áp), tertile TOÀN CỤC nếu không.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evaluation.decomposition import (  # noqa: E402
    DIMENSIONS,
    apply_mapping,
    c16_mapping_with_fallback,
    c4_mapping_with_fallback,
    cells_c16,
    cells_c4,
    infer_labels,
    run_decomposition,
    ua_score,
)
from evaluation.features import load_feature_table  # noqa: E402
from evaluation.prereg_gate import require_prereg_commit  # noqa: E402
from evaluation.x_rule import (  # noqa: E402
    DIMENSION_TO_RAW_COL,
    X_ACTIVATED_DIMENSIONS,
    global_median_thresholds,
    per_speaker_thresholds,
    run_5fold_x_rule,
    tokens_from_speaker_thresholds,
)
from knowledge.kg import load_kg  # noqa: E402

PREV_SYLBER_JSON = REPO_ROOT / "experiments" / "runs" / "run_20261110T135310Z" / "viec3_sylber.json"
REPRO_TOLERANCE = 1e-12
TOK_COLS = {"F0": "tok_F0", "ENERGY": "tok_ENERGY", "RATE": "tok_RATE", "PAUSE": "tok_PAUSE"}


def git_commit_and_dirty(repo_root: Path) -> Tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root).decode().strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root).decode()
    dirty = any(
        line[3:].strip().endswith((".py", ".yaml", ".yml")) for line in status.splitlines() if line.strip()
    )
    return commit, dirty


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_tokens_df(df: pd.DataFrame, overrides: Optional[Dict[str, pd.Series]] = None) -> pd.DataFrame:
    """Đổi tên tok_F0/tok_ENERGY/tok_RATE/tok_PAUSE -> F0/ENERGY/RATE/PAUSE
    (khớp evaluation.decomposition.run_decomposition:183-185). `overrides`
    (nếu có) thay giá trị 1 hoặc nhiều chiều bằng Series mới (dùng cho token
    theo người nói), không đổi tên cột."""
    tokens = df.rename(columns={v: k for k, v in TOK_COLS.items()})[DIMENSIONS].copy()
    if overrides:
        for dim, series in overrides.items():
            tokens[dim] = series.to_numpy()
    return tokens


def check_pause_fallback_rule(df_train: pd.DataFrame) -> dict:
    """Xác nhận tiền đề quy tắc dự phòng PAUSE (nấc 0, decisions.md:544): nếu
    trung vị train pause_ratio = 0 thì PAUSE_LONG <=> pause_ratio > 0. KHÔNG tự
    chọn quy tắc — chỉ xác nhận cột tok_PAUSE đã có khớp đúng quy tắc tương ứng
    với trung vị thực tế (dự phòng nếu median=0, >=median nếu không)."""
    median = float(df_train["pause_ratio"].median())
    if median == 0.0:
        rule = ">0 (du phong, trung vi train = 0)"
        expected = (df_train["pause_ratio"] > 0.0).astype(int)
    else:
        rule = f">= trung vi ({median})"
        expected = (df_train["pause_ratio"] >= median).astype(int)
    mismatch_mask = expected.to_numpy() != df_train["tok_PAUSE"].astype(int).to_numpy()
    return {
        "train_median_pause_ratio": median,
        "rule_applied": rule,
        "n_mismatch": int(mismatch_mask.sum()),
        "n_total": len(df_train),
    }


def check_source_columns(
    df_feat: pd.DataFrame, df_rate_sylber: pd.DataFrame, df_rate_pause_f2: pd.DataFrame, tol: float = 1e-9
) -> dict:
    """Kiểm nguồn cột (bổ sung 2): ghép theo audio_id, xác nhận
    features.speaking_rate == rate_sylber.rate (status='ok', dung sai làm
    tròn float; status khác 'ok' -> speaking_rate phải đúng 0.0) và
    features.pause_ratio == rate_pause_f2.pause_f2 (cùng quy ước). Trả báo
    cáo số dòng khớp/lệch mỗi nhóm — KHÔNG raise, để gọi được từ cả script
    lẫn test."""
    m = df_feat[["audio_id", "speaking_rate", "pause_ratio"]].merge(
        df_rate_sylber[["audio_id", "rate", "status"]].rename(columns={"status": "status_sy", "rate": "rate_sy"}),
        on="audio_id",
        how="left",
    )
    m = m.merge(
        df_rate_pause_f2[["audio_id", "pause_f2", "status"]].rename(
            columns={"status": "status_ra", "pause_f2": "pause_f2_ra"}
        ),
        on="audio_id",
        how="left",
    )

    ok_sy = m["status_sy"] == "ok"
    rate_ok_match = np.isclose(m.loc[ok_sy, "speaking_rate"], m.loc[ok_sy, "rate_sy"], atol=tol, rtol=0)
    rate_notok_match = m.loc[~ok_sy, "speaking_rate"] == 0.0

    ok_ra = m["status_ra"] == "ok"
    pause_ok_match = np.isclose(m.loc[ok_ra, "pause_ratio"], m.loc[ok_ra, "pause_f2_ra"], atol=tol, rtol=0)
    pause_notok_match = m.loc[~ok_ra, "pause_ratio"] == 0.0

    return {
        "n_total": int(len(m)),
        "speaking_rate_vs_rate_sylber": {
            "n_ok_status": int(ok_sy.sum()),
            "n_ok_match": int(rate_ok_match.sum()),
            "n_ok_mismatch": int((~rate_ok_match).sum()),
            "n_notok_status": int((~ok_sy).sum()),
            "n_notok_eq_zero": int(rate_notok_match.sum()),
            "n_notok_mismatch": int((~rate_notok_match).sum()),
        },
        "pause_ratio_vs_pause_f2": {
            "n_ok_status": int(ok_ra.sum()),
            "n_ok_match": int(pause_ok_match.sum()),
            "n_ok_mismatch": int((~pause_ok_match).sum()),
            "n_notok_status": int((~ok_ra).sum()),
            "n_notok_eq_zero": int(pause_notok_match.sum()),
            "n_notok_mismatch": int((~pause_notok_match).sum()),
        },
    }


def build_predictions_df(
    df_split: pd.DataFrame, tokens: pd.DataFrame, pred_c16: pd.Series, pred_c4: pd.Series, pred_infer: pd.Series, split_name: str
) -> pd.DataFrame:
    """audio_id (không đổi tên, bổ sung 5) là khoá. k = số token cao trong
    {F0,ENERGY,RATE} (nấc 1, decisions.md:548) — KHÔNG tính PAUSE."""
    k = tokens[["F0", "ENERGY", "RATE"]].sum(axis=1).astype(int)
    return pd.DataFrame(
        {
            "audio_id": df_split["audio_id"].to_numpy(),
            "dialog_id": df_split["dialog_id"].to_numpy(),
            "split": split_name,
            "emotion_4class": df_split["emotion_4class"].to_numpy(),
            "tok_F0": tokens["F0"].to_numpy(),
            "tok_ENERGY": tokens["ENERGY"].to_numpy(),
            "tok_RATE": tokens["RATE"].to_numpy(),
            "tok_PAUSE": tokens["PAUSE"].to_numpy(),
            "k": k.to_numpy(),
            "pred_C16": pred_c16.to_numpy(),
            "pred_C4": pred_c4.to_numpy(),
            "pred_infer": pred_infer.to_numpy(),
        }
    )


def predict_all(
    tokens_train: pd.DataFrame, labels_train: pd.Series, tokens_val: pd.DataFrame, kg
) -> Tuple[dict, dict, dict]:
    """Mirror evaluation.decomposition.run_decomposition:189-199 — tái dùng
    đúng các hàm đó để lấy dự đoán TỪNG DÒNG (run_decomposition không trả cái
    này, chỉ trả UA/recall tổng hợp)."""
    c4_map = c4_mapping_with_fallback(tokens_train, labels_train, kg)
    c16_map = c16_mapping_with_fallback(tokens_train, labels_train, c4_map)

    def _predict(tokens: pd.DataFrame) -> dict:
        return {
            "c16": apply_mapping(cells_c16(tokens), c16_map),
            "c4": apply_mapping(cells_c4(tokens), c4_map),
            "infer": infer_labels(tokens, kg),
        }

    return {"train": _predict(tokens_train), "val": _predict(tokens_val)}, c4_map, c16_map


class TertileSplitError(RuntimeError):
    """Không chia được đúng 3 nhóm tertile (cạnh phân vị trùng nhau) — theo
    bổ sung 1, KHÔNG dùng duplicates='drop' để lặng lẽ gộp nhóm, phải DỪNG."""


def tertile_labels_global(energy: pd.Series) -> pd.Series:
    """Tertile trên TOÀN BỘ energy đưa vào (không giới hạn trong nhóm k nào —
    gọi hàm này với energy của CẢ train trước khi lọc theo k)."""
    try:
        labels = pd.qcut(energy, 3, labels=["LOW", "MID", "HIGH"])
    except ValueError as exc:
        raise TertileSplitError(f"Không chia được 3 tertile toàn cục (cạnh phân vị trùng nhau): {exc}") from exc
    if labels.value_counts().reindex(["LOW", "MID", "HIGH"], fill_value=0).min() == 0:
        raise TertileSplitError("Tertile toàn cục không có đủ 3 nhóm khác trống.")
    return labels


def tertile_labels_per_speaker(df: pd.DataFrame, energy_col: str = "energy_mean", speaker_col: str = "speaker_id") -> pd.Series:
    """Tertile RIÊNG từng speaker, trên TOÀN BỘ câu train của speaker đó
    (không giới hạn trong nhóm k nào). Speaker nào không chia được đúng 3
    nhóm -> raise TertileSplitError (không lặng lẽ gộp nhóm)."""
    parts = []
    for speaker, group in df.groupby(speaker_col):
        try:
            labels = pd.qcut(group[energy_col], 3, labels=["LOW", "MID", "HIGH"])
        except ValueError as exc:
            raise TertileSplitError(
                f"Speaker {speaker!r}: không chia được 3 tertile (cạnh phân vị trùng nhau, n={len(group)}): {exc}"
            ) from exc
        if labels.value_counts().reindex(["LOW", "MID", "HIGH"], fill_value=0).min() == 0:
            raise TertileSplitError(f"Speaker {speaker!r}: tertile không có đủ 3 nhóm khác trống (n={len(group)}).")
        parts.append(labels)
    return pd.concat(parts).reindex(df.index)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/configs/rule_v2_n0.yaml")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    config = load_config(REPO_ROOT / args.config)
    commit_hash = require_prereg_commit(REPO_ROOT)
    git_commit, git_dirty = git_commit_and_dirty(REPO_ROOT)
    if git_dirty:
        print("CẢNH BÁO: git_dirty=True — có file .py/.yaml chưa commit lúc chạy.")

    kg = load_kg(str(REPO_ROOT / config["kg_path"]))

    train_path = REPO_ROOT / config["iemocap"]["features_train_path"]
    val_path = REPO_ROOT / config["iemocap"]["features_val_path"]
    df_train = load_feature_table(train_path)
    df_train = df_train[df_train["split"] == "train"].reset_index(drop=True)
    df_val = load_feature_table(val_path)
    df_val = df_val[df_val["split"] == "val"].reset_index(drop=True)

    print(f"prereg_commit = {commit_hash}")
    print(f"Số câu train: {len(df_train)}, val: {len(df_val)}")

    print("\n=== Kiểm quy tắc dự phòng PAUSE ===")
    pause_check = check_pause_fallback_rule(df_train)
    print(json.dumps(pause_check, ensure_ascii=False, indent=2))
    if pause_check["n_mismatch"] > 0:
        print("\n[DỪNG] tok_PAUSE không khớp quy tắc dự phòng đã xác nhận.")
        sys.exit(1)

    print("\n=== Kiểm nguồn cột (speaking_rate/pause_ratio) ===")
    rate_sylber_train = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_sylber_train.csv")
    rate_pause_f2_train = pd.read_csv(REPO_ROOT / "data" / "iemocap" / "rate_pause_f2_train.csv")
    source_check_train = check_source_columns(df_train, rate_sylber_train, rate_pause_f2_train)
    print(json.dumps(source_check_train, ensure_ascii=False, indent=2))

    print("\n=== 5 fold [X] trên token mới ===")
    x_rule_5fold = run_5fold_x_rule(df_train, kg, n_folds=config["n_folds"], seed=config["seed"])
    print(f"n_folds_per_speaker_wins = {x_rule_5fold['n_folds_per_speaker_wins']}")
    print(f"would_adopt_per_speaker = {x_rule_5fold['would_adopt_per_speaker']}")
    adopt_per_speaker = bool(x_rule_5fold["would_adopt_per_speaker"])

    print("\n=== Bản 'global' (token nguyên trong CSV) — kiểm tái lập ===")
    decomposition_global = run_decomposition(df_train, df_val, kg, n_boot=config["n_bootstrap"], seed=config["seed"])
    with PREV_SYLBER_JSON.open(encoding="utf-8") as f:
        prev = json.load(f)
    prev_ua_val = prev["decomposition"]["ua_val"]
    repro_diffs = {k: abs(decomposition_global["ua_val"][k] - prev_ua_val[k]) for k in prev_ua_val}
    repro_ok = all(v <= REPRO_TOLERANCE for v in repro_diffs.values())
    print(f"ua_val (global, lần này)         C16={decomposition_global['ua_val']['C16']}, "
          f"C4={decomposition_global['ua_val']['C4']}, infer={decomposition_global['ua_val']['infer']}")
    print(f"ua_val (viec3_sylber.json đã lưu) C16={prev_ua_val['C16']}, "
          f"C4={prev_ua_val['C4']}, infer={prev_ua_val['infer']}")
    print(f"lệch tuyệt đối = {repro_diffs} (ngưỡng {REPRO_TOLERANCE})")
    print(f"Kiểm tái lập: {'ĐẠT' if repro_ok else 'LỆCH'}")
    if not repro_ok:
        print("\n[DỪNG] bản global không tái lập đúng viec3_sylber.json trong 1e-12.")
        sys.exit(1)

    if adopt_per_speaker:
        print("\n=== 5 fold thắng >=4/5 — xây token F0/ENERGY theo người nói (fit toàn bộ train) ===")
        speaker_cols = [DIMENSION_TO_RAW_COL[dim] for dim in X_ACTIVATED_DIMENSIONS]
        global_thr = global_median_thresholds(df_train, speaker_cols)
        speaker_thr = per_speaker_thresholds(df_train, speaker_cols)
        overrides_train = {
            dim: tokens_from_speaker_thresholds(df_train, DIMENSION_TO_RAW_COL[dim], speaker_thr, global_thr[DIMENSION_TO_RAW_COL[dim]])
            for dim in X_ACTIVATED_DIMENSIONS
        }
        overrides_val = {
            dim: tokens_from_speaker_thresholds(df_val, DIMENSION_TO_RAW_COL[dim], speaker_thr, global_thr[DIMENSION_TO_RAW_COL[dim]])
            for dim in X_ACTIVATED_DIMENSIONS
        }
        df_train_b0 = df_train.copy()
        df_val_b0 = df_val.copy()
        for dim in X_ACTIVATED_DIMENSIONS:
            df_train_b0[TOK_COLS[dim]] = overrides_train[dim].to_numpy()
            df_val_b0[TOK_COLS[dim]] = overrides_val[dim].to_numpy()
        decomposition_b0 = run_decomposition(df_train_b0, df_val_b0, kg, n_boot=config["n_bootstrap"], seed=config["seed"])
        chosen = "per_speaker"
    else:
        print("\n=== 5 fold không thắng >=4/5 — B0 = bản global ===")
        df_train_b0, df_val_b0 = df_train, df_val
        decomposition_b0 = decomposition_global
        chosen = "global"

    print(f"\n=== B0 ({chosen}) ===")
    print(f"ua_val B0 = {decomposition_b0['ua_val']}")

    print("\n=== Tỉ lệ token cao / PAUSE_LONG (train, val) ===")
    token_ratios = {}
    for name, df_split in (("train", df_train_b0), ("val", df_val_b0)):
        token_ratios[name] = {
            "F0_HIGH": float(df_split["tok_F0"].mean()),
            "ENERGY_HIGH": float(df_split["tok_ENERGY"].mean()),
            "RATE_FAST": float(df_split["tok_RATE"].mean()),
            "PAUSE_LONG": float(df_split["tok_PAUSE"].mean()),
        }
        print(f"{name}: {token_ratios[name]}")

    override_diff = None
    if adopt_per_speaker:
        override_diff = {}
        for name, df_old, df_new in (("train", df_train, df_train_b0), ("val", df_val, df_val_b0)):
            override_diff[name] = {
                "n_tok_F0_changed": int((df_old["tok_F0"].to_numpy() != df_new["tok_F0"].to_numpy()).sum()),
                "n_tok_ENERGY_changed": int((df_old["tok_ENERGY"].to_numpy() != df_new["tok_ENERGY"].to_numpy()).sum()),
                "n_total": int(len(df_old)),
            }
        print("\n=== Số câu đổi tok_F0/tok_ENERGY (global -> per_speaker) ===")
        print(json.dumps(override_diff, ensure_ascii=False, indent=2))

    tokens_train_b0 = build_tokens_df(df_train_b0)
    tokens_val_b0 = build_tokens_df(df_val_b0)
    labels_train_b0 = df_train_b0["emotion_4class"]

    preds, c4_map, c16_map = predict_all(tokens_train_b0, labels_train_b0, tokens_val_b0, kg)

    ua_check_train = ua_score(labels_train_b0, preds["train"]["c16"])
    ua_check_val = ua_score(df_val_b0["emotion_4class"], preds["val"]["c16"])
    print(
        "Tự kiểm dự đoán từng dòng (C16) khớp run_decomposition: "
        f"train {ua_check_train} vs {decomposition_b0['ua_train']['C16']}, "
        f"val {ua_check_val} vs {decomposition_b0['ua_val']['C16']}"
    )
    assert abs(ua_check_train - decomposition_b0["ua_train"]["C16"]) < 1e-12
    assert abs(ua_check_val - decomposition_b0["ua_val"]["C16"]) < 1e-12

    pred_train_df = build_predictions_df(
        df_train_b0, tokens_train_b0, preds["train"]["c16"], preds["train"]["c4"], preds["train"]["infer"], "train"
    )
    pred_val_df = build_predictions_df(
        df_val_b0, tokens_val_b0, preds["val"]["c16"], preds["val"]["c4"], preds["val"]["infer"], "val"
    )

    print("\n=== Bảng chẩn đoán (i): k x PAUSE x lớp (TRAIN) ===")
    diag_i = pd.crosstab([pred_train_df["k"], pred_train_df["tok_PAUSE"]], pred_train_df["emotion_4class"])
    print(diag_i.to_string())

    print("\n=== Bảng chẩn đoán (ii): tertile ENERGY x lớp trong k=3 và k>=2 (TRAIN) ===")
    print("Ngưỡng tertile tính trên TOÀN BỘ câu train trước, rồi mới đối chiếu với nhóm k.")
    try:
        if adopt_per_speaker:
            tertile_mode = "per_speaker"
            energy_tertile = tertile_labels_per_speaker(df_train_b0)
        else:
            tertile_mode = "global"
            energy_tertile = tertile_labels_global(df_train_b0["energy_mean"])
    except TertileSplitError as exc:
        print(f"\n[DỪNG] {exc}")
        sys.exit(1)
    print(f"Tertile mode: {tertile_mode}")
    diag_ii = {}
    for group_name, mask in [("k=3", pred_train_df["k"] == 3), ("k>=2", pred_train_df["k"] >= 2)]:
        sub_labels = pred_train_df.loc[mask, "emotion_4class"]
        sub_tertile = energy_tertile.loc[mask]
        tab = pd.crosstab(sub_tertile, sub_labels)
        print(f"-- {group_name} (n={int(mask.sum())}) --")
        print(tab.to_string())
        diag_ii[group_name] = {str(k): v for k, v in tab.to_dict(orient="index").items()}

    result = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prereg_commit": commit_hash,
        "decisions_entry": "2026-11-17 Luật v2 làm mịn: nấc 0 (docs/decisions.md:539-546)",
        "n_train": len(df_train),
        "n_val": len(df_val),
        "pause_fallback_check": pause_check,
        "source_column_check_train": source_check_train,
        "x_rule_5fold": x_rule_5fold,
        "adopt_per_speaker": adopt_per_speaker,
        "reproducibility_check_vs_prev_sylber": {
            "prev_file": str(PREV_SYLBER_JSON.relative_to(REPO_ROOT)),
            "prev_ua_val": prev_ua_val,
            "this_run_ua_val_global": decomposition_global["ua_val"],
            "abs_diff": repro_diffs,
            "tolerance": REPRO_TOLERANCE,
            "passed": repro_ok,
        },
        "decomposition_global": decomposition_global,
        "decomposition_b0": decomposition_b0,
        "b0_chosen": chosen,
        "token_ratios": token_ratios,
        "override_diff_global_vs_per_speaker": override_diff,
        "diagnostic_i_k_pause_class_train": {str(k): v for k, v in diag_i.to_dict(orient="index").items()},
        "diagnostic_ii_tertile_energy_class_train": {"tertile_mode": tertile_mode, "tables": diag_ii},
        "note_k_definition": "k = so token cao trong {F0,ENERGY,RATE}, khong tinh PAUSE (nac 1, decisions.md:548)",
        "note_predictions_train": "du doan C16/C4 tren train la in-sample (anh xa fit tren chinh train)",
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"run_{timestamp}"
    runs_base = Path(args.out_dir) if args.out_dir else REPO_ROOT / "experiments" / "runs"
    run_dir = runs_base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    pred_train_df.to_csv(run_dir / "predictions_train.csv", index=False)
    pred_val_df.to_csv(run_dir / "predictions_val.csv", index=False)

    out_path = run_dir / "rule_v2_n0.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nĐã ghi {out_path}")
    print(f"Đã ghi {run_dir / 'predictions_train.csv'}")
    print(f"Đã ghi {run_dir / 'predictions_val.csv'}")


if __name__ == "__main__":
    main()
