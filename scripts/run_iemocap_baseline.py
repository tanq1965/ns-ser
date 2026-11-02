"""Smoke run dau tien tren IEMOCAP.

Threshold = median tren train (fit_thresholds mac dinh), rule set GOC khong tune
(giong tinh than meld_smoke_run: xac nhan pipeline chay sach truoc, doi chieu ngay
voi majority-class baseline). IEMOCAP khong co dev split rieng (data/DATA_CARD.md:
Session 1-4 train / Session 5 test), nen chua co buoc coordinate-ascent tuning o day.
"""

import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import date

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge.kg import load_kg  # noqa: E402
from perception.concepts import fit_thresholds, predict_concepts, save_thresholds  # noqa: E402
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

DATA_DIR = os.path.join("data", "IEMOCAP", "processed")
KG_PATH = "knowledge"
THRESHOLDS_PATH = os.path.join("experiments", "configs", "perception_thresholds_iemocap.yaml")
RUN_DIR = os.path.join("experiments", "runs", f"iemocap_smoke_run_{date.today().isoformat().replace('-', '_')}")
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")


def load_features(split):
    path = os.path.join(DATA_DIR, f"{split}_features.jsonl")
    rows, n_errors = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("error"):
                n_errors += 1
                continue
            rows.append({
                "audio_id": rec["audio_id"],
                "emotion": rec["emotion"],
                "features": AcousticFeatures(**rec["features"]),
            })
    print(f"{split:5s}: {len(rows):5d} mau hop le, {n_errors} loi feature extraction (bo qua)")
    return rows, n_errors


def run_pipeline(rows, thresholds, kg):
    records = []
    for r in rows:
        cp = predict_concepts(r["features"], thresholds)
        try:
            ep = infer(cp, kg)
            pred_emotion = ep.emotion
            trace_len = len(ep.trace) if ep.trace else 0
            err = None
        except (RuntimeError, ValueError) as e:
            pred_emotion, trace_len, err = None, None, str(e)
        records.append({
            "audio_id": r["audio_id"],
            "true_emotion": r["emotion"],
            "pred_emotion": pred_emotion,
            "concepts": [c.name for c in cp.concepts],
            "trace_len": trace_len,
            "reasoning_error": err,
        })
    return pd.DataFrame(records)


def build_split_metrics(pred_df, n_feature_errors, n_samples_total, labels=EMOTIONS):
    y_true = pred_df["true_emotion"]
    y_pred = pred_df["pred_emotion"].fillna("NO_MATCH")
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)
    no_match_rate = float(pred_df["pred_emotion"].isna().mean())
    cm = confusion_matrix(y_true, y_pred, labels=list(labels)).tolist()
    report = classification_report(y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0)
    concept_counts = Counter()
    for concepts in pred_df["concepts"]:
        concept_counts.update(concepts)
    trace_lengths = pred_df["trace_len"].dropna()
    return {
        "n_samples": n_samples_total,
        "n_feature_errors": n_feature_errors,
        "n_reasoning_errors": int(pred_df["reasoning_error"].notna().sum()),
        "accuracy": acc,
        "macro_f1": f1,
        "no_match_rate": no_match_rate,
        "labels": list(labels),
        "confusion_matrix": cm,
        "classification_report": report,
        "concept_token_distribution": dict(concept_counts),
        "avg_trace_length": float(trace_lengths.mean()) if len(trace_lengths) else None,
    }


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    train_rows, train_errs = load_features("train")
    test_rows, test_errs = load_features("test")

    thresholds = fit_thresholds([r["features"] for r in train_rows], dataset="IEMOCAP", split="train")
    save_thresholds(thresholds, THRESHOLDS_PATH)
    kg = load_kg(KG_PATH)

    train_pred = run_pipeline(train_rows, thresholds, kg)
    test_pred = run_pipeline(test_rows, thresholds, kg)

    train_metrics = build_split_metrics(train_pred, train_errs, len(train_rows) + train_errs)
    test_metrics = build_split_metrics(test_pred, test_errs, len(test_rows) + test_errs)

    majority_class = Counter(r["emotion"] for r in train_rows).most_common(1)[0][0]
    maj_train_acc = sum(1 for r in train_rows if r["emotion"] == majority_class) / len(train_rows)
    maj_test_acc = sum(1 for r in test_rows if r["emotion"] == majority_class) / len(test_rows)

    metrics = {
        "dataset": "IEMOCAP",
        "config": {
            "threshold_fit": "median tren train (fit_thresholds mac dinh, CHUA tune)",
            "min_matches": "mac dinh trong knowledge/rules/*.yaml (khong doi)",
            "swap_happy_anger_pause_hypothesis": False,
            "run_at": date.today().isoformat(),
            "note": (
                "Smoke run dau tien IEMOCAP - xac nhan pipeline chay sach tren dataset moi + "
                "doi chieu majority-class baseline ngay tu dau. Chua co buoc coordinate-ascent "
                "tuning nhu meld_tuned_run vi IEMOCAP chi co train/test theo Session "
                "(khong co dev split rieng - data/DATA_CARD.md)."
            ),
        },
        "thresholds": asdict(thresholds),
        "baseline_comparison": [
            {
                "config": f"majority-class ('{majority_class}')",
                "train_acc": maj_train_acc,
                "train_macro_f1": None,
                "test_acc": maj_test_acc,
                "test_macro_f1": None,
            },
            {
                "config": "rule-based (median threshold, rule set goc, khong tune)",
                "train_acc": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "test_acc": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
            },
        ],
        "splits": {"train": train_metrics, "test": test_metrics},
    }

    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    test_pred.to_json(
        os.path.join(RUN_DIR, "test_predictions.jsonl"), orient="records", lines=True, force_ascii=False
    )
    train_pred.to_json(
        os.path.join(RUN_DIR, "train_predictions.jsonl"), orient="records", lines=True, force_ascii=False
    )

    print(f"\nMajority-class baseline (luon doan '{majority_class}'):")
    print(f"  train_acc={maj_train_acc:.4f}  test_acc={maj_test_acc:.4f}")
    print("Rule-based pipeline (goc, chua tune):")
    print(f"  train: acc={train_metrics['accuracy']:.4f}  macroF1={train_metrics['macro_f1']:.4f}")
    print(f"  test : acc={test_metrics['accuracy']:.4f}  macroF1={test_metrics['macro_f1']:.4f}")
    print(f"\nKet qua da luu: {RUN_DIR}/metrics.json")


if __name__ == "__main__":
    main()
