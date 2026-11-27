"""So sanh 3 he thong tren IEMOCAP (ban sach, xxx-excluded) VOI F0 chuan hoa theo
speaker, doi chieu truc tiep voi iemocap_3system_comparison_clean (ban sach nhung
F0 van la Hz tho, bi confound voi gender - memory 2026-11-10/11-27).

Baseline F0 tinh RIENG cho train va test (moi speaker chi dung chinh utterance cua
ho de xac lap baseline, khong dung nhan cam xuc) vi IEMOCAP chia split theo session
nen speaker o test khong he xuat hien trong train - khong the dung lai baseline train
cho speaker test. Nguong F0_HIGH/F0_LOW fit tren DO LECH so voi baseline, khong Hz tho
(perception.concepts.fit_thresholds(..., speaker_ids=...), predict_concepts(...,
speaker_f0_baseline=...)).
"""

import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import date

from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge.kg import load_kg  # noqa: E402
from models.baselines import (  # noqa: E402
    concepts_to_vector,
    features_to_vector,
    save_model,
    train_concept_bottleneck,
    train_end_to_end,
)
from perception.concepts import (  # noqa: E402
    compute_speaker_f0_baseline,
    fit_thresholds,
    predict_concepts,
    save_thresholds,
)
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

DATA_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
KG_PATH = "knowledge"
THRESHOLDS_PATH = os.path.join(
    "experiments", "configs", "perception_thresholds_iemocap_clean_speakernorm.yaml"
)
RUN_DIR = os.path.join(
    "experiments",
    "runs",
    f"iemocap_3system_comparison_clean_speakernorm_{date.today().isoformat().replace('-', '_')}",
)
MODEL_DIR = os.path.join("experiments", "runs", "baseline_models_clean_speakernorm", "checkpoint")
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")


def load_split(split):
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
                "speaker_id": rec["speaker_id"],
                "features": AcousticFeatures(**rec["features"]),
            })
    print(f"{split:5s}: {len(rows):5d} mau hop le, {n_errors} loi feature extraction (bo qua)")
    return rows, n_errors


def concepts_for_rows(rows, thresholds, speaker_f0_baselines):
    concept_preds, usable_rows = [], []
    for r in rows:
        cp = predict_concepts(
            r["features"], thresholds, speaker_f0_baseline=speaker_f0_baselines.get(r["speaker_id"])
        )
        try:
            concepts_to_vector(cp)
        except ValueError:
            continue
        concept_preds.append(cp)
        usable_rows.append(r)
    return concept_preds, usable_rows


def eval_rule_based(rows, thresholds, kg, speaker_f0_baselines):
    y_true, y_pred = [], []
    n_reasoning_errors = 0
    for r in rows:
        cp = predict_concepts(
            r["features"], thresholds, speaker_f0_baseline=speaker_f0_baselines.get(r["speaker_id"])
        )
        try:
            ep = infer(cp, kg)
            y_pred.append(ep.emotion or "NO_MATCH")
        except (RuntimeError, ValueError):
            n_reasoning_errors += 1
            y_pred.append("NO_MATCH")
        y_true.append(r["emotion"])
    return y_true, y_pred, n_reasoning_errors


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(THRESHOLDS_PATH), exist_ok=True)
    train_rows, train_errs = load_split("train")
    test_rows, test_errs = load_split("test")

    train_speaker_ids = [r["speaker_id"] for r in train_rows]
    test_speaker_ids = [r["speaker_id"] for r in test_rows]
    train_f0_baselines = compute_speaker_f0_baseline(
        [r["features"] for r in train_rows], train_speaker_ids
    )
    # Test speaker khong xuat hien trong train (split theo session) - baseline test
    # phai tu tinh tren chinh utterance cua test, khong the tai su dung train_f0_baselines.
    test_f0_baselines = compute_speaker_f0_baseline(
        [r["features"] for r in test_rows], test_speaker_ids
    )
    print(f"so speaker train: {len(train_f0_baselines)}, so speaker test: {len(test_f0_baselines)}")

    thresholds = fit_thresholds(
        [r["features"] for r in train_rows],
        dataset="IEMOCAP_clean_speakernorm",
        split="train",
        speaker_ids=train_speaker_ids,
        speaker_f0_baselines=train_f0_baselines,
    )
    save_thresholds(thresholds, THRESHOLDS_PATH)
    kg = load_kg(KG_PATH)

    majority_class = Counter(r["emotion"] for r in train_rows).most_common(1)[0][0]
    maj_test_acc = sum(1 for r in test_rows if r["emotion"] == majority_class) / len(test_rows)

    # --- He thong 1: rule-based (neuro-symbolic, khong train) ---
    y_true_rule, y_pred_rule, n_reasoning_errors = eval_rule_based(
        test_rows, thresholds, kg, test_f0_baselines
    )
    rule_acc = accuracy_score(y_true_rule, y_pred_rule)
    rule_f1 = f1_score(y_true_rule, y_pred_rule, labels=list(EMOTIONS), average="macro", zero_division=0)

    # --- He thong 2: end-to-end neural (khong qua concept layer, khong doi vi dung f0 tho) ---
    y_train = [r["emotion"] for r in train_rows]
    e2e_model = train_end_to_end([r["features"] for r in train_rows], y_train)
    X_test_e2e = [features_to_vector(r["features"]) for r in test_rows]
    y_pred_e2e = e2e_model.predict(X_test_e2e)
    y_true_e2e = [r["emotion"] for r in test_rows]
    e2e_acc = accuracy_score(y_true_e2e, y_pred_e2e)
    e2e_f1 = f1_score(y_true_e2e, y_pred_e2e, labels=list(EMOTIONS), average="macro", zero_division=0)
    save_model(e2e_model, os.path.join(MODEL_DIR, "end_to_end_mlp.joblib"))

    # --- He thong 3: concept-bottleneck neural (4 concept token nhi phan -> MLP) ---
    train_concepts, train_usable = concepts_for_rows(train_rows, thresholds, train_f0_baselines)
    test_concepts, test_usable = concepts_for_rows(test_rows, thresholds, test_f0_baselines)
    n_train_concept_skipped = len(train_rows) - len(train_usable)
    n_test_concept_skipped = len(test_rows) - len(test_usable)

    y_train_cb = [r["emotion"] for r in train_usable]
    cb_model = train_concept_bottleneck(train_concepts, y_train_cb)
    X_test_cb = [concepts_to_vector(cp) for cp in test_concepts]
    y_pred_cb = cb_model.predict(X_test_cb)
    y_true_cb = [r["emotion"] for r in test_usable]
    cb_acc = accuracy_score(y_true_cb, y_pred_cb)
    cb_f1 = f1_score(y_true_cb, y_pred_cb, labels=list(EMOTIONS), average="macro", zero_division=0)
    save_model(cb_model, os.path.join(MODEL_DIR, "concept_bottleneck_mlp.joblib"))

    comparison = [
        {"config": f"majority-class ('{majority_class}')", "test_acc": maj_test_acc, "test_macro_f1": None},
        {
            "config": "rule-based (neuro-symbolic, F0 chuan hoa theo speaker)",
            "test_acc": rule_acc,
            "test_macro_f1": rule_f1,
            "n_reasoning_errors": n_reasoning_errors,
        },
        {
            "config": "end-to-end neural (MLP tren acoustic feature, F0 van tho - khong doi)",
            "test_acc": e2e_acc,
            "test_macro_f1": e2e_f1,
        },
        {
            "config": "concept-bottleneck neural (4 concept token, F0 chuan hoa theo speaker)",
            "test_acc": cb_acc,
            "test_macro_f1": cb_f1,
            "n_samples_skipped_concept_conflict": n_test_concept_skipped,
        },
    ]

    metrics = {
        "dataset": "IEMOCAP (clean, xxx-excluded, F0 chuan hoa theo speaker)",
        "run_at": date.today().isoformat(),
        "note": (
            "So voi iemocap_3system_comparison_clean_2026_11_10 (cung tap sach nhung "
            "F0 la Hz tho): run nay fit nguong F0 tren DO LECH so voi baseline rieng "
            "tung speaker (median F0 cua chinh ho) thay vi median toan cuc, de loai "
            "confound gender (nu ~207.8Hz vs nam ~132.5Hz trung binh tren tap nay, "
            "memory 2026-11-10). Baseline train/test tinh doc lap vi IEMOCAP split "
            "theo session nen speaker test khong xuat hien trong train."
        ),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_train_speakers": len(train_f0_baselines),
        "n_test_speakers": len(test_f0_baselines),
        "n_train_concept_skipped": n_train_concept_skipped,
        "n_test_concept_skipped": n_test_concept_skipped,
        "comparison": comparison,
    }

    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== Bang so sanh 3 he thong - F0 chuan hoa theo speaker ===")
    for row in comparison:
        f1_str = f"{row['test_macro_f1']:.4f}" if row["test_macro_f1"] is not None else "N/A"
        print(f"  {row['config']:60s} acc={row['test_acc']:.4f}  macroF1={f1_str}")
    print(f"\nKet qua da luu: {RUN_DIR}/metrics.json")
    print(f"Model checkpoint da luu: {MODEL_DIR}/")


if __name__ == "__main__":
    main()
