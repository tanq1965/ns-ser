"""Danh gia neural-perception moi (Valence/Arousal du doan tu acoustic feature,
supervise bang nhan V/A/D THAT cua annotator - xem src/perception/affect.py,
src/perception/datasets/iemocap_vad.py) tren IEMOCAP clean split (Session 5 test).

Tach "chat luong model" (MAE/Pearson r so voi nhan V/A thuc tren test) khoi
"chinh sach discretize": 1 regressor Valence + 1 regressor Arousal dung CHUNG cho
2 bien the KG - knowledge/v3_affect_3level (VALENCE 3 muc nguong co dinh, AROUSAL
median-split) va knowledge/v3_affect_binary (ca 2 deu median-split, lam control de
tach rieng tac dung cua "chon nguong 3-muc cho VALENCE" khoi "model du doan dung
V/A hay khong" - xem plan).

So McNemar voi: majority-class baseline, rule v1 (F0-norm) va rule v2 R2-B(A')
(F0-norm) - tai tinh tren CUNG test split trong chinh script nay (khong doc lai
metrics.json cu, vi cac run truoc khong luu y_pred per-sample) de dam bao so sanh
dung apples-to-apples.
"""

import json
import os
import statistics
import sys
from collections import Counter
from datetime import date

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from perception.affect import discretize_3level, discretize_binary, predict_affect, train_affect_regressor  # noqa: E402
from perception.concepts import compute_speaker_f0_baseline, fit_thresholds, predict_concepts  # noqa: E402
from perception.datasets.iemocap_vad import load_vad_labels  # noqa: E402
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

DATA_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
VAD_RELEASE_ROOT = os.path.join(
    "data", "IEMOCAP_full_release_withoutVideos_audioOnly", "IEMOCAP_full_release"
)
KG_V1_PATH = "knowledge"
KG_V2_PATH = os.path.join("knowledge", "v2", "r2b_on_a_prime")
KG_AFFECT_3LEVEL_PATH = os.path.join("knowledge", "v3_affect_3level")
KG_AFFECT_BINARY_PATH = os.path.join("knowledge", "v3_affect_binary")
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")
RUN_DIR = os.path.join(
    "experiments", "runs", f"iemocap_affect_experiment_{date.today().isoformat().replace('-', '_')}"
)


def load_split(split):
    path = os.path.join(DATA_DIR, f"{split}_features.jsonl")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("error"):
                continue
            rows.append({
                "audio_id": rec["audio_id"],
                "emotion": rec["emotion"],
                "speaker_id": rec["speaker_id"],
                "features": AcousticFeatures(**rec["features"]),
            })
    return rows


def join_vad(rows, vad_labels):
    for r in rows:
        valence, activation, _dominance = vad_labels[r["audio_id"]]
        r["valence"], r["activation"] = valence, activation
    return rows


def pearsonr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1])


def mae(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.abs(a - b)))


def mcnemar(correct_a, correct_b):
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, c in zip(correct_a, correct_b) if not a and c)
    if b + c == 0:
        return 0.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return chi2, b, c


def eval_affect_rule(rows, predicted_valence, predicted_arousal, arousal_threshold, valence_threshold, scheme, kg):
    y_true, y_pred = [], []
    n_errors = 0
    for r, v_pred, a_pred in zip(rows, predicted_valence, predicted_arousal):
        arousal_token = "AROUSAL_" + discretize_binary(a_pred, arousal_threshold)
        if scheme == "3level":
            valence_token = "VALENCE_" + discretize_3level(v_pred)
        else:
            valence_token = "VALENCE_" + discretize_binary(v_pred, valence_threshold, low_name="NEGATIVE", high_name="POSITIVE")

        cp = ConceptPrediction(
            audio_id=r["audio_id"],
            concepts=[ConceptToken(name=arousal_token, confidence=1.0), ConceptToken(name=valence_token, confidence=1.0)],
        )
        try:
            ep = infer(cp, kg)
            y_pred.append(ep.emotion or "NO_MATCH")
        except (RuntimeError, ValueError):
            n_errors += 1
            y_pred.append("NO_MATCH")
        y_true.append(r["emotion"])
    return y_true, y_pred, n_errors


def energy_tertile_cutoff(features):
    # Giong scripts/run_iemocap_rule_v2_x_f0norm.py: nguong 1/3 cao nhat vs 2/3 con lai,
    # fit toan cuc tren train - rule v2 R2-B(A') can token nay cho R_ANGER/R_HAPPY.
    return float(np.quantile([f.energy_mean for f in features], 2 / 3))


def eval_acoustic_rule(rows, thresholds, kg, speaker_f0_baselines, tertile_cutoff=None):
    y_true, y_pred = [], []
    n_errors = 0
    for r in rows:
        baseline = speaker_f0_baselines.get(r["speaker_id"]) if speaker_f0_baselines else None
        cp = predict_concepts(r["features"], thresholds, speaker_f0_baseline=baseline)
        if tertile_cutoff is not None:
            tertile_name = "ENERGY_TOP_TERTILE" if r["features"].energy_mean >= tertile_cutoff else "ENERGY_LOWER_TERTILES"
            cp.concepts.append(ConceptToken(name=tertile_name, confidence=1.0))
        try:
            ep = infer(cp, kg)
            y_pred.append(ep.emotion or "NO_MATCH")
        except (RuntimeError, ValueError):
            n_errors += 1
            y_pred.append("NO_MATCH")
        y_true.append(r["emotion"])
    return y_true, y_pred, n_errors


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    vad_labels = load_vad_labels(VAD_RELEASE_ROOT)

    train_rows = join_vad(load_split("train"), vad_labels)
    test_rows = join_vad(load_split("test"), vad_labels)
    y_true = [r["emotion"] for r in test_rows]

    # --- Train 2 regressor (valence, arousal) tren TRAIN, dung chung cho ca 2 scheme ---
    train_features = [r["features"] for r in train_rows]
    valence_model = train_affect_regressor(train_features, [r["valence"] for r in train_rows])
    arousal_model = train_affect_regressor(train_features, [r["activation"] for r in train_rows])

    pred_valence_test = [predict_affect(r["features"], valence_model) for r in test_rows]
    pred_arousal_test = [predict_affect(r["features"], arousal_model) for r in test_rows]
    true_valence_test = [r["valence"] for r in test_rows]
    true_arousal_test = [r["activation"] for r in test_rows]

    regressor_quality = {
        "valence": {"mae": mae(pred_valence_test, true_valence_test), "pearson_r": pearsonr(pred_valence_test, true_valence_test)},
        "arousal": {"mae": mae(pred_arousal_test, true_arousal_test), "pearson_r": pearsonr(pred_arousal_test, true_arousal_test)},
    }
    print("=== Chat luong neural perception (regressor, test) ===")
    for dim, q in regressor_quality.items():
        print(f"  {dim:8s} MAE={q['mae']:.4f}  Pearson r={q['pearson_r']:.4f}")

    # Nguong binary fit tren TRAIN (gia tri V/A/D THAT, dong bo convention fit_thresholds hien co).
    arousal_threshold = statistics.median(r["activation"] for r in train_rows)
    valence_threshold = statistics.median(r["valence"] for r in train_rows)
    print(f"\n  arousal median threshold (train, true) = {arousal_threshold:.4f}")
    print(f"  valence median threshold (train, true) = {valence_threshold:.4f}  (chi dung cho bien the binary control)")

    kg_3level = load_kg(KG_AFFECT_3LEVEL_PATH)
    kg_binary = load_kg(KG_AFFECT_BINARY_PATH)

    results = {}
    for scheme, kg in (("3level", kg_3level), ("binary", kg_binary)):
        yt, yp, n_err = eval_affect_rule(
            test_rows, pred_valence_test, pred_arousal_test, arousal_threshold, valence_threshold, scheme, kg
        )
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, labels=list(EMOTIONS), average="macro", zero_division=0)
        results[f"affect_{scheme}"] = {"acc": acc, "macro_f1": f1, "n_errors": n_err, "y_pred": yp}

    # --- Doi chieu: majority baseline + rule v1/v2 (F0-norm) tren CUNG test split ---
    majority_class = Counter(r["emotion"] for r in train_rows).most_common(1)[0][0]
    maj_pred = [majority_class] * len(test_rows)
    results["majority"] = {
        "acc": accuracy_score(y_true, maj_pred), "macro_f1": None, "n_errors": 0, "y_pred": maj_pred,
    }

    train_speaker_ids = [r["speaker_id"] for r in train_rows]
    test_speaker_ids = [r["speaker_id"] for r in test_rows]
    train_f0_baselines = compute_speaker_f0_baseline(train_features, train_speaker_ids)
    test_f0_baselines = compute_speaker_f0_baseline([r["features"] for r in test_rows], test_speaker_ids)
    thresholds_norm = fit_thresholds(
        train_features, dataset="IEMOCAP_clean_speakernorm", split="train",
        speaker_ids=train_speaker_ids, speaker_f0_baselines=train_f0_baselines,
    )
    kg_v1, kg_v2 = load_kg(KG_V1_PATH), load_kg(KG_V2_PATH)
    tertile_cutoff = energy_tertile_cutoff(train_features)
    for rule_name, kg, cutoff in (("rule_v1_f0norm", kg_v1, None), ("rule_v2_f0norm", kg_v2, tertile_cutoff)):
        yt, yp, n_err = eval_acoustic_rule(test_rows, thresholds_norm, kg, test_f0_baselines, tertile_cutoff=cutoff)
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, labels=list(EMOTIONS), average="macro", zero_division=0)
        results[rule_name] = {"acc": acc, "macro_f1": f1, "n_errors": n_err, "y_pred": yp}

    print("\n=== Bang so sanh (test, cung split) ===")
    for key, r in results.items():
        f1_str = f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "N/A"
        print(f"  {key:20s} acc={r['acc']:.4f}  macroF1={f1_str}  n_errors={r['n_errors']}")

    for target in ("affect_3level", "affect_binary"):
        print(f"\n=== McNemar: {target} so voi cac doi chung ===")
        correct_target = [p == t for p, t in zip(results[target]["y_pred"], y_true)]
        for other in ("majority", "rule_v1_f0norm", "rule_v2_f0norm"):
            correct_other = [p == t for p, t in zip(results[other]["y_pred"], y_true)]
            chi2, b, c = mcnemar(correct_target, correct_other)
            print(f"  vs {other:20s} chi2={chi2:6.2f}  ({target}-right/{other}-wrong={b}, {target}-wrong/{other}-right={c})")

    metrics = {
        "dataset": "IEMOCAP clean (Session 5 test), neural affect (Valence/Arousal tu nhan V/A/D thuc)",
        "run_at": date.today().isoformat(),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "regressor_quality_test": regressor_quality,
        "arousal_median_threshold_train": arousal_threshold,
        "valence_median_threshold_train": valence_threshold,
        "comparison": [{"config": key, **{k: v for k, v in r.items() if k != "y_pred"}} for key, r in results.items()],
    }
    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nKet qua da luu: {RUN_DIR}/metrics.json")


if __name__ == "__main__":
    main()
