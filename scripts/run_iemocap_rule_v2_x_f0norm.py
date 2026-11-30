"""2x2: {rule v1 (goc), rule v2 R2-B(A') (Tan, cong port tu exp/rule-v2)} x
{F0 tho, F0 chuan hoa theo speaker} tren rule-based (neuro-symbolic), tren cung
tap IEMOCAP clean test (Session 5) - tach rieng tac dung cua 2 thay doi doc lap
voi nhau tren CUNG mot engine/du lieu, thay vi so sanh cheo giua 2 repo khac nhau
(khong cung split, khong cung token cho RATE/PAUSE).

Rule v2 R2-B(A') port tu knowledge/v2/r2b_on_a_prime/ (ontology + rules), noi
dung giong file goc tren nhanh exp/rule-v2 cua Tan. Thay HIGH_AROUSAL/LOW_AROUSAL
x PAUSE (R_ANGER/R_HAPPY/R_SAD/R_NEUTRAL goc) bang HIGH_AROUSAL x ENERGY_TERTILE
cho ANGER/HAPPY, va k-count (AROUSAL_ALL_LOW/AROUSAL_MID_STRICT) cho SAD/NEUTRAL -
khong dung PAUSE nua.

ENERGY_TOP_TERTILE/ENERGY_LOWER_TERTILES tinh THEM (khong thay the ENERGY_HIGH/LOW
cu), nguong fit TOAN CUC tren train (khong chuan hoa theo speaker, vi fix F0 cua
nhanh nay chi ap dung cho F0, khong ap dung cho ENERGY - khac voi B0 cua Tan ap
ca 2 chieu).
"""

import json
import os
import sys
from dataclasses import asdict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptToken  # noqa: E402
from perception.concepts import compute_speaker_f0_baseline, fit_thresholds, predict_concepts  # noqa: E402
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

DATA_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
KG_V1_PATH = "knowledge"
KG_V2_PATH = os.path.join("knowledge", "v2", "r2b_on_a_prime")
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")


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


def energy_tertile_cutoff(features):
    # ngương tach 1/3 cao nhat vs 2/3 con lai, fit toan cuc tren train (khong
    # chuan hoa speaker cho ENERGY - fix nhanh nay chi dong F0).
    return float(np.quantile([f.energy_mean for f in features], 2 / 3))


def with_energy_tertile(concept_pred, energy_mean, cutoff):
    extra = ConceptToken(
        name="ENERGY_TOP_TERTILE" if energy_mean >= cutoff else "ENERGY_LOWER_TERTILES",
        confidence=1.0,
    )
    concept_pred.concepts.append(extra)
    return concept_pred


def eval_rule(rows, thresholds, kg, speaker_f0_baselines, tertile_cutoff, add_tertile):
    y_true, y_pred = [], []
    n_errors = 0
    for r in rows:
        baseline = speaker_f0_baselines.get(r["speaker_id"]) if speaker_f0_baselines else None
        cp = predict_concepts(r["features"], thresholds, speaker_f0_baseline=baseline)
        if add_tertile:
            cp = with_energy_tertile(cp, r["features"].energy_mean, tertile_cutoff)
        try:
            ep = infer(cp, kg)
            y_pred.append(ep.emotion or "NO_MATCH")
        except (RuntimeError, ValueError):
            n_errors += 1
            y_pred.append("NO_MATCH")
        y_true.append(r["emotion"])
    return y_true, y_pred, n_errors


def mcnemar(correct_a, correct_b):
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, c in zip(correct_a, correct_b) if not a and c)
    if b + c == 0:
        return 0.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return chi2, b, c


def main():
    train_rows = load_split("train")
    test_rows = load_split("test")
    train_speaker_ids = [r["speaker_id"] for r in train_rows]
    test_speaker_ids = [r["speaker_id"] for r in test_rows]

    train_f0_baselines = compute_speaker_f0_baseline([r["features"] for r in train_rows], train_speaker_ids)
    test_f0_baselines = compute_speaker_f0_baseline([r["features"] for r in test_rows], test_speaker_ids)

    thresholds_raw = fit_thresholds([r["features"] for r in train_rows], dataset="IEMOCAP_clean", split="train")
    thresholds_norm = fit_thresholds(
        [r["features"] for r in train_rows], dataset="IEMOCAP_clean_speakernorm", split="train",
        speaker_ids=train_speaker_ids, speaker_f0_baselines=train_f0_baselines,
    )
    tertile_cutoff = energy_tertile_cutoff([r["features"] for r in train_rows])
    print(f"ENERGY top-tertile cutoff (train, global) = {tertile_cutoff:.6f}")

    kg_v1 = load_kg(KG_V1_PATH)
    kg_v2 = load_kg(KG_V2_PATH)

    y_true = [r["emotion"] for r in test_rows]
    results = {}
    for rule_name, kg, add_tertile in (("rule_v1", kg_v1, False), ("rule_v2_r2b_a_prime", kg_v2, True)):
        for f0_name, baselines in (("f0_raw", None), ("f0_speakernorm", test_f0_baselines)):
            thresholds = thresholds_norm if baselines is not None else thresholds_raw
            _, y_pred, n_errors = eval_rule(test_rows, thresholds, kg, baselines, tertile_cutoff, add_tertile)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, labels=list(EMOTIONS), average="macro", zero_division=0)
            key = f"{rule_name}__{f0_name}"
            results[key] = {"acc": acc, "macro_f1": f1, "n_reasoning_errors": n_errors, "y_pred": y_pred}
            print(f"{key:35s} acc={acc:.4f}  macroF1={f1:.4f}  n_errors={n_errors}")

    print("\n=== McNemar: tac dong CUA RIENG F0-norm, trong tung rule set ===")
    for rule_name in ("rule_v1", "rule_v2_r2b_a_prime"):
        raw = results[f"{rule_name}__f0_raw"]
        norm = results[f"{rule_name}__f0_speakernorm"]
        correct_raw = [p == t for p, t in zip(raw["y_pred"], y_true)]
        correct_norm = [p == t for p, t in zip(norm["y_pred"], y_true)]
        chi2, b, c = mcnemar(correct_raw, correct_norm)
        print(f"  {rule_name}: acc raw={raw['acc']:.4f} -> norm={norm['acc']:.4f}  chi2={chi2:.2f} (raw-right/norm-wrong={b}, raw-wrong/norm-right={c})")

    print("\n=== McNemar: tac dong CUA RIENG rule v2 (so voi v1), trong tung che do F0 ===")
    for f0_name in ("f0_raw", "f0_speakernorm"):
        v1 = results[f"rule_v1__{f0_name}"]
        v2 = results[f"rule_v2_r2b_a_prime__{f0_name}"]
        correct_v1 = [p == t for p, t in zip(v1["y_pred"], y_true)]
        correct_v2 = [p == t for p, t in zip(v2["y_pred"], y_true)]
        chi2, b, c = mcnemar(correct_v1, correct_v2)
        print(f"  {f0_name}: acc v1={v1['acc']:.4f} -> v2={v2['acc']:.4f}  chi2={chi2:.2f} (v1-right/v2-wrong={b}, v1-wrong/v2-right={c})")


if __name__ == "__main__":
    main()
