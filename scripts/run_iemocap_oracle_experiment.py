"""Oracle Experiment - chan doan nguon goc sai so cua pipeline affect V/A -> discretize ->
symbolic reasoning (Hand-crafted / SSL / Hybrid), phan biet loi do Neural Perception khoi loi
do Concept Discretization / Concept Representation / Knowledge Base / Symbolic Reasoning.

XAC NHAN TU DOC CODE TRUOC KHI VIET (khong gia dinh):
- knowledge/v3_affect_3level/ontology.yaml va knowledge/v3_affect_binary/ontology.yaml deu co
  `acoustic_concepts: []` - symbolic layer CHI nhan dung 2 token (1 AROUSAL + 1 VALENCE), KHONG
  dung F0/ENERGY/RATE/PAUSE. Rule set la 1 bang tra tat dinh, exhaustive: 3-level co 6 rule phu
  dung 2x3=6 to hop AROUSAL x VALENCE, binary co 4 rule phu dung 2x2=4 to hop - moi to hop map
  dung 1 rule. Vi discretize_binary/discretize_3level (perception/affect.py) LUON tra dung 1
  nhan cho moi dimension, KHONG THE xay ra conflict hay no-match trong thuc nghiem nay. Da xac
  nhan lai bang thuc nghiem o duoi (n_reasoning_errors=0 moi config) - khong chi suy dien tren
  giay. Rule-coverage=100%/fallback=0%/conflict=0% la HE QUA TAT DINH cua thiet ke ontology,
  KHONG duoc dien giai la "symbolic reasoning hoat dong tot" - trong tam chan doan thuc su nam
  o Concept Collision Analysis (muc 7 spec): mapping (AROUSAL,VALENCE) -> 4 emotion co du thong
  tin phan biet hay khong.
- Threshold discretize (median tren TRAIN TRUE V/A, Session 1-4) GIU CO DINH cho moi Oracle
  config - khong fit lai tren test hay tren gia tri da oracle-hoa.
- Session 5 (test) DA duoc dung o cac thuc nghiem truoc (run_iemocap_ssl_affect_experiment.py,
  run_iemocap_ssl_hybrid_experiment.py) - moi phan tich Oracle o day la POST-HOC/EXPLORATORY
  DIAGNOSTIC tren chinh test da dung, KHONG phai danh gia doc lap/generalization moi.
- Nhan V/A thuc: annotator rate tay trong EmoEvaluation/*.txt (perception.datasets.iemocap_vad),
  KHONG suy tu categorical emotion label.

Representations (tai dung dung ham/kien truc da co, khong tao kien truc moi):
- handcrafted: train_affect_regressor (14 hand-crafted feature -> MLPRegressor)
- ssl: train_ssl_affect_regressor (768-dim HuBERT-base embedding -> MLPRegressor)
- hybrid: valence tu model ssl, arousal tu model handcrafted (kien truc da chon tren dev Session
  4 o run_iemocap_ssl_hybrid_experiment.py) - khong train rieng, dung lai 2/4 model handcrafted/ssl.

Oracle configs: O0 (predicted/predicted) = baseline thuc te; O1 (ground-truth valence/predicted
arousal); O2 (predicted valence/ground-truth arousal); O3 (ground-truth/ground-truth) - O3
KHONG phu thuoc representation (chi phu thuoc threshold+KG, ca 2 co dinh) nen tinh 1 lan/scheme,
dung chung cho 3 representation (dung gia dinh da neu trong spec, xac nhan boi code: cac bien
the chi khac predicted V/A, O3 khong con predicted V/A nao).
"""

import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from perception.affect import discretize_3level, discretize_binary, predict_affect, train_affect_regressor  # noqa: E402
from perception.datasets.iemocap_vad import load_vad_labels  # noqa: E402
from perception.ssl_affect import predict_ssl_affect, train_ssl_affect_regressor  # noqa: E402
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

HANDCRAFTED_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
SSL_DIR = os.path.join("data", "IEMOCAP", "processed_clean_ssl")
VAD_RELEASE_ROOT = os.path.join(
    "data", "IEMOCAP_full_release_withoutVideos_audioOnly", "IEMOCAP_full_release"
)
KG_PATHS = {
    "3level": os.path.join("knowledge", "v3_affect_3level"),
    "binary": os.path.join("knowledge", "v3_affect_binary"),
}
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")
REPRESENTATIONS = ("handcrafted", "ssl", "hybrid")
ORACLE_CONFIGS = ("O0", "O1", "O2", "O3")
SCHEMES = ("3level", "binary")
BOUNDARY_BAND = 0.5  # +-0.5 diem tren thang Likert 1-5 quanh moi nguong discretize
HOLM_ALPHA = 0.05
EXACT_MCNEMAR_THRESHOLD = 25  # b+c < nguong nay -> dung exact binomial, khong xap xi chi-square

RUN_DIR = os.path.join(
    "experiments", "runs", f"iemocap_oracle_experiment_{date.today().isoformat().replace('-', '_')}"
)


# ---------------------------------------------------------------------------
# Data loading - tai dung dung logic da co o run_iemocap_ssl_hybrid_experiment.py
# ---------------------------------------------------------------------------

def _session_of(speaker_id):
    return int(speaker_id[3:5])


def load_handcrafted_split(split):
    path = os.path.join(HANDCRAFTED_DIR, f"{split}_features.jsonl")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("error"):
                continue
            rows[rec["audio_id"]] = {
                "audio_id": rec["audio_id"],
                "emotion": rec["emotion"],
                "speaker_id": rec["speaker_id"],
                "features": AcousticFeatures(**rec["features"]),
            }
    return rows


def load_ssl_split(split):
    path = os.path.join(SSL_DIR, f"{split}_embeddings.jsonl")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("error"):
                continue
            rows[rec["audio_id"]] = np.asarray(rec["embedding"], dtype=float)
    return rows


def join_rows(split):
    handcrafted = load_handcrafted_split(split)
    ssl = load_ssl_split(split)
    common_ids = sorted(set(handcrafted) & set(ssl))
    missing = (set(handcrafted) | set(ssl)) - set(common_ids)
    dropped = []
    if missing:
        print(f"{split}: bo {len(missing)} sample lech giua hand-crafted va SSL (loi trich o 1 trong 2 nguon).")
        dropped.extend(sorted(missing))
    rows = []
    for audio_id in common_ids:
        row = dict(handcrafted[audio_id])
        row["ssl_embedding"] = ssl[audio_id]
        rows.append(row)
    return rows, dropped


def join_vad(rows, vad_labels):
    kept, dropped = [], []
    for r in rows:
        if r["audio_id"] not in vad_labels:
            dropped.append(r["audio_id"])
            continue
        valence, activation, _dominance = vad_labels[r["audio_id"]]
        r["valence"], r["activation"] = valence, activation
        kept.append(r)
    return kept, dropped


# ---------------------------------------------------------------------------
# Regressor training / prediction - tai dung train_affect_regressor / train_ssl_affect_regressor
# ---------------------------------------------------------------------------

def train_regressors(rows):
    features = [r["features"] for r in rows]
    embeddings = [r["ssl_embedding"] for r in rows]
    valence = [r["valence"] for r in rows]
    arousal = [r["activation"] for r in rows]
    return {
        "hc_valence": train_affect_regressor(features, valence),
        "hc_arousal": train_affect_regressor(features, arousal),
        "ssl_valence": train_ssl_affect_regressor(embeddings, valence),
        "ssl_arousal": train_ssl_affect_regressor(embeddings, arousal),
    }


def predict_rep_va(rows, models):
    """Predicted (valence, arousal) cho tung representation, dung dung model da train.
    hybrid KHONG train rieng - tai dung model ssl cho valence, model handcrafted cho arousal
    (kien truc chon tren dev o run_iemocap_ssl_hybrid_experiment.py)."""
    hc_v = [predict_affect(r["features"], models["hc_valence"]) for r in rows]
    hc_a = [predict_affect(r["features"], models["hc_arousal"]) for r in rows]
    ssl_v = [predict_ssl_affect(r["ssl_embedding"], models["ssl_valence"]) for r in rows]
    ssl_a = [predict_ssl_affect(r["ssl_embedding"], models["ssl_arousal"]) for r in rows]
    return {
        "handcrafted": {"valence": hc_v, "arousal": hc_a},
        "ssl": {"valence": ssl_v, "arousal": ssl_a},
        "hybrid": {"valence": ssl_v, "arousal": hc_a},
    }


# ---------------------------------------------------------------------------
# Discretize + symbolic reasoning (instrumented: tra them trace/n_rules_fired/fallback/conflict)
# ---------------------------------------------------------------------------

def valence_concept(v_pred, scheme, threshold):
    if scheme == "3level":
        return "VALENCE_" + discretize_3level(v_pred)
    return "VALENCE_" + discretize_binary(v_pred, threshold, low_name="NEGATIVE", high_name="POSITIVE")


def arousal_concept(a_pred, threshold):
    return "AROUSAL_" + discretize_binary(a_pred, threshold)


def run_pipeline(valence_values, arousal_values, audio_ids, scheme, thresholds, kg):
    """Discretize + infer() cho 1 danh sach (valence, arousal) lien tuc - tra ve chi tiet day du
    cho tung sample (khong chi aggregate) de phuc vu error analysis/collision analysis ben duoi."""
    arousal_threshold, valence_threshold = thresholds
    results = []
    for audio_id, v, a in zip(audio_ids, valence_values, arousal_values):
        v_token = valence_concept(v, scheme, valence_threshold)
        a_token = arousal_concept(a, arousal_threshold)
        cp = ConceptPrediction(
            audio_id=audio_id,
            concepts=[ConceptToken(name=a_token, confidence=1.0), ConceptToken(name=v_token, confidence=1.0)],
        )
        is_conflict = False
        try:
            ep = infer(cp, kg)
            emotion = ep.emotion
            trace = ep.trace or []
        except ValueError:
            # dimension conflict trong facts dau vao - khong the xay ra vi discretize luon tra
            # dung 1 token/dimension, nhung van bat de khong silently sai nếu gia dinh sai.
            emotion, trace, is_conflict = None, [], True
        except RuntimeError:
            # >1 emotion fact suy ra dong thoi - khong the xay ra voi rule set hien tai (exhaustive
            # partition, xem module docstring), nhung van bat de fail loud dung tinh than engine.
            emotion, trace, is_conflict = None, [], True
        results.append({
            "audio_id": audio_id,
            "valence_concept": v_token,
            "arousal_concept": a_token,
            "emotion_pred": emotion if emotion is not None else "NO_MATCH",
            "is_fallback": emotion is None and not is_conflict,
            "is_conflict": is_conflict,
            "n_rules_fired": sum(1 for step in trace if step.rule_id != "none"),
            "trace_length": len(trace),
            "trace": [
                {"rule_id": s.rule_id, "premise": s.premise, "conclusion": s.conclusion, "explanation": s.explanation}
                for s in trace
            ],
        })
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred):
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    ua = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=list(EMOTIONS), average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(EMOTIONS), average=None, zero_division=0
    )
    per_class = {
        emo: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for emo, p, r, f, s in zip(EMOTIONS, precision, recall, f1, support)
    }
    cm = confusion_matrix(y_true, y_pred, labels=list(EMOTIONS) + ["NO_MATCH"]).tolist()
    n_fallback = sum(1 for p in y_pred if p == "NO_MATCH")
    return {
        "acc": float(acc),
        "ua": float(ua),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(EMOTIONS) + ["NO_MATCH"], "matrix": cm},
        "n_samples": len(y_true),
        "n_fallback_predictions": n_fallback,
    }


def concept_metrics(true_concepts, pred_concepts, labels):
    acc = sum(1 for t, p in zip(true_concepts, pred_concepts) if t == p) / len(true_concepts)
    macro_f1 = f1_score(true_concepts, pred_concepts, labels=labels, average="macro", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_concepts, pred_concepts, labels=labels, average=None, zero_division=0
    )
    per_class = {
        lbl: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for lbl, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
    cm = confusion_matrix(true_concepts, pred_concepts, labels=labels).tolist()
    dist_true = {lbl: true_concepts.count(lbl) for lbl in labels}
    dist_pred = {lbl: pred_concepts.count(lbl) for lbl in labels}
    return {
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "true_distribution": dist_true,
        "pred_distribution": dist_pred,
    }


def boundary_error_rate(true_values, pred_tokens, true_tokens, boundaries, band):
    """Trong so sample co predicted concept SAI (pred_token != true_token), ty le bao nhieu
    nam trong dai +-band quanh 1 trong cac discretization boundary (so voi gia tri THAT) - phan
    biet loi "ranh gioi" (gia tri that gan nguong, de hieu nham) voi loi "xa ranh gioi" (that su
    du doan sai huong, dang lo ngai hon)."""
    errors = [(v, p, t) for v, p, t in zip(true_values, pred_tokens, true_tokens) if p != t]
    if not errors:
        return {"n_errors": 0, "n_near_boundary": 0, "rate_near_boundary": None}
    n_near = sum(1 for v, _, _ in errors if any(abs(v - b) <= band for b in boundaries))
    return {
        "n_errors": len(errors),
        "n_near_boundary": n_near,
        "rate_near_boundary": n_near / len(errors),
        "band": band,
        "boundaries": boundaries,
    }


def mcnemar_test(correct_a, correct_b):
    """b = a-dung/b-sai, c = a-sai/b-dung. Exact binomial khi b+c nho (xap xi chi-square khong
    on dinh), chi-square voi continuity correction khi b+c >= EXACT_MCNEMAR_THRESHOLD."""
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, c in zip(correct_a, correct_b) if not a and c)
    n_discordant = b + c
    if n_discordant == 0:
        return {"method": "degenerate", "b": b, "c": c, "n_discordant": 0, "statistic": 0.0, "p_value": 1.0}
    if n_discordant < EXACT_MCNEMAR_THRESHOLD:
        result = binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided")
        return {"method": "exact_binomial", "b": b, "c": c, "n_discordant": n_discordant,
                "statistic": None, "p_value": float(result.pvalue)}
    chi2 = (abs(b - c) - 1) ** 2 / n_discordant
    # p-value chi-square df=1 qua CDF xap xi (khong them dependency scipy.stats.chi2 - dung
    # scipy.stats da import san cho phan nay thay vi tu viet CDF).
    from scipy.stats import chi2 as chi2_dist
    p_value = float(1 - chi2_dist.cdf(chi2, df=1))
    return {"method": "chi_square_continuity", "b": b, "c": c, "n_discordant": n_discordant,
            "statistic": float(chi2), "p_value": p_value}


def holm_correction(p_values):
    """Holm-Bonferroni: p_values la dict {key: p}. Tra ve dict {key: (p_adj, reject_at_0.05)}."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running_max = 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return {key: {"p_adjusted": adjusted[key], "reject_at_0.05": adjusted[key] < HOLM_ALPHA} for key, _ in items}


# ---------------------------------------------------------------------------
# Concept collision + empirical ceiling (Full Oracle, chung cho moi representation)
# ---------------------------------------------------------------------------

def collision_analysis(full_oracle_results, emotions_true):
    combos = defaultdict(list)
    for r, emo in zip(full_oracle_results, emotions_true):
        key = (r["valence_concept"], r["arousal_concept"])
        combos[key].append(emo)

    combo_stats = []
    total_dominant = 0
    n_ambiguous_samples = 0
    for key, emos in combos.items():
        dist = Counter(emos)
        dominant_emotion, dominant_count = dist.most_common(1)[0]
        total_dominant += dominant_count
        is_ambiguous = len(dist) > 1
        if is_ambiguous:
            n_ambiguous_samples += len(emos)
        combo_stats.append({
            "valence_concept": key[0],
            "arousal_concept": key[1],
            "n_samples": len(emos),
            "emotion_distribution": dict(dist),
            "dominant_emotion": dominant_emotion,
            "dominant_ratio": dominant_count / len(emos),
            "is_ambiguous": is_ambiguous,
        })
    n_total = len(emotions_true)
    ceiling = total_dominant / n_total if n_total else 0.0
    return {
        "n_unique_combinations": len(combos),
        "n_total_samples": n_total,
        "n_ambiguous_samples": n_ambiguous_samples,
        "rate_ambiguous_samples": n_ambiguous_samples / n_total if n_total else 0.0,
        "empirical_concept_ceiling": ceiling,
        "combinations": sorted(combo_stats, key=lambda c: -c["n_samples"]),
    }


# ---------------------------------------------------------------------------
# Error source analysis
# ---------------------------------------------------------------------------

def error_source_breakdown(y_true, pred_by_config):
    """pred_by_config: {"O0":[...], "O1":[...], "O2":[...], "O3":[...]} cung do dai y_true."""
    n = len(y_true)
    correct = {cfg: [p == t for p, t in zip(preds, y_true)] for cfg, preds in pred_by_config.items()}

    baseline_wrong = [i for i in range(n) if not correct["O0"][i]]
    fixed_by_v = [i for i in baseline_wrong if correct["O1"][i]]
    fixed_by_a = [i for i in baseline_wrong if correct["O2"][i]]
    fixed_by_full = [i for i in baseline_wrong if correct["O3"][i]]
    remaining_after_full = [i for i in baseline_wrong if not correct["O3"][i]]

    baseline_right = [i for i in range(n) if correct["O0"][i]]
    broken_by_v = [i for i in baseline_right if not correct["O1"][i]]
    broken_by_a = [i for i in baseline_right if not correct["O2"][i]]
    broken_by_full = [i for i in baseline_right if not correct["O3"][i]]

    overlap_v_and_a_fix = sorted(set(fixed_by_v) & set(fixed_by_a))

    return {
        "n_samples": n,
        "n_baseline_errors": len(baseline_wrong),
        "n_baseline_correct": len(baseline_right),
        "fixed_by_valence_oracle": {"count": len(fixed_by_v), "rate_of_baseline_errors": len(fixed_by_v) / len(baseline_wrong) if baseline_wrong else None, "indices": fixed_by_v},
        "fixed_by_arousal_oracle": {"count": len(fixed_by_a), "rate_of_baseline_errors": len(fixed_by_a) / len(baseline_wrong) if baseline_wrong else None, "indices": fixed_by_a},
        "fixed_by_full_oracle": {"count": len(fixed_by_full), "rate_of_baseline_errors": len(fixed_by_full) / len(baseline_wrong) if baseline_wrong else None, "indices": fixed_by_full},
        "remaining_after_full_oracle": {"count": len(remaining_after_full), "rate_of_baseline_errors": len(remaining_after_full) / len(baseline_wrong) if baseline_wrong else None, "indices": remaining_after_full},
        "broken_by_valence_oracle": {"count": len(broken_by_v), "rate_of_baseline_correct": len(broken_by_v) / len(baseline_right) if baseline_right else None, "indices": broken_by_v},
        "broken_by_arousal_oracle": {"count": len(broken_by_a), "rate_of_baseline_correct": len(broken_by_a) / len(baseline_right) if baseline_right else None, "indices": broken_by_a},
        "broken_by_full_oracle": {"count": len(broken_by_full), "rate_of_baseline_correct": len(broken_by_full) / len(baseline_right) if baseline_right else None, "indices": broken_by_full},
        "overlap_fixed_by_both_v_and_a": {"count": len(overlap_v_and_a_fix), "indices": overlap_v_and_a_fix},
        "note": "Khong cong truc tiep fixed_by_valence_oracle + fixed_by_arousal_oracle de suy "
                "ra fixed_by_full_oracle - 2 dimension co the tuong tac phi tuyen qua discretize+rules.",
    }


def pick_case_studies(test_rows, y_true, pred_by_config, pipeline_by_config, max_per_category=3):
    n = len(y_true)
    correct = {cfg: [p == t for p, t in zip(preds, y_true)] for cfg, preds in pred_by_config.items()}
    collision_key = defaultdict(list)
    for i in range(n):
        key = (pipeline_by_config["O3"][i]["valence_concept"], pipeline_by_config["O3"][i]["arousal_concept"])
        collision_key[key].append(i)

    categories = {
        "baseline_wrong_valence_oracle_right": [i for i in range(n) if not correct["O0"][i] and correct["O1"][i]],
        "baseline_wrong_arousal_oracle_right": [i for i in range(n) if not correct["O0"][i] and correct["O2"][i]],
        "only_full_oracle_fixes": [i for i in range(n) if not correct["O0"][i] and not correct["O1"][i] and not correct["O2"][i] and correct["O3"][i]],
        "full_oracle_still_wrong": [i for i in range(n) if not correct["O3"][i]],
        "baseline_right_oracle_breaks": [i for i in range(n) if correct["O0"][i] and not correct["O3"][i]],
    }
    ambiguous_combo_keys = [key for key, idxs in collision_key.items() if len(set(y_true[i] for i in idxs)) > 1]
    categories["ambiguous_same_concept_combo"] = [i for key in ambiguous_combo_keys[:1] for i in collision_key[key]]

    def describe(i):
        return {
            "audio_id": test_rows[i]["audio_id"],
            "speaker_id": test_rows[i]["speaker_id"],
            "true_emotion": y_true[i],
            "pred_emotion_by_config": {cfg: pred_by_config[cfg][i] for cfg in ORACLE_CONFIGS},
            "true_valence": test_rows[i]["valence"],
            "true_arousal": test_rows[i]["activation"],
            "concepts_by_config": {
                cfg: {"valence": pipeline_by_config[cfg][i]["valence_concept"], "arousal": pipeline_by_config[cfg][i]["arousal_concept"]}
                for cfg in ORACLE_CONFIGS
            },
            "trace_O0": pipeline_by_config["O0"][i]["trace"],
            "trace_O3": pipeline_by_config["O3"][i]["trace"],
            "is_fallback_O0": pipeline_by_config["O0"][i]["is_fallback"],
            "is_conflict_O0": pipeline_by_config["O0"][i]["is_conflict"],
        }

    return {cat: [describe(i) for i in idxs[:max_per_category]] for cat, idxs in categories.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    vad_labels = load_vad_labels(VAD_RELEASE_ROOT)

    train_raw, train_dropped_join = join_rows("train")
    test_raw, test_dropped_join = join_rows("test")
    all_train_rows, train_dropped_vad = join_vad(train_raw, vad_labels)
    test_rows, test_dropped_vad = join_vad(test_raw, vad_labels)

    sample_accounting = {
        "train": {"n_handcrafted_ssl_joined": len(train_raw), "dropped_join_mismatch": train_dropped_join,
                   "n_with_vad": len(all_train_rows), "dropped_no_vad_label": train_dropped_vad},
        "test": {"n_handcrafted_ssl_joined": len(test_raw), "dropped_join_mismatch": test_dropped_join,
                  "n_with_vad": len(test_rows), "dropped_no_vad_label": test_dropped_vad},
    }
    print(f"Sample accounting: train n={len(all_train_rows)} (dropped {len(train_dropped_join)+len(train_dropped_vad)}), "
          f"test n={len(test_rows)} (dropped {len(test_dropped_join)+len(test_dropped_vad)})")

    models = train_regressors(all_train_rows)
    pred_test = predict_rep_va(test_rows, models)

    arousal_threshold = statistics.median(r["activation"] for r in all_train_rows)
    valence_threshold = statistics.median(r["valence"] for r in all_train_rows)
    thresholds = (arousal_threshold, valence_threshold)
    print(f"Frozen thresholds (train true V/A median): arousal={arousal_threshold:.4f}  valence={valence_threshold:.4f}")

    true_valence = [r["valence"] for r in test_rows]
    true_arousal = [r["activation"] for r in test_rows]
    y_true = [r["emotion"] for r in test_rows]
    audio_ids = [r["audio_id"] for r in test_rows]

    kgs = {scheme: load_kg(path) for scheme, path in KG_PATHS.items()}

    # --- Chay toan bo O0-O3 cho moi representation x scheme ---
    all_results = {}  # (rep, scheme) -> {config: {"pipeline": [...], "metrics": {...}}}
    full_oracle_cache = {}  # scheme -> pipeline results (dung chung moi representation)

    for scheme in SCHEMES:
        full_oracle_cache[scheme] = run_pipeline(true_valence, true_arousal, audio_ids, scheme, thresholds, kgs[scheme])

    for rep in REPRESENTATIONS:
        pred_v, pred_a = pred_test[rep]["valence"], pred_test[rep]["arousal"]
        for scheme in SCHEMES:
            kg = kgs[scheme]
            config_pipelines = {
                "O0": run_pipeline(pred_v, pred_a, audio_ids, scheme, thresholds, kg),
                "O1": run_pipeline(true_valence, pred_a, audio_ids, scheme, thresholds, kg),
                "O2": run_pipeline(pred_v, true_arousal, audio_ids, scheme, thresholds, kg),
                "O3": full_oracle_cache[scheme],
            }
            config_metrics = {
                cfg: classification_metrics(y_true, [row["emotion_pred"] for row in pipeline])
                for cfg, pipeline in config_pipelines.items()
            }
            all_results[(rep, scheme)] = {"pipeline": config_pipelines, "metrics": config_metrics}

    # --- In bang 1 ---
    print("\n=== Bang 1: Oracle Experiment ===")
    table1_rows = []
    for scheme in SCHEMES:
        for rep in REPRESENTATIONS:
            m0 = all_results[(rep, scheme)]["metrics"]["O0"]
            for cfg in ("O0", "O1", "O2"):
                m = all_results[(rep, scheme)]["metrics"][cfg]
                delta = m["acc"] - m0["acc"]
                table1_rows.append({"representation": rep, "scheme": scheme, "config": cfg,
                                     "acc": m["acc"], "ua": m["ua"], "macro_f1": m["macro_f1"], "delta_acc": delta})
                print(f"  {rep:12s} {scheme:8s} {cfg}  acc={m['acc']:.4f} ua={m['ua']:.4f} macroF1={m['macro_f1']:.4f} deltaAcc={delta:+.4f}")
        m3 = classification_metrics(y_true, [row["emotion_pred"] for row in full_oracle_cache[scheme]])
        deltas_vs = {rep: m3["acc"] - all_results[(rep, scheme)]["metrics"]["O0"]["acc"] for rep in REPRESENTATIONS}
        table1_rows.append({"representation": "shared", "scheme": scheme, "config": "O3",
                             "acc": m3["acc"], "ua": m3["ua"], "macro_f1": m3["macro_f1"], "delta_acc_vs": deltas_vs})
        print(f"  {'shared':12s} {scheme:8s} O3  acc={m3['acc']:.4f} ua={m3['ua']:.4f} macroF1={m3['macro_f1']:.4f} "
              f"deltaAcc_vs={{{', '.join(f'{k}:{v:+.4f}' for k, v in deltas_vs.items())}}}")

    # --- Concept prediction metrics (6.2), tren O0 cua moi representation ---
    concept_results = {}
    for rep in REPRESENTATIONS:
        for scheme in SCHEMES:
            pipeline0 = all_results[(rep, scheme)]["pipeline"]["O0"]
            pipeline3 = full_oracle_cache[scheme]
            pred_v_tok = [row["valence_concept"] for row in pipeline0]
            true_v_tok = [row["valence_concept"] for row in pipeline3]
            pred_a_tok = [row["arousal_concept"] for row in pipeline0]
            true_a_tok = [row["arousal_concept"] for row in pipeline3]

            valence_labels = ["VALENCE_NEGATIVE", "VALENCE_NEUTRAL", "VALENCE_POSITIVE"] if scheme == "3level" else ["VALENCE_NEGATIVE", "VALENCE_POSITIVE"]
            arousal_labels = ["AROUSAL_LOW", "AROUSAL_HIGH"]
            v_boundaries = [2.0, 4.0] if scheme == "3level" else [valence_threshold]
            a_boundaries = [arousal_threshold]

            concept_results[(rep, scheme)] = {
                "valence": concept_metrics(true_v_tok, pred_v_tok, valence_labels),
                "arousal": concept_metrics(true_a_tok, pred_a_tok, arousal_labels),
                "valence_boundary_errors": boundary_error_rate(true_valence, pred_v_tok, true_v_tok, v_boundaries, BOUNDARY_BAND),
                "arousal_boundary_errors": boundary_error_rate(true_arousal, pred_a_tok, true_a_tok, a_boundaries, BOUNDARY_BAND),
            }

    # --- Rule/reasoning stats (6.3) ---
    reasoning_stats = {}
    for (rep, scheme), res in all_results.items():
        for cfg, pipeline in res["pipeline"].items():
            key = f"{rep}_{scheme}_{cfg}"
            n = len(pipeline)
            reasoning_stats[key] = {
                "rule_coverage": sum(1 for r in pipeline if not r["is_fallback"] and not r["is_conflict"]) / n,
                "fallback_rate": sum(1 for r in pipeline if r["is_fallback"]) / n,
                "conflict_rate": sum(1 for r in pipeline if r["is_conflict"]) / n,
                "mean_rules_fired": sum(r["n_rules_fired"] for r in pipeline) / n,
                "mean_trace_length": sum(r["trace_length"] for r in pipeline) / n,
            }

    # --- Concept collision + empirical ceiling (muc 7), tren Full Oracle (shared) ---
    collision_results = {scheme: collision_analysis(full_oracle_cache[scheme], y_true) for scheme in SCHEMES}
    print("\n=== Bang 2: Concept Representation Analysis ===")
    table2_rows = []
    for scheme in SCHEMES:
        hybrid_acc = all_results[("hybrid", scheme)]["metrics"]["O0"]["acc"]
        full_oracle_acc = classification_metrics(y_true, [row["emotion_pred"] for row in full_oracle_cache[scheme]])["acc"]
        ceiling = collision_results[scheme]["empirical_concept_ceiling"]
        oracle_gain = full_oracle_acc - hybrid_acc
        rule_to_ceiling_gap = ceiling - full_oracle_acc
        table2_rows.append({"scheme": scheme, "hybrid_acc": hybrid_acc, "full_oracle_acc": full_oracle_acc,
                             "concept_ceiling": ceiling, "oracle_gain": oracle_gain, "rule_to_ceiling_gap": rule_to_ceiling_gap})
        print(f"  {scheme:8s} hybrid_acc={hybrid_acc:.4f} full_oracle_acc={full_oracle_acc:.4f} "
              f"ceiling={ceiling:.4f} oracle_gain={oracle_gain:+.4f} rule_to_ceiling_gap={rule_to_ceiling_gap:+.4f}")

    # --- McNemar (6.4) + Holm correction ---
    mcnemar_results = {}
    p_values_for_holm = {}
    for rep in REPRESENTATIONS:
        for scheme in SCHEMES:
            pipeline = all_results[(rep, scheme)]["pipeline"]
            correct = {cfg: [row["emotion_pred"] == t for row, t in zip(pipeline[cfg], y_true)] for cfg in ORACLE_CONFIGS}
            for other in ("O1", "O2", "O3"):
                key = f"{rep}_{scheme}_O0_vs_{other}"
                test_result = mcnemar_test(correct["O0"], correct[other])
                mcnemar_results[key] = test_result
                p_values_for_holm[key] = test_result["p_value"]
    holm_results = holm_correction(p_values_for_holm)
    for key in mcnemar_results:
        mcnemar_results[key]["holm_adjusted_p"] = holm_results[key]["p_adjusted"]
        mcnemar_results[key]["reject_at_0.05_holm"] = holm_results[key]["reject_at_0.05"]

    print("\n=== McNemar O0 vs O1/O2/O3 (Holm-corrected tren toan bo 18 so sanh) ===")
    for key, r in mcnemar_results.items():
        print(f"  {key:32s} method={r['method']:18s} b={r['b']:4d} c={r['c']:4d} p={r['p_value']:.4f} "
              f"p_holm={r['holm_adjusted_p']:.4f} reject={r['reject_at_0.05_holm']}")

    # --- Error source analysis (muc 9) ---
    error_analysis = {}
    case_studies = {}
    for rep in REPRESENTATIONS:
        for scheme in SCHEMES:
            pipeline = all_results[(rep, scheme)]["pipeline"]
            pred_by_config = {cfg: [row["emotion_pred"] for row in pipeline[cfg]] for cfg in ORACLE_CONFIGS}
            error_analysis[(rep, scheme)] = error_source_breakdown(y_true, pred_by_config)
            if rep == "hybrid":  # case studies chi tiet cho representation dang duoc de xuat (hybrid)
                case_studies[scheme] = pick_case_studies(test_rows, y_true, pred_by_config, pipeline)

    print("\n=== Bang 3: Error Source Analysis (representation=hybrid) ===")
    table3_rows = []
    for scheme in SCHEMES:
        ea = error_analysis[("hybrid", scheme)]
        n_err = ea["n_baseline_errors"]
        for label, node in (
            ("Errors corrected by Valence Oracle", ea["fixed_by_valence_oracle"]),
            ("Errors corrected by Arousal Oracle", ea["fixed_by_arousal_oracle"]),
            ("Errors corrected by Full Oracle", ea["fixed_by_full_oracle"]),
            ("Errors remaining after Full Oracle", ea["remaining_after_full_oracle"]),
        ):
            pct = node["rate_of_baseline_errors"]
            table3_rows.append({"scheme": scheme, "category": label, "count": node["count"],
                                 "percentage_of_baseline_errors": pct, "denominator": n_err})
            print(f"  [{scheme}] {label:40s} count={node['count']:4d} ({pct*100:.1f}% cua {n_err} baseline errors)" if pct is not None else f"  [{scheme}] {label}: N/A")
        broken = ea["broken_by_full_oracle"]
        n_correct = ea["n_baseline_correct"]
        table3_rows.append({"scheme": scheme, "category": "Correct predictions broken by Oracle",
                             "count": broken["count"], "percentage_of_baseline_correct": broken["rate_of_baseline_correct"], "denominator": n_correct})
        print(f"  [{scheme}] Correct predictions broken by Full Oracle  count={broken['count']:4d} ({broken['rate_of_baseline_correct']*100:.1f}% cua {n_correct} baseline correct)")
        amb = collision_results[scheme]["n_ambiguous_samples"]
        amb_rate = collision_results[scheme]["rate_ambiguous_samples"]
        table3_rows.append({"scheme": scheme, "category": "Ambiguous concept combinations",
                             "count": amb, "percentage_of_total": amb_rate, "denominator": collision_results[scheme]["n_total_samples"]})
        print(f"  [{scheme}] Ambiguous concept combinations  count={amb:4d} ({amb_rate*100:.1f}% cua {collision_results[scheme]['n_total_samples']} test samples)")

    # --- Luu output ---
    metrics = {
        "run_at": date.today().isoformat(),
        "note": "Session 5 (test) da duoc dung o cac thuc nghiem truoc (ssl_affect, ssl_hybrid) - "
                "toan bo phan tich Oracle o day la POST-HOC/EXPLORATORY DIAGNOSTIC, khong phai "
                "danh gia doc lap/generalization moi.",
        "sample_accounting": sample_accounting,
        "frozen_thresholds": {"arousal_threshold": arousal_threshold, "valence_threshold": valence_threshold},
        "table1_oracle_experiment": table1_rows,
        "table2_concept_representation": table2_rows,
        "table3_error_source_analysis_hybrid": table3_rows,
        "concept_prediction_metrics": {f"{rep}_{scheme}": v for (rep, scheme), v in concept_results.items()},
        "reasoning_stats": reasoning_stats,
        "collision_analysis": collision_results,
        "mcnemar": mcnemar_results,
        "error_analysis_all_representations": {f"{rep}_{scheme}": v for (rep, scheme), v in error_analysis.items()},
        "case_studies_hybrid": case_studies,
    }
    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Per-sample predictions (test set), machine-readable
    per_sample_path = os.path.join(RUN_DIR, "per_sample_predictions.jsonl")
    with open(per_sample_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(test_rows):
            rec = {
                "audio_id": row["audio_id"], "speaker_id": row["speaker_id"], "emotion_true": y_true[i],
                "valence_true": true_valence[i], "arousal_true": true_arousal[i],
            }
            for rep in REPRESENTATIONS:
                rec[f"valence_pred_{rep}"] = pred_test[rep]["valence"][i]
                rec[f"arousal_pred_{rep}"] = pred_test[rep]["arousal"][i]
                for scheme in SCHEMES:
                    for cfg in ORACLE_CONFIGS:
                        rec[f"emotion_pred_{rep}_{scheme}_{cfg}"] = all_results[(rep, scheme)]["pipeline"][cfg][i]["emotion_pred"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nKet qua da luu: {RUN_DIR}/metrics.json")
    print(f"Per-sample predictions: {per_sample_path}")
    print("\nReproduce: python scripts/run_iemocap_oracle_experiment.py "
          "(can data/IEMOCAP/processed_clean/, data/IEMOCAP/processed_clean_ssl/, "
          "data/IEMOCAP_full_release_withoutVideos_audioOnly/ da co san; random_state=42 co dinh "
          "trong train_affect_regressor/train_ssl_affect_regressor)")


if __name__ == "__main__":
    main()
