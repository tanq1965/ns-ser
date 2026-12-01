"""Chon kien truc per-target (Valence lay tu nguon nao, Arousal lay tu nguon nao: hand-crafted
feature hay SSL embedding) bang 1 dev set tach rieng tu TRAIN, KHONG dung den test (Session 5)
cho den khi da chon xong kien truc - tranh test-set leakage/HARKing (run_iemocap_ssl_affect_
experiment.py cho thay Valence r thang ve SSL nhung Arousal r thang ve hand-crafted; neu dung
chinh so do tren TEST de quyet dinh kien truc roi bao cao lai accuracy tren CUNG test, so lieu
se bi lac quan gia).

Quy trinh 2 buoc, split theo Session (dung nguyen tac IEMOCAP: Session 1-4 = train, Session 5 =
test, khong doi):
  1. Chon kien truc tren DEV: train 4 regressor (hc_valence, hc_arousal, ssl_valence,
     ssl_arousal) CHI tren Session 1-3 (train_inner). Voi moi to hop (valence_source x
     arousal_source) trong {hand-crafted, ssl}^2 va moi scheme discretize (3level/binary), danh
     gia accuracy/macroF1 tren Session 4 (dev, chua tung dung de train). Chon to hop thang
     THEO TUNG SCHEME tren dev.
  2. Train lai CHINH 2 regressor (dung nguon da thang) tren TOAN BO train (Session 1-4, giong
     quy uoc cac script affect khac) roi danh gia 1 LAN DUY NHAT tren test (Session 5) - khong
     quay lai sua kien truc sau buoc nay.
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
from perception.datasets.iemocap_vad import load_vad_labels  # noqa: E402
from perception.ssl_affect import predict_ssl_affect, train_ssl_affect_regressor  # noqa: E402
from perception.types import AcousticFeatures  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

HANDCRAFTED_DIR = os.path.join("data", "IEMOCAP", "processed_clean")
SSL_DIR = os.path.join("data", "IEMOCAP", "processed_clean_ssl")
VAD_RELEASE_ROOT = os.path.join(
    "data", "IEMOCAP_full_release_withoutVideos_audioOnly", "IEMOCAP_full_release"
)
KG_AFFECT_3LEVEL_PATH = os.path.join("knowledge", "v3_affect_3level")
KG_AFFECT_BINARY_PATH = os.path.join("knowledge", "v3_affect_binary")
EMOTIONS = ("ANGER", "HAPPY", "NEUTRAL", "SAD")
DEV_SESSION = 4  # Session 1-3 = train_inner, Session 4 = dev (khong dung Session 5/test)
RUN_DIR = os.path.join(
    "experiments", "runs", f"iemocap_ssl_hybrid_experiment_{date.today().isoformat().replace('-', '_')}"
)


def _session_of(speaker_id):
    # speaker_id dang "Ses04M" (perception.datasets.iemocap.parse_speaker_id) -> 2 ky tu so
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
    if missing:
        print(f"{split}: bo {len(missing)} sample lech giua hand-crafted va SSL (loi trich o 1 trong 2 nguon).")
    rows = []
    for audio_id in common_ids:
        row = dict(handcrafted[audio_id])
        row["ssl_embedding"] = ssl[audio_id]
        rows.append(row)
    return rows


def join_vad(rows, vad_labels):
    for r in rows:
        valence, activation, _dominance = vad_labels[r["audio_id"]]
        r["valence"], r["activation"] = valence, activation
    return rows


def mae(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.abs(a - b)))


def pearsonr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1])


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


def predict_all(rows, models):
    return {
        "hc_valence": [predict_affect(r["features"], models["hc_valence"]) for r in rows],
        "hc_arousal": [predict_affect(r["features"], models["hc_arousal"]) for r in rows],
        "ssl_valence": [predict_ssl_affect(r["ssl_embedding"], models["ssl_valence"]) for r in rows],
        "ssl_arousal": [predict_ssl_affect(r["ssl_embedding"], models["ssl_arousal"]) for r in rows],
    }


def eval_combo(rows, valence_pred, arousal_pred, arousal_threshold, valence_threshold, scheme, kg):
    y_true, y_pred = [], []
    n_errors = 0
    for r, v_pred, a_pred in zip(rows, valence_pred, arousal_pred):
        arousal_token = "AROUSAL_" + discretize_binary(a_pred, arousal_threshold)
        if scheme == "3level":
            valence_token = "VALENCE_" + discretize_3level(v_pred)
        else:
            valence_token = "VALENCE_" + discretize_binary(
                v_pred, valence_threshold, low_name="NEGATIVE", high_name="POSITIVE"
            )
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
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=list(EMOTIONS), average="macro", zero_division=0)
    return acc, f1, n_errors, y_true, y_pred


def mcnemar(correct_a, correct_b):
    b = sum(1 for a, c in zip(correct_a, correct_b) if a and not c)
    c = sum(1 for a, c in zip(correct_a, correct_b) if not a and c)
    if b + c == 0:
        return 0.0, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return chi2, b, c


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    vad_labels = load_vad_labels(VAD_RELEASE_ROOT)

    all_train_rows = join_vad(join_rows("train"), vad_labels)
    test_rows = join_vad(join_rows("test"), vad_labels)

    train_inner_rows = [r for r in all_train_rows if _session_of(r["speaker_id"]) <= 3]
    dev_rows = [r for r in all_train_rows if _session_of(r["speaker_id"]) == DEV_SESSION]
    print(f"train_inner (Session 1-3): {len(train_inner_rows)}  dev (Session {DEV_SESSION}): {len(dev_rows)}  test (Session 5): {len(test_rows)}")

    kg_3level = load_kg(KG_AFFECT_3LEVEL_PATH)
    kg_binary = load_kg(KG_AFFECT_BINARY_PATH)
    sources = ("hc", "ssl")

    # --- Buoc 1: chon kien truc tren dev (Session 4), train CHI tren Session 1-3 ---
    dev_models = train_regressors(train_inner_rows)
    dev_pred = predict_all(dev_rows, dev_models)
    dev_arousal_threshold = statistics.median(r["activation"] for r in train_inner_rows)
    dev_valence_threshold = statistics.median(r["valence"] for r in train_inner_rows)

    dev_results = {}
    for v_src in sources:
        for a_src in sources:
            for scheme, kg in (("3level", kg_3level), ("binary", kg_binary)):
                acc, f1, n_err, _, _ = eval_combo(
                    dev_rows,
                    dev_pred[f"{v_src}_valence"],
                    dev_pred[f"{a_src}_arousal"],
                    dev_arousal_threshold,
                    dev_valence_threshold,
                    scheme,
                    kg,
                )
                dev_results[(v_src, a_src, scheme)] = {"acc": acc, "macro_f1": f1, "n_errors": n_err}

    print("\n=== Buoc 1: chon kien truc tren DEV (Session 4), KHONG dung test ===")
    best_combo = {}
    for scheme in ("3level", "binary"):
        print(f"  scheme={scheme}")
        for v_src in sources:
            for a_src in sources:
                r = dev_results[(v_src, a_src, scheme)]
                print(f"    valence={v_src:4s} arousal={a_src:4s}  acc={r['acc']:.4f}  macroF1={r['macro_f1']:.4f}")
        best = max(((v, a) for v in sources for a in sources), key=lambda va: dev_results[(va[0], va[1], scheme)]["macro_f1"])
        best_combo[scheme] = best
        print(f"  -> thang tren dev (macroF1): valence={best[0]}, arousal={best[1]}")

    # --- Buoc 2: train lai tren TOAN BO train (Session 1-4), danh gia 1 LAN DUY NHAT tren test ---
    final_models = train_regressors(all_train_rows)
    final_pred_train = predict_all(all_train_rows, final_models)
    final_pred_test = predict_all(test_rows, final_models)
    arousal_threshold = statistics.median(r["activation"] for r in all_train_rows)
    valence_threshold = statistics.median(r["valence"] for r in all_train_rows)

    true_valence_test = [r["valence"] for r in test_rows]
    true_arousal_test = [r["activation"] for r in test_rows]
    print("\n=== Chat luong regressor tren test (tham khao, khong dung de chon kien truc) ===")
    for name in ("hc_valence", "ssl_valence"):
        print(f"  {name:12s} MAE={mae(final_pred_test[name], true_valence_test):.4f}  r={pearsonr(final_pred_test[name], true_valence_test):.4f}")
    for name in ("hc_arousal", "ssl_arousal"):
        print(f"  {name:12s} MAE={mae(final_pred_test[name], true_arousal_test):.4f}  r={pearsonr(final_pred_test[name], true_arousal_test):.4f}")

    print("\n=== Buoc 2: danh gia 1 lan duy nhat tren TEST, dung kien truc da chon o buoc 1 ===")
    final_test_results = {}
    final_test_ypred = {}
    kg_by_scheme = {"3level": kg_3level, "binary": kg_binary}
    for scheme in ("3level", "binary"):
        v_src, a_src = best_combo[scheme]
        acc, f1, n_err, y_true, y_pred = eval_combo(
            test_rows,
            final_pred_test[f"{v_src}_valence"],
            final_pred_test[f"{a_src}_arousal"],
            arousal_threshold,
            valence_threshold,
            scheme,
            kg_by_scheme[scheme],
        )
        final_test_results[scheme] = {"valence_source": v_src, "arousal_source": a_src, "acc": acc, "macro_f1": f1, "n_errors": n_err}
        final_test_ypred[scheme] = {"y_true": y_true, "hybrid": y_pred}
        print(f"  scheme={scheme:8s} (valence={v_src}, arousal={a_src})  acc={acc:.4f}  macroF1={f1:.4f}")

    # Doi chieu voi full-SSL va full-hand-crafted tren CUNG test (tu run_iemocap_ssl_affect_experiment.py tinh lai o day cho tu cap)
    reference_results = {}
    reference_ypred = {}
    for v_src, a_src, label in (("hc", "hc", "full_handcrafted"), ("ssl", "ssl", "full_ssl")):
        for scheme in ("3level", "binary"):
            acc, f1, n_err, y_true, y_pred = eval_combo(
                test_rows,
                final_pred_test[f"{v_src}_valence"],
                final_pred_test[f"{a_src}_arousal"],
                arousal_threshold,
                valence_threshold,
                scheme,
                kg_by_scheme[scheme],
            )
            reference_results[f"{label}_{scheme}"] = {"acc": acc, "macro_f1": f1}
            reference_ypred[f"{label}_{scheme}"] = y_pred

    print("\n=== Doi chieu voi full-SSL / full-hand-crafted tren cung test ===")
    for key, r in reference_results.items():
        print(f"  {key:24s} acc={r['acc']:.4f}  macroF1={r['macro_f1']:.4f}")

    print("\n=== McNemar: hybrid vs full-SSL (baseline manh nhat hien co), cung test ===")
    mcnemar_results = {}
    for scheme in ("3level", "binary"):
        y_true = final_test_ypred[scheme]["y_true"]
        correct_hybrid = [p == t for p, t in zip(final_test_ypred[scheme]["hybrid"], y_true)]
        correct_ssl = [p == t for p, t in zip(reference_ypred[f"full_ssl_{scheme}"], y_true)]
        chi2, b, c = mcnemar(correct_hybrid, correct_ssl)
        mcnemar_results[scheme] = {"chi2": chi2, "hybrid_right_ssl_wrong": b, "hybrid_wrong_ssl_right": c}
        print(f"  {scheme:8s} chi2={chi2:6.2f}  (hybrid-right/ssl-wrong={b}, hybrid-wrong/ssl-right={c})")

    metrics = {
        "run_at": date.today().isoformat(),
        "dev_session": DEV_SESSION,
        "n_train_inner": len(train_inner_rows),
        "n_dev": len(dev_rows),
        "n_train_full": len(all_train_rows),
        "n_test": len(test_rows),
        "dev_selection": {f"{v}_{a}_{s}": dev_results[(v, a, s)] for v in sources for a in sources for s in ("3level", "binary")},
        "chosen_architecture": best_combo,
        "final_test_results": final_test_results,
        "reference_results_same_test": reference_results,
        "mcnemar_hybrid_vs_full_ssl": mcnemar_results,
    }
    with open(os.path.join(RUN_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nKet qua da luu: {RUN_DIR}/metrics.json")


if __name__ == "__main__":
    main()
