"""So sanh affect pipeline tren 2 nguon representation: SSL embedding (HuBERT-base,
perception/ssl_affect.py) vs hand-crafted acoustic feature (perception/affect.py) - cung
target VAD thuc, cung test split (audio_id giao nhau giua 2 nguon), cung KG discretize
(v3_affect_3level/v3_affect_binary) - doi chieu them majority baseline (giong
run_iemocap_affect_experiment.py).

Muc tieu: tra loi cau hoi de tai Giai doan 1 muc 2 (speech-to-concept tu mo hinh speech
representation co san) co thay doi chat luong affect pipeline khong, so voi hand-crafted
feature classic (F0/energy/rate/pause qua librosa) - khong phai de chon 1 trong 2 lam "chinh
thuc", ca 2 duong van chay song song (docs/ontology_design.md khong sua, chi them nhanh moi).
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
RUN_DIR = os.path.join(
    "experiments", "runs", f"iemocap_ssl_affect_experiment_{date.today().isoformat().replace('-', '_')}"
)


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
    """Ghep hand-crafted feature + SSL embedding theo audio_id, chỉ giữ sample có cả 2 (để so
    sánh cùng 1 tập, cùng thứ tự, cho McNemar hợp lệ — lỗi trích xuất ở 1 trong 2 nguồn là có
    thể xảy ra độc lập nhau, vd ffmpeg/librosa lỗi khác HuBERT forward lỗi)."""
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
    return y_true, y_pred, n_errors


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    vad_labels = load_vad_labels(VAD_RELEASE_ROOT)

    train_rows = join_vad(join_rows("train"), vad_labels)
    test_rows = join_vad(join_rows("test"), vad_labels)
    y_true = [r["emotion"] for r in test_rows]
    print(f"n_train={len(train_rows)}  n_test={len(test_rows)}")

    # --- Train 2 regressor (valence, arousal) x 2 nguon representation (hand-crafted, SSL) ---
    train_features = [r["features"] for r in train_rows]
    train_embeddings = [r["ssl_embedding"] for r in train_rows]
    train_valence = [r["valence"] for r in train_rows]
    train_arousal = [r["activation"] for r in train_rows]

    hc_valence_model = train_affect_regressor(train_features, train_valence)
    hc_arousal_model = train_affect_regressor(train_features, train_arousal)
    ssl_valence_model = train_ssl_affect_regressor(train_embeddings, train_valence)
    ssl_arousal_model = train_ssl_affect_regressor(train_embeddings, train_arousal)

    pred_hc_valence = [predict_affect(r["features"], hc_valence_model) for r in test_rows]
    pred_hc_arousal = [predict_affect(r["features"], hc_arousal_model) for r in test_rows]
    pred_ssl_valence = [predict_ssl_affect(r["ssl_embedding"], ssl_valence_model) for r in test_rows]
    pred_ssl_arousal = [predict_ssl_affect(r["ssl_embedding"], ssl_arousal_model) for r in test_rows]

    true_valence = [r["valence"] for r in test_rows]
    true_arousal = [r["activation"] for r in test_rows]

    regressor_quality = {
        "handcrafted_valence": {"mae": mae(pred_hc_valence, true_valence), "pearson_r": pearsonr(pred_hc_valence, true_valence)},
        "handcrafted_arousal": {"mae": mae(pred_hc_arousal, true_arousal), "pearson_r": pearsonr(pred_hc_arousal, true_arousal)},
        "ssl_valence": {"mae": mae(pred_ssl_valence, true_valence), "pearson_r": pearsonr(pred_ssl_valence, true_valence)},
        "ssl_arousal": {"mae": mae(pred_ssl_arousal, true_arousal), "pearson_r": pearsonr(pred_ssl_arousal, true_arousal)},
    }
    print("\n=== Chat luong regressor (test), hand-crafted vs SSL embedding ===")
    for name, q in regressor_quality.items():
        print(f"  {name:20s} MAE={q['mae']:.4f}  Pearson r={q['pearson_r']:.4f}")

    arousal_threshold = statistics.median(train_arousal)
    valence_threshold = statistics.median(train_valence)

    kg_3level = load_kg(KG_AFFECT_3LEVEL_PATH)
    kg_binary = load_kg(KG_AFFECT_BINARY_PATH)

    results = {}
    for source, v_pred, a_pred in (
        ("handcrafted", pred_hc_valence, pred_hc_arousal),
        ("ssl", pred_ssl_valence, pred_ssl_arousal),
    ):
        for scheme, kg in (("3level", kg_3level), ("binary", kg_binary)):
            yt, yp, n_err = eval_affect_rule(
                test_rows, v_pred, a_pred, arousal_threshold, valence_threshold, scheme, kg
            )
            acc = accuracy_score(yt, yp)
            f1 = f1_score(yt, yp, labels=list(EMOTIONS), average="macro", zero_division=0)
            results[f"affect_{source}_{scheme}"] = {"acc": acc, "macro_f1": f1, "n_errors": n_err, "y_pred": yp}

    majority_class = Counter(r["emotion"] for r in train_rows).most_common(1)[0][0]
    maj_pred = [majority_class] * len(test_rows)
    results["majority"] = {
        "acc": accuracy_score(y_true, maj_pred), "macro_f1": None, "n_errors": 0, "y_pred": maj_pred,
    }

    print("\n=== Bang so sanh (test, cung split) ===")
    for key, r in results.items():
        f1_str = f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "N/A"
        print(f"  {key:28s} acc={r['acc']:.4f}  macroF1={f1_str}  n_errors={r['n_errors']}")

    print("\n=== McNemar: SSL vs hand-crafted (cung scheme discretize) ===")
    for scheme in ("3level", "binary"):
        correct_ssl = [p == t for p, t in zip(results[f"affect_ssl_{scheme}"]["y_pred"], y_true)]
        correct_hc = [p == t for p, t in zip(results[f"affect_handcrafted_{scheme}"]["y_pred"], y_true)]
        chi2, b, c = mcnemar(correct_ssl, correct_hc)
        print(f"  {scheme:8s} chi2={chi2:6.2f}  (ssl-right/hc-wrong={b}, ssl-wrong/hc-right={c})")

    metrics = {
        "dataset": "IEMOCAP clean (Session 5 test), SSL embedding (HuBERT-base) vs hand-crafted acoustic feature",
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
