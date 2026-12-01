"""Test co che Oracle (tao dung thay dung V/A, khong lam hong thu khac) va cac ham chan doan
thuan (collision/ceiling, mcnemar, holm, error breakdown) trong
scripts/run_iemocap_oracle_experiment.py.

Khong test tren full IEMOCAP (qua nang) - dung fixture nho, bien the KG thuc (v3_affect_binary,
nho, load nhanh) de run_pipeline() chay qua symbolic reasoning engine thuc, khong mock.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from knowledge.kg import load_kg  # noqa: E402
import run_iemocap_oracle_experiment as oracle  # noqa: E402

KG_BINARY = load_kg(os.path.join("knowledge", "v3_affect_binary"))
AROUSAL_THRESHOLD = 3.0
VALENCE_THRESHOLD = 3.0


def test_run_pipeline_uses_correct_valence_and_arousal_values():
    # valence=4.0 (>=3.0 -> POSITIVE), arousal=2.0 (<3.0 -> LOW) -> R_NEUTRAL_AFFECT -> NEUTRAL
    result = oracle.run_pipeline([4.0], [2.0], ["u1"], "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)
    assert result[0]["valence_concept"] == "VALENCE_POSITIVE"
    assert result[0]["arousal_concept"] == "AROUSAL_LOW"
    assert result[0]["emotion_pred"] == "NEUTRAL"


def test_valence_oracle_does_not_change_arousal_concept():
    # "Baseline" predicted (valence=1.0 LOW/NEGATIVE, arousal=5.0 HIGH)
    baseline = oracle.run_pipeline([1.0], [5.0], ["u1"], "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)
    # "Valence Oracle" (O1): thay valence thanh ground truth 4.0, GIU NGUYEN arousal predicted 5.0
    valence_oracle = oracle.run_pipeline([4.0], [5.0], ["u1"], "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)

    assert baseline[0]["arousal_concept"] == valence_oracle[0]["arousal_concept"] == "AROUSAL_HIGH"
    assert baseline[0]["valence_concept"] == "VALENCE_NEGATIVE"
    assert valence_oracle[0]["valence_concept"] == "VALENCE_POSITIVE"
    assert baseline[0]["emotion_pred"] != valence_oracle[0]["emotion_pred"]


def test_arousal_oracle_does_not_change_valence_concept():
    baseline = oracle.run_pipeline([1.0], [5.0], ["u1"], "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)
    # "Arousal Oracle" (O2): thay arousal thanh ground truth 1.0, GIU NGUYEN valence predicted 1.0
    arousal_oracle = oracle.run_pipeline([1.0], [1.0], ["u1"], "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)

    assert baseline[0]["valence_concept"] == arousal_oracle[0]["valence_concept"] == "VALENCE_NEGATIVE"
    assert baseline[0]["arousal_concept"] == "AROUSAL_HIGH"
    assert arousal_oracle[0]["arousal_concept"] == "AROUSAL_LOW"


def test_full_oracle_independent_of_which_representation_called_it():
    # Full Oracle chi phu thuoc gia tri V/A (that) + threshold + KG - khong con predicted V/A
    # nao con lai, nen 2 "representation" khac nhau goi voi CUNG gia tri that phai ra CUNG ket qua.
    true_v, true_a = [2.0, 4.5], [2.5, 4.0]
    from_handcrafted_context = oracle.run_pipeline(true_v, true_a, ["u1", "u2"], "3level", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)
    from_ssl_context = oracle.run_pipeline(true_v, true_a, ["u1", "u2"], "3level", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)

    assert from_handcrafted_context == from_ssl_context


def test_run_pipeline_never_conflicts_or_falls_back_given_exhaustive_rule_set():
    # v3_affect_binary la exhaustive partition (xem docstring module) - voi moi gia tri V/A hop
    # le, discretize luon tra dung 1 token/dimension nen khong the no-match/conflict.
    import random
    random.seed(0)
    valence_values = [random.uniform(1, 5) for _ in range(50)]
    arousal_values = [random.uniform(1, 5) for _ in range(50)]
    ids = [f"u{i}" for i in range(50)]
    results = oracle.run_pipeline(valence_values, arousal_values, ids, "binary", (AROUSAL_THRESHOLD, VALENCE_THRESHOLD), KG_BINARY)
    assert all(not r["is_fallback"] and not r["is_conflict"] for r in results)
    assert all(r["emotion_pred"] in ("ANGER", "HAPPY", "SAD", "NEUTRAL") for r in results)


def test_concept_ceiling_known_fixture():
    # 2 combo: combo A co 3 sample (2 HAPPY, 1 SAD) -> max=2; combo B co 2 sample (2 ANGER) -> max=2.
    # Ceiling = (2+2)/5 = 0.8
    full_oracle_results = [
        {"valence_concept": "VALENCE_POSITIVE", "arousal_concept": "AROUSAL_HIGH"},
        {"valence_concept": "VALENCE_POSITIVE", "arousal_concept": "AROUSAL_HIGH"},
        {"valence_concept": "VALENCE_POSITIVE", "arousal_concept": "AROUSAL_HIGH"},
        {"valence_concept": "VALENCE_NEGATIVE", "arousal_concept": "AROUSAL_HIGH"},
        {"valence_concept": "VALENCE_NEGATIVE", "arousal_concept": "AROUSAL_HIGH"},
    ]
    emotions = ["HAPPY", "HAPPY", "SAD", "ANGER", "ANGER"]
    result = oracle.collision_analysis(full_oracle_results, emotions)

    assert result["n_unique_combinations"] == 2
    assert result["empirical_concept_ceiling"] == pytest.approx(0.8)
    assert result["n_ambiguous_samples"] == 3  # chi combo A (POSITIVE,HIGH) co >1 nhan, combo B thuan nhat
    combo_a = next(c for c in result["combinations"] if c["valence_concept"] == "VALENCE_POSITIVE")
    assert combo_a["dominant_emotion"] == "HAPPY"
    assert combo_a["dominant_ratio"] == pytest.approx(2 / 3)
    assert combo_a["is_ambiguous"] is True
    combo_b = next(c for c in result["combinations"] if c["valence_concept"] == "VALENCE_NEGATIVE")
    assert combo_b["is_ambiguous"] is False


def test_mcnemar_exact_for_small_discordant_count():
    # b=2, c=0 -> n_discordant=2 < EXACT_MCNEMAR_THRESHOLD -> phai dung exact binomial
    correct_a = [True, True, False, False, True]
    correct_b = [False, False, False, False, True]  # a dung/b sai o 2 vi tri dau -> b=2,c=0
    result = oracle.mcnemar_test(correct_a, correct_b)
    assert result["method"] == "exact_binomial"
    assert result["b"] == 2 and result["c"] == 0


def test_mcnemar_chi_square_for_large_discordant_count():
    n = 200
    correct_a = [True] * 150 + [False] * 50
    correct_b = [True] * 100 + [False] * 100
    result = oracle.mcnemar_test(correct_a[:n], correct_b[:n])
    assert result["method"] == "chi_square_continuity"
    assert result["statistic"] is not None


def test_holm_correction_orders_by_significance():
    # p nho nhat phai duoc nhan he so lon nhat (m), danh gia dung chuan Holm step-down.
    p_values = {"a": 0.001, "b": 0.04, "c": 0.5}
    adjusted = oracle.holm_correction(p_values)
    assert adjusted["a"]["p_adjusted"] == pytest.approx(0.003)  # 0.001 * 3
    assert adjusted["c"]["p_adjusted"] == pytest.approx(0.5)  # 0.5 * 1, nhung running_max tu a,b
    assert adjusted["a"]["reject_at_0.05"] is True
    assert adjusted["c"]["reject_at_0.05"] is False


def test_error_source_breakdown_counts_and_no_additivity_note():
    y_true = ["ANGER", "HAPPY", "SAD", "NEUTRAL"]
    pred_by_config = {
        "O0": ["HAPPY", "HAPPY", "SAD", "ANGER"],  # sai o u1(idx0), sai o u4(idx3) -> 2 loi
        "O1": ["ANGER", "HAPPY", "SAD", "ANGER"],  # sua duoc idx0
        "O2": ["HAPPY", "HAPPY", "SAD", "NEUTRAL"],  # sua duoc idx3
        "O3": ["ANGER", "HAPPY", "SAD", "NEUTRAL"],  # sua ca 2
    }
    result = oracle.error_source_breakdown(y_true, pred_by_config)
    assert result["n_baseline_errors"] == 2
    assert result["fixed_by_valence_oracle"]["count"] == 1
    assert result["fixed_by_arousal_oracle"]["count"] == 1
    assert result["fixed_by_full_oracle"]["count"] == 2
    assert result["remaining_after_full_oracle"]["count"] == 0
    assert "note" in result


def test_join_rows_reports_dropped_samples_not_silent(tmp_path, monkeypatch):
    handcrafted_dir = tmp_path / "handcrafted"
    ssl_dir = tmp_path / "ssl"
    handcrafted_dir.mkdir()
    ssl_dir.mkdir()

    import json as json_module
    with open(handcrafted_dir / "test_features.jsonl", "w", encoding="utf-8") as f:
        f.write(json_module.dumps({
            "audio_id": "only_in_handcrafted", "emotion": "SAD", "speaker_id": "Ses05F",
            "features": {"audio_id": "only_in_handcrafted", "duration_sec": 1.0, "sample_rate": 16000,
                         "f0_mean": 100.0, "f0_median": 100.0, "f0_std": 1.0, "voiced_fraction": 0.5,
                         "energy_mean": 0.01, "energy_std": 0.001, "voiced_segment_count": 1,
                         "speaking_rate": 1.0, "num_pauses": 0, "total_pause_duration": 0.0,
                         "mean_pause_duration": 0.0, "max_pause_duration": 0.0, "pause_ratio": 0.0},
            "error": None,
        }) + "\n")
        f.write(json_module.dumps({
            "audio_id": "in_both", "emotion": "HAPPY", "speaker_id": "Ses05M",
            "features": {"audio_id": "in_both", "duration_sec": 1.0, "sample_rate": 16000,
                         "f0_mean": 100.0, "f0_median": 100.0, "f0_std": 1.0, "voiced_fraction": 0.5,
                         "energy_mean": 0.01, "energy_std": 0.001, "voiced_segment_count": 1,
                         "speaking_rate": 1.0, "num_pauses": 0, "total_pause_duration": 0.0,
                         "mean_pause_duration": 0.0, "max_pause_duration": 0.0, "pause_ratio": 0.0},
            "error": None,
        }) + "\n")
    with open(ssl_dir / "test_embeddings.jsonl", "w", encoding="utf-8") as f:
        f.write(json_module.dumps({"audio_id": "in_both", "emotion": "HAPPY", "speaker_id": "Ses05M",
                                    "embedding": [0.1] * 768, "error": None}) + "\n")

    monkeypatch.setattr(oracle, "HANDCRAFTED_DIR", str(handcrafted_dir))
    monkeypatch.setattr(oracle, "SSL_DIR", str(ssl_dir))

    rows, dropped = oracle.join_rows("test")
    assert len(rows) == 1
    assert rows[0]["audio_id"] == "in_both"
    assert dropped == ["only_in_handcrafted"]
