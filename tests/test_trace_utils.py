import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402
from reasoning.trace_utils import format_minimal_trace, minimal_trace  # noqa: E402

V2_VARIANTS = ["r2a", "r2a_prime", "r2b_on_a", "r2b_on_a_prime", "r2c_on_b_a_prime", "r2c_on_b_a"]
ALL_RULE_SETS = ["R1"] + V2_VARIANTS

ALL_COMBOS = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)))  # f0,energy,rate,pause,energy_top3


def _input_fact_names(f0: int, energy: int, rate: int, pause: int, energy_top3: int, include_energy_top3: bool) -> set:
    names = {
        "F0_HIGH" if f0 else "F0_LOW",
        "ENERGY_HIGH" if energy else "ENERGY_LOW",
        "RATE_FAST" if rate else "RATE_SLOW",
        "PAUSE_LONG" if pause else "PAUSE_SHORT",
    }
    if include_energy_top3:
        names.add("ENERGY_TOP_TERTILE" if energy_top3 else "ENERGY_LOWER_TERTILES")
    return names


def _make_concepts(names: set) -> ConceptPrediction:
    return ConceptPrediction(audio_id="test", concepts=[ConceptToken(n, 1.0) for n in names])


@pytest.fixture(scope="module")
def kgs():
    result = {"R1": load_kg(str(REPO_ROOT / "knowledge"))}
    for v in V2_VARIANTS:
        result[v] = load_kg(str(REPO_ROOT / "knowledge" / "v2" / v))
    return result


@pytest.mark.parametrize("rule_set", ALL_RULE_SETS)
@pytest.mark.parametrize("combo", ALL_COMBOS)
def test_minimal_trace_properties_hold_for_every_combo(kgs, rule_set, combo):
    f0, energy, rate, pause, energy_top3 = combo
    include_top3 = rule_set != "R1"
    input_facts = _input_fact_names(f0, energy, rate, pause, energy_top3, include_top3)

    result = infer(_make_concepts(input_facts), kgs[rule_set])
    assert result.emotion is not None, f"{rule_set} combo={combo}: no_match không mong đợi (đã xác nhận không xảy ra)"

    m_trace = minimal_trace(result.trace, result.emotion)

    # (1) buoc cuoi ket luan dung cam xuc infer() tra ve
    assert m_trace[-1].conclusion == result.emotion, (rule_set, combo, m_trace)

    # (2) moi tien de cua moi buoc la token dau vao HOAC ket luan cua 1 buoc TRUOC do
    earlier_conclusions = set()
    for step in m_trace:
        for p in step.premise:
            assert p in input_facts or p in earlier_conclusions, (
                f"{rule_set} combo={combo}: tien de '{p}' cua buoc '{step.rule_id}' "
                f"khong phai input fact va khong phai ket luan buoc truoc ({earlier_conclusions})"
            )
        earlier_conclusions.add(step.conclusion)

    # (3) khong co buoc nao ma ket luan khong duoc dung o buoc sau (tru buoc cuoi)
    for i, step in enumerate(m_trace[:-1]):
        used_later = any(step.conclusion in later.premise for later in m_trace[i + 1 :])
        assert used_later, f"{rule_set} combo={combo}: buoc '{step.rule_id}' (conclusion={step.conclusion}) khong duoc dung o buoc sau"

    # (4) luat threshold chi liet ke tien de THUC SU khop (tien de phai nam trong facts tai thoi diem do)
    facts_so_far = set(input_facts)
    for step in result.trace:  # kiem tren TRACE DAY DU (khong chi minimal) cho day du cac buoc threshold
        node_data = kgs[rule_set].nodes[step.rule_id] if step.rule_id in kgs[rule_set].nodes else None
        if node_data is not None and node_data.get("type") == "threshold":
            for p in step.premise:
                assert p in facts_so_far, f"{rule_set}: premise '{p}' cua threshold rule '{step.rule_id}' khong co trong facts"
        facts_so_far.add(step.conclusion)


@pytest.mark.parametrize("rule_set", ALL_RULE_SETS)
def test_minimal_trace_is_subset_of_full_trace(kgs, rule_set):
    include_top3 = rule_set != "R1"
    input_facts = _input_fact_names(1, 1, 1, 0, 1, include_top3)  # k=3, pause short, top3
    result = infer(_make_concepts(input_facts), kgs[rule_set])
    m_trace = minimal_trace(result.trace, result.emotion)
    full_rule_ids = [s.rule_id for s in result.trace]
    for step in m_trace:
        assert step.rule_id in full_rule_ids
    assert len(m_trace) <= len(result.trace)


def test_minimal_trace_handles_none_conclusion_as_full_trace():
    fake_trace = []
    assert minimal_trace(fake_trace, None) == []


# --- format_minimal_trace: ghi so tien de khop thuc te + nguong, khong ghi cung ---


def test_format_minimal_trace_threshold_shows_actual_counts_r1(kgs):
    # k=3 (ca 3 cao): R_AROUSAL_HIGH (threshold, min_matches=2, 3 input) khop CA 3 -> phai ghi (3/3, can 2)
    input_facts = _input_fact_names(1, 1, 1, 0, 1, include_energy_top3=False)
    result = infer(_make_concepts(input_facts), kgs["R1"])
    m_trace = minimal_trace(result.trace, result.emotion)
    text = format_minimal_trace(m_trace, kgs["R1"])
    assert "(3/3, cần 2)" in text
    assert "(2/3)" not in text  # khong ghi cung so cu


def test_format_minimal_trace_threshold_shows_exact_min_matches_count(kgs):
    # k=2 (F0,ENERGY cao, RATE thap): R_AROUSAL_HIGH khop dung 2/3 -> (2/3, can 2)
    input_facts = _input_fact_names(1, 1, 0, 0, 0, include_energy_top3=False)
    result = infer(_make_concepts(input_facts), kgs["R1"])
    m_trace = minimal_trace(result.trace, result.emotion)
    text = format_minimal_trace(m_trace, kgs["R1"])
    assert "(2/3, cần 2)" in text


def test_format_minimal_trace_all_type_rule_has_no_count_suffix(kgs):
    input_facts = _input_fact_names(1, 1, 1, 0, 1, include_energy_top3=False)
    result = infer(_make_concepts(input_facts), kgs["R1"])
    m_trace = minimal_trace(result.trace, result.emotion)
    text = format_minimal_trace(m_trace, kgs["R1"])
    # buoc "all" (R_ANGER) khong co phan "(.../..., can ...)"
    assert "→ ANGER" in text
    anger_part = text.split("→ ANGER")[0].split(";")[-1]
    assert "cần" not in anger_part


# --- hoi quy: infer() cua R1 va r2b_on_a_prime tren predictions_val.csv khong doi ---
#
# predictions_val.csv (run_20261117T181641Z) chi luu DUNG 1 cot "pred_infer" —
# cua bo DUOC CHON (r2b_on_a_prime), khong co cot rieng cho R1 (xem
# scripts/run_rule_v2_n1_val.py:build_pred_df). Vi vay:
# - r2b_on_a_prime: so TUNG DONG voi cot "pred_infer" da luu (0 lech).
# - R1: khong co cot rieng de so tung dong -> so UA tong hop (tinh lai bang
#   infer() thuan, khong qua evaluation.decomposition.ua_score) voi gia tri
#   da luu trong rule_v2_n1.json:r1_ua_val (= gia tri da kiem tai lap o Buoc 2b).

RUN_DIR = REPO_ROOT / "experiments" / "runs" / "run_20261117T181641Z"
N0_RUN_DIR = REPO_ROOT / "experiments" / "runs" / "run_20261117T170246Z"
R1_UA_VAL_REFERENCE = 0.2893042200788317


def test_infer_regression_r1_per_row_on_n0_predictions_val(kgs):
    """run_20261117T170246Z (nấc 0, B0) dùng đúng luật v1 (R1) — predictions_val.csv
    ở đó có pred_infer là CỦA R1 (không như run_20261117T181641Z, nơi pred_infer
    là của bộ được chọn r2b_on_a_prime)."""
    pred_path = N0_RUN_DIR / "predictions_val.csv"
    if not pred_path.exists():
        pytest.skip(
            f"Thiếu {pred_path} (experiments/runs/ bị gitignore, chỉ có trên máy đã chạy Bước 2b nấc 0)."
        )
    df = pd.read_csv(pred_path)
    kg = kgs["R1"]

    mismatches = []
    for row in df.itertuples():
        facts = _input_fact_names(row.tok_F0, row.tok_ENERGY, row.tok_RATE, row.tok_PAUSE, 0, False)
        result = infer(_make_concepts(facts), kg)
        if result.emotion != row.pred_infer:
            mismatches.append((row.audio_id, result.emotion, row.pred_infer))

    assert mismatches == [], f"R1 (vs nấc 0 B0): {len(mismatches)}/{len(df)} câu lệch: {mismatches[:5]}"


def test_infer_regression_r2b_on_a_prime_per_row_on_predictions_val(kgs):
    pred_path = RUN_DIR / "predictions_val.csv"
    if not pred_path.exists():
        pytest.skip(
            f"Thiếu {pred_path} (experiments/runs/ bị gitignore, chỉ có trên máy đã chạy Bước 2b nấc 1)."
        )
    df = pd.read_csv(pred_path)
    kg = kgs["r2b_on_a_prime"]

    mismatches = []
    for row in df.itertuples():
        facts = _input_fact_names(row.tok_F0, row.tok_ENERGY, row.tok_RATE, row.tok_PAUSE, row.energy_top_tertile, True)
        result = infer(_make_concepts(facts), kg)
        if result.emotion != row.pred_infer:
            mismatches.append((row.audio_id, result.emotion, row.pred_infer))

    assert mismatches == [], f"r2b_on_a_prime: {len(mismatches)}/{len(df)} câu lệch so với pred_infer đã lưu: {mismatches[:5]}"


def test_infer_regression_r1_ua_on_predictions_val(kgs):
    """predictions_val.csv không có cột riêng cho R1 (chỉ có bộ được chọn) —
    so UA tổng hợp tính lại thuần bằng infer() với giá trị đã kiểm tái lập
    ở Bước 2b (rule_v2_n1.json:r1_ua_val)."""
    pred_path = RUN_DIR / "predictions_val.csv"
    if not pred_path.exists():
        pytest.skip(
            f"Thiếu {pred_path} (experiments/runs/ bị gitignore, chỉ có trên máy đã chạy Bước 2b nấc 1)."
        )
    df = pd.read_csv(pred_path)
    kg = kgs["R1"]

    class_order = ["ANGER", "HAPPY", "NEUTRAL", "SAD"]
    preds = []
    for row in df.itertuples():
        facts = _input_fact_names(row.tok_F0, row.tok_ENERGY, row.tok_RATE, row.tok_PAUSE, row.energy_top_tertile, False)
        preds.append(infer(_make_concepts(facts), kg).emotion)

    y_true = df["emotion_4class"].to_numpy()
    y_pred = pd.Series(preds).to_numpy()
    recalls = []
    for cls in class_order:
        mask = y_true == cls
        if mask.sum() == 0:
            continue
        recalls.append(float((y_pred[mask] == cls).sum()) / float(mask.sum()))
    ua_r1 = sum(recalls) / len(recalls)

    assert abs(ua_r1 - R1_UA_VAL_REFERENCE) < 1e-12, f"UA R1 tính lại {ua_r1} khác tham chiếu {R1_UA_VAL_REFERENCE}"
