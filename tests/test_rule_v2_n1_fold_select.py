import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_rule_v2_n1_fold_select import (  # noqa: E402
    chain_select,
    compute_rate_pause_tokens_eval,
    count_wins,
    select_a_variant,
)


def test_count_wins_basic():
    challenger = [0.5, 0.4, 0.6, 0.3, 0.9]
    incumbent = [0.4, 0.4, 0.5, 0.5, 0.1]
    # thang (challenger>incumbent) o fold 1,3,5 -> 3 thang (fold 2 bang, fold 4 thua)
    assert count_wins(challenger, incumbent) == 3


def test_select_a_variant_chooses_a_prime_when_wins_4_of_5():
    ua_a = [0.30, 0.40, 0.35, 0.50, 0.45]
    ua_a_prime = [0.35, 0.45, 0.30, 0.55, 0.50]  # thang fold 1,2,4,5 (4/5), thua fold 3
    variant, wins = select_a_variant(ua_a, ua_a_prime)
    assert wins == 4
    assert variant == "r2a_prime"


def test_select_a_variant_keeps_a_when_nobody_wins_4_of_5():
    ua_a = [0.40, 0.40, 0.40, 0.40, 0.40]
    ua_a_prime = [0.45, 0.45, 0.35, 0.35, 0.35]  # chi thang 2/5
    variant, wins = select_a_variant(ua_a, ua_a_prime)
    assert wins == 2
    assert variant == "r2a"


def test_select_a_variant_keeps_a_when_exactly_3_of_5_wins():
    """Bien: 3/5 chua du 4/5 -> van giu A (khong duoc lam tron len)."""
    ua_a = [0.40, 0.40, 0.40, 0.40, 0.40]
    ua_a_prime = [0.45, 0.45, 0.45, 0.35, 0.35]  # thang 3/5
    variant, wins = select_a_variant(ua_a, ua_a_prime)
    assert wins == 3
    assert variant == "r2a"


def test_chain_select_full_replacement_when_everyone_wins():
    sequence = [
        ("R1", [0.30, 0.30, 0.30, 0.30, 0.30]),
        ("A", [0.40, 0.40, 0.40, 0.40, 0.20]),  # thang R1 4/5
        ("B", [0.50, 0.50, 0.50, 0.50, 0.10]),  # thang A 4/5
        ("C", [0.60, 0.60, 0.60, 0.60, 0.05]),  # thang B 4/5
    ]
    result = chain_select(sequence)
    assert result["chosen"] == "C"
    assert len(result["steps"]) == 3
    assert all(step["replaced"] for step in result["steps"])


def test_chain_select_stops_at_first_non_replacement():
    """A khong thang duoc R1 (chi 2/5) -> dung chuoi tai R1, KHONG xet B/C dù
    B/C (neu duoc xet) se thang tuyet doi — chuoi phai dung dung cho dau tien."""
    sequence = [
        ("R1", [0.50, 0.50, 0.50, 0.50, 0.50]),
        ("A", [0.55, 0.45, 0.45, 0.45, 0.45]),  # thang R1 chi 1/5
        ("B", [0.90, 0.90, 0.90, 0.90, 0.90]),  # se thang tuyet doi neu duoc xet
        ("C", [0.95, 0.95, 0.95, 0.95, 0.95]),
    ]
    result = chain_select(sequence)
    assert result["chosen"] == "R1"
    assert len(result["steps"]) == 1  # chi so sanh A vs R1, khong di den B/C
    assert result["steps"][0]["replaced"] is False


def test_chain_select_stops_at_b_when_c_does_not_win():
    sequence = [
        ("R1", [0.30, 0.30, 0.30, 0.30, 0.30]),
        ("A", [0.40, 0.40, 0.40, 0.40, 0.20]),  # thang R1 4/5 -> thay
        ("B", [0.50, 0.50, 0.50, 0.50, 0.10]),  # thang A 4/5 -> thay
        ("C", [0.10, 0.10, 0.10, 0.10, 0.10]),  # thua B het -> KHONG thay, dung tai B
    ]
    result = chain_select(sequence)
    assert result["chosen"] == "B"
    assert len(result["steps"]) == 3
    assert result["steps"][0]["replaced"] is True
    assert result["steps"][1]["replaced"] is True
    assert result["steps"][2]["replaced"] is False


# --- bo sung: nguong RATE/PAUSE chi tinh tren fit, khong phu thuoc eval ---


def _make_fit(speaking_rate, pause_ratio):
    return pd.DataFrame({"speaking_rate": speaking_rate, "pause_ratio": pause_ratio})


def test_rate_threshold_depends_only_on_fit_not_on_eval_values():
    df_fit = _make_fit([1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0])  # median speaking_rate=3.0
    df_eval_a = pd.DataFrame({"speaking_rate": [2.9, 3.1], "pause_ratio": [0.0, 0.0]})
    df_eval_b = pd.DataFrame({"speaking_rate": [100.0, 200.0], "pause_ratio": [0.0, 0.0]})  # doi het gia tri eval

    tok_rate_a, _, info_a = compute_rate_pause_tokens_eval(df_fit, df_eval_a)
    tok_rate_b, _, info_b = compute_rate_pause_tokens_eval(df_fit, df_eval_b)

    # nguong (rate_threshold_fit) phai GIONG NHAU du eval doi hoan toan
    assert info_a["rate_threshold_fit"] == info_b["rate_threshold_fit"] == 3.0
    # token cua CUNG 1 gia tri eval (khong co trong 2 bo eval nay) phai nhat quan voi nguong co dinh
    assert list(tok_rate_a) == [0, 1]  # 2.9<3.0 ->0 ; 3.1>=3.0 ->1


def test_pause_rule_depends_only_on_fit_median_not_on_eval():
    # fit co trung vi pause_ratio = 0 -> quy tac du phong ">0"
    df_fit_zero = _make_fit([1.0] * 5, [0.0, 0.0, 0.0, 0.1, 0.2])  # median=0.0
    df_eval = pd.DataFrame({"speaking_rate": [1.0, 1.0], "pause_ratio": [0.05, 0.3]})
    _, tok_pause_zero, info_zero = compute_rate_pause_tokens_eval(df_fit_zero, df_eval)
    assert info_zero["pause_median_fit"] == 0.0
    assert "du phong" in info_zero["pause_rule"]
    assert list(tok_pause_zero) == [1, 1]  # ca 2 deu >0

    # fit khac (trung vi pause_ratio != 0) -> quy tac ">= trung vi fit", DU dua CUNG df_eval
    df_fit_nonzero = _make_fit([1.0] * 5, [0.1, 0.2, 0.3, 0.4, 0.5])  # median=0.3
    _, tok_pause_nonzero, info_nonzero = compute_rate_pause_tokens_eval(df_fit_nonzero, df_eval)
    assert info_nonzero["pause_median_fit"] == 0.3
    assert "du phong" not in info_nonzero["pause_rule"]
    assert list(tok_pause_nonzero) == [0, 1]  # 0.05<0.3 ->0 ; 0.3>=0.3 ->1
