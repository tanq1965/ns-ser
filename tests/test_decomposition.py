import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation.decomposition import (
    CLASS_ORDER,
    apply_mapping,
    c16_mapping_with_fallback,
    c4_mapping_with_fallback,
    cells_c16,
    cells_c4,
    fit_mapping,
    infer_label_for_c4_cell,
    infer_labels,
    paired_bootstrap_ci,
    run_decomposition,
    ua_score,
)
from knowledge.kg import load_kg

REPO_ROOT = Path(__file__).resolve().parent.parent
KG = load_kg(str(REPO_ROOT / "knowledge"))


def _tokens_df(rows):
    return pd.DataFrame(rows, columns=["F0", "ENERGY", "RATE", "PAUSE"])


def test_c16_ge_c4_ge_infer_on_fit():
    """C16 tách hoàn hảo; C4 (ô chung) bị trộn 2 lớp -> kém hơn; infer() (quy tắc
    cố định, không fit theo nhãn SAD/HAPPY) còn kém hơn (mục 6.1 spec)."""
    # Cell A = (1,1,1,0): arousal HIGH (3/3), pause SHORT. Toàn bộ 10 dòng = SAD.
    # Cell B = (1,1,0,0): arousal HIGH (2/3), pause SHORT. Toàn bộ 10 dòng = HAPPY.
    # Cả A và B cùng thuộc ô C4 (HIGH, 0) -> C4 phải trộn SAD+HAPPY.
    tokens = _tokens_df([(1, 1, 1, 0)] * 10 + [(1, 1, 0, 0)] * 10)
    labels = pd.Series(["SAD"] * 10 + ["HAPPY"] * 10)

    c16_cells = cells_c16(tokens)
    c4_cells = cells_c4(tokens)

    c16_map = fit_mapping(c16_cells, labels)
    c4_map = fit_mapping(c4_cells, labels)

    pred_c16 = apply_mapping(c16_cells, c16_map)
    pred_c4 = apply_mapping(c4_cells, c4_map)
    pred_infer = infer_labels(tokens, KG)

    ua_c16 = ua_score(labels, pred_c16)
    ua_c4 = ua_score(labels, pred_c4)
    ua_infer = ua_score(labels, pred_infer)

    assert ua_c16 == pytest.approx(1.0)
    assert ua_c4 == pytest.approx(0.5)
    # infer() theo rule cố định: HIGH_AROUSAL + PAUSE_SHORT -> R_ANGER, không
    # phải SAD hay HAPPY -> cả 2 lớp đều sai, UA(infer) = 0.0.
    assert ua_infer == pytest.approx(0.0)
    assert ua_c16 >= ua_c4 >= ua_infer


def test_fit_mapping_uses_p_cell_given_label_not_majority_in_cell():
    """Ô X: 15 dòng HAPPY, 10 dòng ANGER (đa số RAW là HAPPY) nhưng TOÀN BỘ 10
    dòng ANGER nằm trong X (P(X|ANGER)=10/10=1.0) trong khi 15 dòng HAPPY chỉ là
    1/10 tổng số HAPPY (P(X|HAPPY)=15/150=0.1) -> ánh xạ theo P(ô|lớp) phải chọn
    ANGER, ngược với "lớp đa số trong ô" (mục 6.2 spec)."""
    cells = pd.Series(["X"] * 10 + ["X"] * 15 + ["Y"] * 135)
    labels = pd.Series(["ANGER"] * 10 + ["HAPPY"] * 15 + ["HAPPY"] * 135)

    # Xác nhận tiền đề: đa số raw trong X là HAPPY (15 > 10).
    in_x = cells == "X"
    assert (labels[in_x] == "HAPPY").sum() == 15
    assert (labels[in_x] == "ANGER").sum() == 10

    mapping = fit_mapping(cells, labels)
    assert mapping["X"] == "ANGER"


def test_fit_mapping_tie_break_fixed_class_order():
    """Hoà điểm tuyệt đối (P(ô|lớp) bằng nhau) -> chọn lớp nhỏ nhất theo
    ANGER < HAPPY < NEUTRAL < SAD (mục 6.3 spec)."""
    cells = pd.Series(["T"] * 10)
    labels = pd.Series(["SAD"] * 5 + ["HAPPY"] * 5)
    mapping = fit_mapping(cells, labels)
    assert mapping["T"] == "HAPPY"
    assert CLASS_ORDER.index("HAPPY") < CLASS_ORDER.index("SAD")


def test_c4_empty_cell_uses_infer_label():
    """Ô C4 hoàn toàn rỗng trên fit (không có dòng LOW nào) -> dùng nhãn infer()
    của đại diện chính tắc cho ô đó (mục 6.3.b spec)."""
    tokens = _tokens_df([(1, 1, 1, 1)] * 10)  # chỉ có arousal HIGH, pause LONG
    labels = pd.Series(["HAPPY"] * 10)

    c4_map = c4_mapping_with_fallback(tokens, labels, KG)

    expected = infer_label_for_c4_cell(("LOW", 1), KG)
    assert expected == "SAD"  # LOW_AROUSAL + PAUSE_LONG -> R_SAD
    assert c4_map[("LOW", 1)] == "SAD"


def test_c16_empty_cell_uses_fitted_c4_mapping_when_c4_has_data():
    """Ô C16 rỗng nhưng ô C4 chứa nó CÓ dữ liệu trên fit -> dùng đúng nhãn ánh xạ
    ĐÃ FIT của ô C4 đó (không phải nhãn infer() của rule), kể cả khi 2 nhãn này
    khác nhau (mục 6.3.a spec)."""
    # Ô C4 (HIGH, 1) được fit từ 2 ô C16 con, cả 2 đều gán SAD -> fit_mapping
    # chọn SAD cho ô C4 này, trái với infer() (R_HAPPY: HIGH_AROUSAL+PAUSE_LONG
    # -> HAPPY) để phân biệt rõ 2 nguồn ánh xạ.
    tokens = _tokens_df([(1, 1, 1, 1)] * 10 + [(1, 1, 0, 1)] * 3)
    labels = pd.Series(["SAD"] * 13)

    c4_map = c4_mapping_with_fallback(tokens, labels, KG)
    assert c4_map[("HIGH", 1)] == "SAD"
    assert infer_label_for_c4_cell(("HIGH", 1), KG) == "HAPPY"  # xác nhận khác infer()

    c16_map = c16_mapping_with_fallback(tokens, labels, c4_map)

    # Ô C16 (1, 0, 1, 1): F0=1,ENERGY=0,RATE=1 -> sum=2 -> HIGH; pause=1 -> cùng
    # ô C4 (HIGH, 1) nói trên, nhưng KHÔNG xuất hiện trong fit (rỗng).
    empty_cell = (1, 0, 1, 1)
    assert empty_cell not in [(1, 1, 1, 1), (1, 1, 0, 1)]
    assert c16_map[empty_cell] == "SAD"  # theo C4 đã fit, không phải HAPPY của infer()


def test_paired_bootstrap_ci_matches_hand_calc():
    """So với tính tay: 2 cụm, compute_pair phụ thuộc cụm -> kết quả bootstrap là
    phân phối rời rạc {9.0, 13.5, 18.0} với xác suất {0.25, 0.5, 0.25} (lấy lại
    CẢ 2 cụm có hoàn lại từ {d1, d2}). Resample đồng thời cùng 1 mẫu cho cả 2
    thống kê rồi lấy hiệu -> CI phải khớp 3 giá trị này, KHÔNG phải hiệu của 2
    CI tính riêng (mục 6.6 spec)."""
    df = pd.DataFrame(
        {
            "dialog_id": ["d1"] * 5 + ["d2"] * 5,
            "a": [10.0] * 5 + [20.0] * 5,
            "b": [1.0] * 5 + [2.0] * 5,
        }
    )

    def compute_pair(d: pd.DataFrame):
        return d["a"].mean(), d["b"].mean()

    result = paired_bootstrap_ci(compute_pair, df, cluster_col="dialog_id", n_boot=1000, seed=2026)

    # Điểm ước lượng: trên toàn dữ liệu (không resample), mean(a)=15, mean(b)=1.5.
    assert result["point"] == pytest.approx(13.5)
    # 2 cụm, lấy lại có hoàn lại -> 4 tổ hợp đều xác suất bằng nhau:
    # (d1,d1)->9.0 (25%), (d1,d2)/(d2,d1)->13.5 (50%), (d2,d2)->18.0 (25%).
    assert result["ci_low"] == pytest.approx(9.0)
    assert result["ci_high"] == pytest.approx(18.0)


def test_run_decomposition_end_to_end_smoke():
    """Chạy trọn `run_decomposition` trên dữ liệu giả nhỏ -> không raise, mọi
    khoá JSON-hoá được (bắt lại lỗi crosstab trên Series tuple đã gặp khi chạy
    thật trên features_train.csv/features_val.csv)."""
    rng_rows = [
        ("d1", "ANGER", 1, 1, 1, 0),
        ("d1", "ANGER", 1, 1, 1, 0),
        ("d2", "HAPPY", 1, 1, 0, 1),
        ("d2", "HAPPY", 1, 1, 0, 1),
        ("d3", "SAD", 0, 0, 0, 1),
        ("d3", "SAD", 0, 0, 0, 1),
        ("d4", "NEUTRAL", 0, 0, 0, 0),
        ("d4", "NEUTRAL", 0, 0, 0, 0),
    ]
    columns = ["dialog_id", "emotion_4class", "tok_F0", "tok_ENERGY", "tok_RATE", "tok_PAUSE"]
    df_train = pd.DataFrame(rng_rows, columns=columns)
    df_val = df_train.copy()

    report = run_decomposition(df_train, df_val, KG, n_boot=20, seed=2026)

    for level in ("C16", "C4", "infer"):
        assert 0.0 <= report["ua_train"][level] <= 1.0
        assert 0.0 <= report["ua_val"][level] <= 1.0

    assert isinstance(report["c4_confusion_val"], dict)
    assert all(isinstance(k, str) for k in report["c4_confusion_val"])
    json.dumps(report, default=str)  # phải JSON-hoá được như scripts/run_viec3.py làm
