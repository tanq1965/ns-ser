## 2026-09-25 — Tuần 4: Ontology, KG, Reasoning engine
- KG: networkx, không dùng rdflib/.ttl (lý do: không cần OWL/SPARQL cho KG ~14 node)
- Ontology: 8 acoustic concept (2 state/dimension, median-split), 1 intermediate
  concept (AROUSAL only, không làm VALENCE), PAUSE dùng tie-break ở tầng emotion
- Rule set: 6 rule (2 arousal + 4 emotion), full YAML — xem docs/week4_spec.md
- Reasoning: forward-chaining fixpoint (không hardcode số bước), threshold
  rule dùng min_matches, không dùng confidence ở giai đoạn này
- Nếu không có emotion nào match: EmotionPrediction(emotion=None, trace=[...])

## 2026-09-26 — Tuần 4: confidence trong EmotionPrediction (NS-SER)
- confidence = 1.0 khi rule engine tìm được emotion, 0.0 khi no-match
- Đây là confidence NHỊ PHÂN (rule fired/not), KHÔNG so sánh trực tiếp được
  với confidence dạng xác suất (softmax) của end-to-end/concept-bottleneck
  baseline — evaluation module (D6) phải xử lý field này riêng theo source,
  không gộp chung 1 phép so sánh.

## 2026-09-26 — Tuần 4: sửa hành vi no-match trace
- Phát hiện: rule set arousal (min_matches=2/3 trên input nhị phân) theo
  nguyên lý pigeonhole không thể no-match nếu đủ 3 token F0/ENERGY/RATE —
  no-match tầng arousal chỉ xảy ra khi thiếu hẳn 1 token
- Sửa: no-match APPEND vào trace thật (không thay thế) — nếu rule arousal
  đã fire trước khi tắc, trace phải giữ lại bước đó
- Xem docs/ontology_design.md mục 5-6 (đã cập nhật) cho chi tiết 2 nhánh
  no-match (A: thiếu PAUSE, trace 2 bước; B: thiếu token arousal, trace 1 bước)

## 2026-10-17 — Chuẩn bị dữ liệu IEMOCAP (docs/spec_iemocap_prep.md)
- Đã chạy `scripts/build_iemocap_metadata.py` trên IEMOCAP thật (IEMOCAP_ROOT
  từ `.env`). Toàn bộ 6 kiểm tra bắt buộc mục 2 và 5 điểm dừng bắt buộc đều
  đạt: 10.039 dòng nhãn khớp đúng số wav, 5.531 câu 4-lớp, 10 speaker (mỗi
  speaker 1 session), act ∈ [1,5], wav 16kHz mono, không dialog rò rỉ split,
  Session 5 toàn bộ nằm trong test. Số liệu đầy đủ: `data/DATA_CARD.md`.
- **Chia val:** 15% số dialog mỗi session 1-4, chọn ngẫu nhiên với seed
  2026 (`assign_splits`, `pandas.Series.sample(random_state=2026)` trên
  danh sách dialog_id đã sort của từng session). Số dialog val làm tròn
  bằng round-half-up (`floor(n*0.15 + 0.5)`), tối thiểu 1 — khác quy ước
  round-half-to-even của `round()` built-in. Áp dụng cụ thể: Session 1 → 4
  dialog val (28×0,15=4,2), Session 2 → 5 (30×0,15=4,5, round-half-up),
  Session 3 → 5 (32×0,15=4,8), Session 4 → 5 (30×0,15=4,5, round-half-up).
  Session 5 (31 dialog) không chia — toàn bộ là test.
- **Ngưỡng (median-split 4 dimension F0/ENERGY/RATE/PAUSE) chỉ fit trên
  `split == "train"`**, không gồm val — khớp quyết định đã có trong
  `data/DATA_CARD.md` mục Concept labeling, áp dụng lại cho IEMOCAP.
- **Niêm phong Session 5 (test):** mọi hàm đánh giá nhận tham số `split`
  phải gọi `src/evaluation/guards.py::check_test_seal(split, final_comparison)`
  trước khi tính metric — raise `RuntimeError` nếu `split == "test"` và
  `final_comparison` không `True`. Không tính UA/recall/confusion/phân bố
  dự đoán trên test trước khi so sánh 3 hệ thống (Tuần 8-9).
- **[P1-RATE] trên IEMOCAP:** dùng `.syseg` (số âm tiết thật / duration_sec)
  thay cho đếm âm tiết từ transcript dùng cho MELD — IEMOCAP có forced
  alignment thật nên không cần proxy. Giữ nguyên ngưỡng Spearman ρ ≥ 0,30
  đã chốt ở `[P1-RATE]` (`docs/decisions_2026-10-03_prereg.md`).
  **PAUSE cho P1 lấy từ nhãn `SIL` trong `.phseg`** (đơn vị khung đo thực
  nghiệm: 10 ms/khung, trung bình 99,38 khung/giây, độ lệch chuẩn 0,36 trên
  50 câu train ngẫu nhiên seed 2026) — không dùng `.wdseg` cho PAUSE vì
  `.wdseg` chỉ đánh dấu im lặng ở cấp từ (`<sil>`, `<s>`, `</s>`), thô hơn
  mức âm vị cần cho P1.