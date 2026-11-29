# Data Card — NS-SER

## Dataset chính: IEMOCAP
- Trạng thái access: chưa có (yêu cầu form license ký với USC SAIL, không phân phối tự do)
- Class subset: 4-class (angry, happy, sad, neutral) — khớp nguyên tắc   "nhỏ chạy được end-to-end"
- Split: theo Session (Session 1-4 train, Session 5 test) — tránh speaker leakage

## Dataset dự phòng: MELD
- Dùng khi IEMOCAP access bị trễ quá thời hạn cho phép trong kế hoạch 14 tuần
- Split strategy: CHƯA CHỐT

## Concept labeling
- Phương pháp: rule-threshold — trích F0/energy/rate/pause thô, áp ngưỡng median-split tính trên tập train, gán concept token trực tiếp
- KHÔNG train MLP ở giai đoạn này
- Ngưỡng fit trên train, freeze cho val/test — không tính lại trên val/test (tránh leakage)
- Ngưỡng KHÔNG mang được giữa các dataset khác nhau (IEMOCAP/MELD/RAVDESS) — phải tính lại hoàn toàn nếu đổi dataset

## VAD labels (Valence/Arousal/Dominance) — thêm 2026-11-29
- Nguồn: file gốc IEMOCAP release (`Session{1-5}/dialog/EmoEvaluation/*.txt`, KHÔNG phải `training_data.csv` đang dùng cho nhãn categorical) — mỗi utterance có dòng tiêu đề `[start - end]  TURN_NAME  EMO  [V, A, D]`, điểm trung bình các annotator rate tay (thang 1-5). Độc lập hoàn toàn với acoustic feature — không suy từ F0/energy/rate/pause.
- Join key: `TURN_NAME` cùng string với `audio_id`/`sample_id` đã dùng ở `training_data.csv`/`processed_clean/*.jsonl` — join trực tiếp, không cần parse lại session/speaker.
- Coverage: 10039/10039 utterance IEMOCAP có nhãn V/A/D; join với `processed_clean` train (4290) + test (1241) — 100% khớp, không utterance nào thiếu.
- Parser: `src/perception/datasets/iemocap_vad.py::load_vad_labels()`.
- Ngưỡng discretize (quyết định sau khi thống kê phân phối thật trên train, `scripts/analyze_vad_distribution.py`):
  - **VALENCE**: ngữ nghĩa cố định theo thang Likert — NEGATIVE ≤2, NEUTRAL (2,4), POSITIVE ≥4. Verify trên train: 28.6%/48.0%/23.4%, tách rõ ANGER (76% NEGATIVE) vs HAPPY (72% POSITIVE).
  - **AROUSAL**: median-split (2 mức, median=3.0 trên train) — ngưỡng cố định ≤2/2-4/≥4 bị loại vì MEDIUM chiếm 67% toàn train và áp đảo mọi emotion class (không phân biệt được), median-split tách đúng trục arousal cổ điển (ANGER/HAPPY cao vs SAD/NEUTRAL thấp) hơn hẳn.
- Model: `src/perception/affect.py::train_affect_regressor()` — regressor (không phải classifier) dự đoán giá trị liên tục, discretize áp sau (`discretize_3level`/`discretize_binary`), supervise trực tiếp bằng VAD thật — khác hẳn "Concept labeling" ở trên (rule-threshold, không train).

## Lưu trữ
- Audio gốc và feature đã trích KHÔNG commit vào git (data/raw/, data/processed/ trong .gitignore) — license của IEMOCAP/MELD không cho phép phân phối lại
- Cấu trúc lưu trữ đầy đủ: xem docs/module_interfaces.md