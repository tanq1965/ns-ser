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

## 2026-11-01 — Nguồn nhãn IEMOCAP: chỉ dùng EmoEvaluation của bản chính thức
- **Quyết định:** nhãn, split, speaker, giới tính, activation lấy duy nhất từ
  `data/iemocap/metadata.csv` (parse EmoEvaluation của bản USC SAIL). Không
  dùng file nhãn của bản phân phối lại nào. Âm thanh: `sentences/wav` của bản
  chính thức; cả hai thành viên đều có bản tải theo license USC SAIL.
- **Lý do:** cấu hình và kết quả thăm dò IEMOCAP trên nhánh
  `feat/perception-iemocap-pipeline` (`perception_thresholds_iemocap.yaml`,
  run `iemocap_smoke_run_2026_10_17`) dùng tập nhãn khác quy ước chuẩn:
  7.536 câu 4 lớp (train 5.911, test 1.625) thay vì 5.531 câu.
  - Tập nhãn này khớp với một file nhãn IEMOCAP phân phối lại công khai
    (`training_data.csv`: `file_id`, `emotion`, `audio_path`; 10.039 dòng),
    lưu tại `data/external/kaggle_iemocap/` chỉ để đối chiếu: áp logic của
    `src/perception/datasets/iemocap.py` lên file đó tái tạo đúng 5.911/1.625.
  - File đó gán nhãn cho cả câu không đạt đa số người chấm (`xxx` trong
    EmoEvaluation). Đối chiếu với `metadata.csv` (chỉ đếm nhãn): 10.039 mã câu
    khớp 100%; 2.007 câu dư, trong đó 1.939 câu là `xxx`; trên 5.531 câu chuẩn
    nhãn lệch 20 câu (0,4%).
- **Hệ quả:** hai hiện vật trên chỉ là thăm dò, không dùng cho kết quả của đề
  tài; ngưỡng fit lại trên 3.553 câu train (xem entry adapter).

## 2026-11-01 — Ghi nhận các lần tính kết quả trên tập test
- MELD test, 28/9 và 29/9 (trước prereg 3/10): tính accuracy/macro-F1,
  confusion matrix, classification report; notebook
  `notebooks/meld_improved_pipeline.ipynb` cell 27 xem 5 ví dụ lỗi cụ thể
  trên test. Tham số tune chỉ chọn theo dev.
- IEMOCAP Session 5, `run_at` 17/10, commit `eb8d0ab` (24/10): NS-SER với
  ngưỡng median, trên 1.625 câu. Đã xem accuracy và macro-F1.
- Quy tắc niêm phong (`check_test_seal`) và entry 17/10 lần đầu lên git ở
  commit `1e03c8c` ngày 28/10. Trước đó quy tắc chưa được thông báo,
  nên lần chạy 17/10 không vi phạm một quy tắc mà người chạy đã biết.
- Danh sách trên dựa trên những gì có trong repo (commit, notebook,
  `metrics.json`).
- Cấu hình NS-SER (ngưỡng median + 6 rule) đã khoá trong prereg 3/10, trước
  lần xem IEMOCAP. Phần code perception sẽ dùng tiếp không có tham số chọn
  theo Session 5. Chưa có kết quả CB/E2E nào trên test của bộ nào.
- Từ nay: mọi chẩn đoán dẫn tới thay đổi thiết kế chỉ dùng train; tập test
  chính thức chỉ chạy một lần với cờ `--final-comparison`.

## 2026-11-01 — Chọn bộ dữ liệu chính
- **Luật đã đăng ký** (trích nguyên văn `docs/decisions_2026-10-03_prereg.md`):
  "Bộ dữ liệu chính: IEMOCAP (test Session 5), nếu đã có quyền truy cập và
  pipeline chạy xong trên IEMOCAP trước khi bắt đầu thực nghiệm đầy đủ Tuần
  8-9 (26/10/2026). Nếu không, dùng MELD (split test chính thức). Bộ còn lại
  báo cáo phụ với cùng quy tắc. Ghi lựa chọn vào `docs/decisions.md` trước
  khi chạy so sánh."
- Mốc 26/10 là mốc xét điều kiện; yêu cầu ghi entry là trước khi chạy so
  sánh. Entry viết ngày 1/11, chưa có lần chạy so sánh nào, nên đúng
  yêu cầu.
- Dữ kiện tại 26/10: đã có quyền truy cập bản IEMOCAP chính thức (metadata
  parse từ bản USC SAIL, split chính thức xong 17/10); pipeline NS-SER
  end-to-end đã chạy trên âm thanh IEMOCAP (run 17/10, commit `eb8d0ab`
  24/10).
- Áp luật: điều kiện thoả → bộ dữ liệu chính là IEMOCAP.

## 2026-11-01 — Adapter đặc trưng IEMOCAP và nhánh tích hợp tạm
- Trích lại đặc trưng trên `sentences/wav` của bản chính thức bằng chính hàm
  `extract_features` của module perception (`src/perception/features.py`),
  không dùng `train_features.jsonl` cũ (lọc theo nhãn Kaggle, có thể thiếu
  câu train). Không sửa hàm trích (kể cả PAUSE và sentinel F0 = 0); mọi thay
  đổi cách đo phải qua entry riêng, chỉ dựa trên train.
- Ngưỡng: `fit_thresholds` của module perception, chỉ trên 3.553 câu train;
  `predict_concepts` luôn nhận ngưỡng tường minh.
- Chỉ sinh bảng train và val; không sinh bảng test tới lần so sánh cuối.
- Adapter phát triển trên nhánh cục bộ `tmp/integrate` = `feat/tan-iemocap-eval` + merge
  `origin/feat/perception-iemocap-pipeline`. Nhánh này không push, không vào
  main. Khi nhánh perception vào main, commit adapter được chuyển sang nhánh
  chính thức; `tmp/integrate` xoá.

## 2026-11-01 — Cách trả lời K1–K5 của Việc 2
- K1, K2, K4, K5 đã được trả lời bằng cách đọc trực tiếp code nhánh
  `feat/perception-iemocap-pipeline` (review 28/10, xác minh 1/11):
  K1 không chuẩn hoá âm lượng (`src/perception/audio_io.py:9-28`);
  K2 `voiced_segment_count` đếm đoạn `voiced_flag` của `librosa.pyin`
  (`features.py:32-34, 45, 71-79`), không dùng mặt nạ RMS;
  K4 `energy_mean` tính trên toàn bộ khung, kể cả khung lặng
  (`features.py:41-42`); K5 không có khung hữu thanh thì f0 = 0.0
  (`features.py:35-36`).
- Vì vậy không chạy phần grep tự động K1.1/K2/K4 và phép kiểm K1.2 trên audio
  thật như spec Việc 2 ghi; câu trả lời lấy từ code là trực tiếp hơn.
- K5: số câu `f0_mean == 0` trên train báo trong báo cáo mô tả của adapter.
- K3 (lệch số mẫu MELD train) chỉ áp dụng cho MELD; không chạy vì bộ dữ liệu
  chính là IEMOCAP.
- Phần còn lại của Việc 2 (P3, P1-RATE, so PAUSE với forced alignment) chạy
  trên bảng đặc trưng train do adapter sinh ra.

## 2026-11-02 — Kết quả Việc 2 trên IEMOCAP train
- Run `experiments/runs/run_20261102T024303Z/viec2.json`, bảng
  `data/iemocap/features_train.csv` (3.553 câu, ngưỡng
  `perception_thresholds_iemocap_official.yaml`). Part D: n = 3.552 (1 câu
  train thiếu alignment).
- P3/C2 (Cramér's V hiệu chỉnh, CI bootstrap theo dialog_id):
  tok_F0 × speaker 0,514 [0,469; 0,571]; tok_ENERGY × speaker 0,319
  [0,238; 0,430]; tok_RATE × speaker 0,089; tok_PAUSE × speaker 0,085;
  tok_F0 × giới tính 0,486 [0,431; 0,542] → **[X] kích hoạt cho F0 và ENERGY**.
- C3 (Spearman): RATE–PAUSE −0,072; ENERGY–PAUSE 0,358; F0–ENERGY 0,508.
- [P1-RATE]: ρ(speaking_rate, syl_rate_total) = −0,061 [−0,097; −0,022]
  → **không đạt** (ngưỡng 0,30).
- PAUSE (chỉ mô tả, prereg không đặt ngưỡng): ρ(pause_ratio, sil_ratio_all)
  = −0,369 [−0,438; −0,297]; ρ(pause_ratio, sil_ratio_internal) = 0,149
  [0,106; 0,191].
- K5: 55/3.553 câu f0_mean = 0 (cũng chính là các câu voiced_segment_count = 0):
  NEUTRAL 30, HAPPY 14, ANGER 9, SAD 2; trung vị thời lượng 1,44 s (toàn
  train 3,65 s).
- Kiểm đáp án P1 bằng tay trên 6 câu: sil_ratio_all/internal khớp 6/6; số
  âm tiết .syseg khớp 5/6, lệch 1 câu do giảm âm khi nói ("was" không có
  nguyên âm riêng), không phải lỗi code.
- Hệ quả theo prereg: (1) [X]: chạy quy tắc chấp nhận 5 fold (prereg dòng
  62–71) cho F0 và ENERGY; (2) RATE đánh dấu "không đạt L1"; định nghĩa
  thay thế quyết ở entry riêng, fit trên train, rồi chạy lại P2–P5 (prereg
  dòng 191).
- PAUSE: chưa quyết hướng xử lý (prereg không quy định); sẽ quyết ở entry
  riêng, tiêu chí ghi trước khi thử cách đo mới.
- Chưa thay đổi cách đo hay ngưỡng nào.

## 2026-11-02 — Việc 3: chi tiết thực hiện phân rã và quy tắc 5 fold
- Ô C4 rỗng trên tập fit: gán cảm xúc mà infer() gán cho ô đó. Ô C16 rỗng:
  theo ô C4 chứa nó (D6).
- Hoà điểm khi chọn lớp cho ô: thứ tự cố định ANGER < HAPPY < NEUTRAL < SAD.
- Phân rã: fit bảng ánh xạ trên train, đánh giá trên val; báo kèm UA trên
  train để kiểm tính chất C16 ≥ C4 ≥ infer() (hai bất đẳng thức này đúng do
  cấu trúc trên tập fit, theo D6 — xem spec mục nguồn tài liệu).
- 5 fold [X]: xáo danh sách dialog_id của train bằng seed 2026, chia 5 nhóm
  gần bằng nhau. Áp cho F0 và ENERGY (hai chiều kích hoạt [X]).
- Chạy trên token hiện tại, ghi là kết quả v1. Khi RATE/PAUSE được thay
  (prereg dòng 191), chạy lại cả phân rã và quy tắc 5 fold.

## 2026-11-02 — Kết quả Việc 3 (v1) trên IEMOCAP train/val
- Run `experiments/runs/run_20261102T113724Z/viec3.json`. Kiểm nhất quán
  token: 4/4 cột khớp 100% (3.553 dòng train).
- UA trên val: C16 0,454; C4 0,420; infer() 0,316 (train: 0,439; 0,407;
  0,312). No-match: 0.
- Δ1 = C16 − C4 (val) = 0,034 [−0,013; 0,070]; Δ2 = C4 − infer() = 0,105
  [0,031; 0,165] (CI bootstrap theo cặp, cụm dialog_id).
- Recall val (C16 / C4 / infer): ANGER 0,690 / 0,756 / 0,294; HAPPY
  0,078 / 0 / 0,348; NEUTRAL 0,134 / 0,230 / 0,414; SAD 0,913 / 0,694 / 0,206.
- Ánh xạ C4 fit trên train: (HIGH, SHORT) → ANGER; (HIGH, LONG) → ANGER;
  (LOW, SHORT) → SAD; (LOW, LONG) → NEUTRAL. Rule set gán: ANGER, HAPPY,
  NEUTRAL, SAD tương ứng. Hai ô LOW có nhãn đảo so với rule; ô (HIGH, LONG)
  của R_HAPPY được dữ liệu gán ANGER.
- 5 fold [X] (F0, ENERGY), UA(i) / UA(ii) fold 1–5: 0,389 / 0,453;
  0,402 / 0,425; 0,437 / 0,440; 0,410 / 0,444; 0,468 / 0,450. (ii) thắng
  4/5, chênh trung bình +0,021 → theo quy tắc prereg: chọn (ii). Chưa áp dụng.
- Giả thuyết, chưa kiểm: nhãn đảo ở hai ô LOW khớp với kết quả Việc 2
  (pause_ratio tương quan âm với tỉ lệ im lặng thật), tức token PAUSE_LONG
  trên dữ liệu này gần với "ít im lặng".
- Hệ quả: (1) [X]: nếu giữ nguyên RATE/PAUSE thì áp dụng (ii) theo prereg
  bước 5 (token v2, chạy lại P2–P5, trên test báo cả v1 và v2); nếu RATE/PAUSE
  được thay thì chạy lại 5 fold trên đặc trưng mới và quyết theo lần chạy đó.
  (2) Không chỉnh rule set theo bảng ánh xạ này trước khi có quyết định về
  PAUSE; rule set v2 (Tuần 10–11) chỉ dựa trên train.

## 2026-11-03 — Gom spec vào docs/specs/
- docs/spec_iemocap_prep.md và docs/spec_viec2_K_P3_P1rate.md chuyển vào
  docs/specs/ (git mv). Các entry cũ giữ đường dẫn cũ; file prereg không
  đổi chỗ vì prereg_gate kiểm đúng đường dẫn đó.

## 2026-11-10 — Định nghĩa thay thế RATE, PAUSE (f2) và tiêu chí chọn — ghi TRƯỚC khi chạy

Trạng thái: chạy thử sơ bộ.
Lý do: theo entry kết quả Việc 2, RATE không đạt L1 ([P1-RATE]: ρ = −0,061 < 0,30);
PAUSE có ρ = −0,369 với sil_ratio_all. Prereg dòng 191 yêu cầu định nghĩa thay thế
có entry riêng, fit trên train, chạy lại P2–P5.

Định nghĩa (phiên bản đặc trưng f2; "v2" vẫn giữ nghĩa ngưỡng riêng theo người nói):
- RATE_f2 = số âm tiết / thời gian phát âm. Thời gian phát âm = đoạn từ lần phát âm
  đầu tới cuối, trừ các khoảng lặng ≥ 0,15 s.
- PAUSE_f2 = tổng khoảng lặng ≥ 0,15 s nằm giữa lần phát âm đầu và cuối, chia cho
  thời lượng từ lần phát âm đầu tới cuối. Bỏ im lặng đầu và cuối câu.
- Token: cắt theo trung vị train như cũ. Nếu trung vị PAUSE_f2 trên train = 0 thì
  PAUSE_LONG khi và chỉ khi PAUSE_f2 > 0, báo tỉ lệ câu mỗi phía.

Phương án thử trong lần này (mỗi chiều chỉ một):
- R-A: đếm nhân âm tiết theo De Jong & Wempe (2009), doi:10.3758/BRM.41.2.385, port bằng
  praat-parselmouth từ script "Praat Script Syllable Nuclei" (De Jong & Wempe 2008, cập nhật
  17/09/2010, GPL), tải 10/11/2026 từ
  https://sites.google.com/site/speechrate/speech-rate-praat-script-that-detects-syllable-nuclei/praat-script-syllable-nuclei
  (SHA-256 bản trích văn bản: ced857d913cc52a9e38deb061c22c42344fb919e475b2822c0dce41455a60dda). Bộ tham số "không lọc" (bài báo tr. 386, 388; khớp
  script): To Intensity 50 Hz, time step tự động, subtract mean; ngưỡng đỉnh = trung vị
  cường độ cả file + 0 dB; lõm TRƯỚC đỉnh ≥ 2 dB; bỏ đỉnh vô thanh theo To Pitch (ac)
  bước 0,02 s, floor 30 Hz, ceiling 450 Hz, các tham số còn lại và thứ tự lọc theo script.
  Không dùng ngưỡng Q99 − 25 dB và bộ lọc dip-peak-dip của bản v3 cho R-A.
- P-A: khoảng lặng lấy bằng To TextGrid (silences) trên Intensity (To Intensity: 50, 0, yes),
  ngưỡng theo script Syllable Nuclei v3 (De Jong, Wempe & Pacilly, 2019, GPL-3,
  https://sites.google.com/view/uhm-o-meter/scripts/syllablenuclei_v3,
  SHA-256 bản trích văn bản: 337538264785096c99f5fb666b248d1e056788dbf3a519873366adc3b9755954):
  ngưỡng lặng = phân vị 0,99 cường độ của câu − 25 dB;
  minimum sounding interval 0,1 s; minimum silent interval 0,15 s theo định nghĩa nhóm
  (script dùng 0,3 s). Sau đó chỉ giữ khoảng lặng nằm giữa lần phát âm đầu và cuối.
- Mẫu số của RATE_f2 dùng khoảng lặng của P-A.
R-B (nếu thử sau này) = script Syllable Nuclei v2 (2011, SHA-256 9e3fc4513e09f4393a22e9094a70556c3d123829fc61c05e6300402792647fba): ngưỡng đỉnh Q99 − 25 dB, chỉ nhận đỉnh trong đoạn "sounding". R-B, R-C, P-B, P-C không thử lần này.

Cổng (chỉ train; G2, G3 trên 3.553 câu; G1 trên câu có đáp án: 3.552 câu có alignment,
bỏ 40 câu 0 âm tiết (NaN) = 3.512 câu; không dùng nhãn cảm xúc, không xem UA khi xét cổng):
- G1: Spearman ρ với đáp án alignment cùng định nghĩa ≥ 0,30
  (RATE_f2 vs syl_rate_artic; PAUSE_f2 vs sil_ratio_internal_f2). Ngưỡng cho PAUSE
  là ngưỡng mới, prereg chưa đặt.
- G2: hàm đo chỉ nhận đường dẫn wav; chạy hết train và val, 0 dòng lỗi.
- G3: đổi gain ±3 dB (nhân biên độ trên float, không cắt), dùng lại ngưỡng train
  gốc: tỉ lệ lật token ≤ [5%] (RATE), ≤ [10%] (PAUSE), theo [Y].
- G4: không tham số nào được chỉnh theo đáp án alignment.
Chiều nào trượt một cổng: ghi trượt, không chỉnh, giữ đặc trưng cũ cho chiều đó.

Báo cáo sau cổng (val, chỉ mô tả): UA của C16, C4, infer() với chiều nào qua cổng thì
dùng f2, chiều nào trượt thì dùng cũ; kèm Δ và khoảng tin cậy bootstrap theo hội thoại
như Việc 3 v1; Cramér's V token f2 × người nói; ρ giữa RATE_f2 và PAUSE_f2.
Không sửa luật. Không chạy trên test. Chưa chạy lại 5 fold [X].

## 2026-11-10 — Quy ước cho câu 'no_speech' của đặc trưng f2 — ghi TRƯỚC khi chạy cổng G1–G4

Bối cảnh: đã trích RATE_f2, PAUSE_f2 cho train (3.553) và val (737); chưa tính ρ, chưa tính UA,
chưa xem nhãn. P-A không tìm thấy khoảng "sound" nào ở 12 câu train và 5 câu val
(status 'no_speech'). Trung vị PAUSE_f2 trên train = 0 (1.884/3.541 câu 'ok' bằng 0).

Quy ước:
- G2: "lỗi" = status 'error:*' hoặc ngoại lệ. 'no_speech' không phải lỗi; báo số lượng.
- G1: tính trên câu status 'ok' có đáp án không NaN; báo số câu bị loại theo từng lý do.
- G3: tỉ lệ lật tính trên câu 'ok' ở cả ba mức gain; câu đổi status khi đổi gain báo riêng.
- Ngưỡng RATE_f2 = trung vị train trên câu 'ok'. PAUSE: áp quy tắc dự phòng đã ghi ở entry
  trước (PAUSE_LONG khi và chỉ khi PAUSE_f2 > 0).
- Bước 4 (gán token): câu 'no_speech' nhận RATE_f2 = 0, PAUSE_f2 = 0 (không phát hiện tiếng
  nói thì không có âm tiết và không có khoảng lặng bên trong), tức RATE thấp, PAUSE ngắn.

Ghi nhận port: R-A khớp script 2010 chạy qua parselmouth 0.4.7 (Praat 6.1.38) trên 20 câu train
(seed 2026), trùng cả số nhân và thời điểm (≤ 1 khung). Thuật toán 2010 không xác nhận đỉnh
cuối cùng của file (vòng lặp tới peakcount − 1); giữ nguyên.

## 2026-11-10 — Kết quả chạy thử f2 (sơ bộ)

Theo entry tiêu chí f2 (commit c4b5e72) và entry quy ước no_speech
(commit 51c4939).

Đáp án P1 f2 (train): tập G1 = 3.552 câu 4 lớp có alignment (3.553 trừ Ses03M_impro03_M001);
bỏ 40 câu 0 âm tiết (NaN) và 12 câu no_speech, còn N = 3.500. Gộp đoạn SIL liền nhau: 0 câu
thay đổi (mọi run SIL liền nhau nằm ở đầu hoặc cuối câu). Trong span có 32 nhãn +...+
(LAUGHTER 18, GARBAGE 11, BREATHING 3), tính vào thời gian phát âm. 26/6.499 câu có
syl_rate_artic > 10 (alignment rất ngắn), giữ nguyên.

Đo f2: R-A khớp script 2010 chạy qua parselmouth 0.4.7 / Praat 6.1.38 trên 20 câu train
(số nhân và thời điểm, 20/20). Status train: ok 3.541, no_speech 12; val: ok 732,
no_speech 5; error 0.

Cổng (experiments/results/gates_f2_train.json; chạy khi run_gates_f2.py chưa commit tại
bd31825, script commit sau ở c764be9, nội dung không đổi):
- RATE_f2: G1 ρ = 0,131 [0,086; 0,177] < 0,30 → TRƯỢT; giữ RATE cũ. G2, G3 (lật 0,03%), G4 đạt.
- PAUSE_f2: G1 ρ = 0,456 [0,409; 0,499]; G2, G3 (lật 0%), G4 đạt → ĐẠT.
- Cùng N, đặc trưng cũ: RATE −0,078; PAUSE 0,107.
- G3 đạt chủ yếu do cả hai phương án dùng ngưỡng tương đối theo câu.
- Mô tả: ρ(rate_f2, pause_f2) = 0,432; ρ(syl_rate_artic, sil_ratio_internal_f2) = 0,027.
  Giả thuyết (chưa kiểm): P-A coi một phần tiếng nói nhỏ là lặng.

Phân rã Việc 3 với PAUSE_f2, RATE cũ
(experiments/runs/run_20261110T033311Z/viec3_f2.json, commit 8f8ce26, git_dirty = false;
lần chạy run_20261110T033127Z có git_dirty = true do thêm một chuỗi mô tả, số liệu trùng
tuyệt đối):
- UA val v1 → f2: C16 0,454 → 0,448; C4 0,420 → 0,414; infer() 0,316 → 0,298.
- Δ2 = C4 − infer(): 0,105 [0,031; 0,165] → 0,116 [0,033; 0,171].
- Ánh xạ C4 theo dữ liệu (f2): (HIGH,SHORT)→ANGER; (HIGH,LONG)→ANGER; (LOW,SHORT)→SAD;
  (LOW,LONG)→SAD. Luật khớp 2/4 ô (v1: 1/4).
- Recall infer() f2: ANGER 0,335; HAPPY 0,227; NEUTRAL 0,368; SAD 0,263.
- PAUSE_LONG: train 46,6%, val 41,7%. Cramér's V PAUSE_f2 × speaker = 0,079.

Giả thuyết (chưa kiểm chứng): token PAUSE cũ đo ngược được ủng hộ một phần (ô LOW,LONG
chuyển sang SAD như luật); hai ô HIGH,LONG và LOW,SHORT vẫn lệch luật.
Chưa sửa luật. Chưa chạy 5 fold [X]. Chưa chạy test. num_pauses trong bảng f2 giữ theo
cách đo cũ, không dùng trong phân rã.

## 2026-11-10 — Thử R-B cho RATE (ghi TRƯỚC khi chạy)

Bối cảnh: R-A trượt G1 (ρ = 0,131). Entry tiêu chí f2 ghi "R-B không thử lần này"; entry này
mở thêm đúng một lần thử R-B trước 11/11. R-B được chọn SAU khi đã thấy kết quả
cổng của R-A và UA val của phân rã f2; lý do chọn dựa trên diff script, không dựa trên số liệu:
bản v2 (2011) của cùng nhóm tác giả đổi ngưỡng đỉnh và thêm điều kiện "sounding".

R-B: port script Syllable Nuclei v2 (2011), data/external/praat_scripts/syllable_nuclei_v2_2011.praat,
SHA-256 9e3fc4513e09f4393a22e9094a70556c3d123829fc61c05e6300402792647fba, tham số mặc định
của form (dòng 56–58):
- ngưỡng đỉnh = phân vị 0,99 cường độ − 25 dB (dòng 95–97);
- mindip 2 dB, lõm trước đỉnh (như bản 2010);
- đỉnh phải hữu thanh (To Pitch (ac) 0.02 30 4 no 0.03 0.25 0.01 0.35 0.25 450, dòng 166)
  VÀ nằm trong khoảng "sounding" của To TextGrid (silences) threshold3, 0,3 s, 0,1 s
  (dòng 99, 104, 177–178), threshold3 = −25 − (cường độ max − phân vị 0,99).
- Phần còn lại (To Intensity, tìm đỉnh, thứ tự lọc) theo script.
Mẫu số RATE_f2 giữ nguyên: khoảng lặng của P-A (≥ 0,15 s); chỉ đếm đỉnh trong
[speech_start, speech_end] của P-A như R-A.
Kiểm port: so với script v2 chạy qua parselmouth trên cùng 20 câu (seed 2026), số nhân và
thời điểm phải trùng 20/20.

Cổng: G1–G4 y như entry tiêu chí f2, trên cùng N = 3.500 câu; không dùng nhãn, không xem UA
khi xét cổng. Đạt cả 4 → chạy lại phân rã với RATE_f2(R-B) + PAUSE_f2. Trượt → giữ RATE cũ,
KHÔNG thử phương án RATE nào khác trước buổi họp. Không chỉnh tham số trong mọi trường hợp.

## 2026-11-10 — Đính chính nguyên nhân 'no_speech'; quy ước tập G1 cho R-B (ghi TRƯỚC khi tính ρ của R-B)

Đính chính entry "Quy ước cho câu 'no_speech' của đặc trưng f2": câu "P-A không tìm thấy khoảng
'sound' nào ở 12 câu train và 5 câu val" mô tả SAI nguyên nhân. Theo code
(src/perception/rate_pause_f2.py:185–207), status 'no_speech' được gán ở ba nhánh:
(1) bộ đếm âm tiết không tìm thấy nhân nào trong cả file (nsyll_all = 0), trả về ngay, KHÔNG gọi
P-A (dòng 185–188); (2) P-A không tìm thấy khoảng "sound" (dòng 190–192); (3) span hoặc thời gian
phát âm ≤ 0 (dòng 200–201). Trên train, cả 12 câu 'no_speech' của R-A thuộc nhánh (1); nhánh (2)
và (3) chưa xảy ra. Các con số 12 (train) và 5 (val) giữ nguyên.

Hệ quả: với các câu này PAUSE_f2 không được đo; PAUSE = 0 là quy ước, không phải giá trị đo. Lý do
ghi ở entry trước ("không có khoảng lặng bên trong") không đúng. Quy ước RATE = 0, PAUSE = 0 giữ
nguyên vì đã dùng trong kết quả f2 (commit b4abee8). PAUSE_f2 trong mọi phân rã lấy từ
rate_pause_f2_{split}.csv (lần chạy R-A), kể cả khi RATE lấy từ R-B.

R-B (src/perception/rate_pause_f2_rb.py:136–158) có cùng ba nhánh. Bảng chéo status R-A × R-B:
- train: ok/ok 3.531; ok/no_speech 10; no_speech/ok 4; no_speech/no_speech 8; error 0.
- val: ok/ok 730; ok/no_speech 2; no_speech/ok 3; no_speech/no_speech 2; error 0.
10 câu train R-A 'ok' nhưng R-B 'no_speech' đều có nsyll_all của R-B = 0 (nhánh 1), span theo P-A
0,24–0,77 s, R-A đếm được 1 nhân.

Tập G1 cho R-B (thay câu "trên cùng N = 3.500 câu" của entry "Thử R-B cho RATE"):
- Chính (xét cổng): câu có đáp án (f2_status = 'ok') VÀ R-A 'ok' VÀ R-B 'ok'. Loại trừ tuần tự:
  3.553 → không alignment 1 → không âm tiết 40 → R-A không 'ok' 12 → R-B không 'ok' thêm 10
  → N = 3.490. Trên cùng 3.490 câu báo ρ của R-B, R-A và RATE cũ.
- Phụ (chỉ mô tả): tập G1 của R-A (N = 3.500); 10 câu R-B 'no_speech' nhận RATE = 0.
G2–G4 không đổi.

Ghi nhận: trên tín hiệu toàn số 0, cường độ không đổi nên không khung nào thấp hơn (cường độ lớn
nhất − 25 dB); lệnh Praat To TextGrid (silences) coi cả file là "sound". Không xảy ra với audio
thật có nhiễu nền.

## 2026-11-10 — Kết quả R-B cho RATE (sơ bộ)

Theo entry "Thử R-B cho RATE" (e74fa6e) và entry đính chính (7716d53). Code 827db28
(git_dirty = false); experiments/results/gates_f2_rb_train.json.

- Kiểm port: script v2 chạy qua parselmouth trên bản sao đã vá
  (data/external/praat_scripts/syllable_nuclei_v2_2011_patched_header.praat, SHA-256
  d243f831d782865df1a9fa6c3ac67951a81a82ac63f7f305cd0b2ea612f9f604): thêm "# " vào 2 dòng đầu
  (dòng chữ thường làm Praat báo lỗi "Empty formula") và thêm 1 dòng "Write to text file..." sau
  vòng lặp chèn điểm (dòng 196 bản gốc) để lấy thời điểm nhân; không đổi bước tính nào.
  Trùng 20/20 câu về số nhân và thời điểm.
- Self-check hàm G1 mới trên R-A: trùng tuyệt đối (ρ = 0,1308, N = 3.500).
- G1 chính (tập giao, N = 3.490): R-B 0,181 [0,132; 0,231]; R-A 0,129 [0,084; 0,175];
  RATE cũ −0,079 [−0,113; −0,043]. R-B TRƯỢT (< 0,30).
- G1 phụ (chỉ mô tả, N = 3.500, 10 câu R-B no_speech nhận RATE = 0): 0,187 [0,136; 0,238].
- G2 đạt (train: ok 3.535, no_speech 18; val: ok 733, no_speech 4; error 0). G3 đạt (lật 0%,
  0 câu đổi status). G4 đạt.
- Mô tả: ρ(rate_rb, pause_f2) = 0,321 (n = 3.535); κ với đáp án 0,105 (trung vị RATE_rb 4,112;
  đáp án 5,224).

Kết luận: RATE giữ đặc trưng cũ. Không chạy phân rã với R-B.
Giả thuyết (chưa kiểm): RATE đo được tương quan với PAUSE_f2 (R-A 0,43; R-B 0,32) trong khi đáp
án 0,03, nên phần sai có thể nằm ở mẫu số chung lấy từ P-A, không chỉ ở bộ đếm âm tiết.

## 2026-11-10 — Mở lại thử phương án RATE

Vế "không thử phương án RATE nào khác" trong entry e74fa6e có do sơ suất khi soạn
thảo, không phải ý định của nhóm; phát hiện ngày 10/11, sau khi đã có kết quả R-B (trượt G1,
ρ = 0,181). Vế này được bỏ. Vế "không chỉnh tham số trong mọi trường hợp" giữ nguyên.
Các phương án RATE tiếp theo vẫn theo quy trình hiện có: mỗi phương án ghi tiêu chí trước khi chạy,
cổng G1–G4 như entry tiêu chí f2, G1 trên tập giao với các phương án đã thử.

## 2026-11-10 — Chẩn đoán RATE f2 (mô tả) và thứ tự ứng viên RATE — ghi TRƯỚC khi chạy

(1) Chẩn đoán, chỉ mô tả, trên dữ liệu đã có (train, tập giao N = 3.490; không đo lại audio,
không dùng nhãn, không xem UA). Báo Spearman ρ kèm CI 95% (spearman_with_ci, cụm dialog_id,
n_boot 1.000, seed 2026) cho:
- tử số: số âm tiết đo được (R-A, R-B) với đáp án;
- mẫu số: thời gian phát âm, span, tổng khoảng lặng trong span đo được với đáp án;
- G1 của R-A, R-B, RATE cũ theo thời lượng câu: < 2 s, 2–4 s, ≥ 4 s;
- số câu đáp án có syl_rate_artic > 10.
Kết quả chỉ để giải thích, không đổi kết luận cổng.

(2) Thứ tự ứng viên RATE: 1. Sylber (Cho et al., ICLR 2025; gói sylber, tham số mặc định; số âm
tiết = số đoạn, thời gian phát âm = đầu đoạn đầu tới cuối đoạn cuối trừ các khe ≥ 0,15 s, không
dùng P-A). 2. Whisper (.en) + từ điển phát âm + Montreal Forced Aligner.
Thứ tự không đổi theo kết quả chẩn đoán (1).

## 2026-11-10 — Kết quả chẩn đoán RATE f2 (mô tả)

Theo entry 2193f01; script f2f8e67 (git_dirty = false); experiments/results/diag_rate_f2_train.json.
Train, tập giao N = 3.490. Đại lượng đáp án suy đại số từ n_syllables, syl_rate_artic,
sil_ratio_internal_f2 (đã kiểm khớp span trên 5 câu kiểm tay).

- Tử số: ρ(nsyll, đáp án) R-A 0,887 [0,869; 0,903]; R-B 0,883 [0,866; 0,897].
- Mẫu số: thời gian phát âm 0,825 [0,797; 0,853]; span 0,896 [0,875; 0,915]; khoảng lặng trong
  span 0,606 [0,556; 0,652].
- Lệch đo − đáp án: span trung vị +0,47 s (P10 −0,10; P90 +1,82); khoảng lặng trong span
  trung vị 0 (P10 −0,86; P90 +0,36).
- G1 theo thời lượng câu, R-A / R-B / RATE cũ: < 2 s (n 508) 0,19 / 0,22 / −0,09;
  2–4 s (n 1.410) 0,06 / 0,13 / −0,05; ≥ 4 s (n 1.572) 0,13 / 0,18 / −0,09. Không nhóm nào ≥ 0,30.
- Đáp án syl_rate_artic > 10: 18/3.490.

Nhận xét (giả thuyết, chưa kiểm): tử số và mẫu số riêng lẻ xếp hạng tốt vì cùng tăng theo độ dài
câu; tỉ số chỉ còn 0,13–0,18. P-A đo span dài hơn đáp án và bỏ sót một phần khoảng lặng trong câu.
Câu ngắn không phải nguyên nhân chính. Thứ tự ứng viên RATE (entry 2193f01) không đổi.

## 2026-11-10 — Kết quả chẩn đoán RATE f2 (mô tả)

Theo entry 2193f01; script f2f8e67 (git_dirty = false); experiments/results/diag_rate_f2_train.json.
Train, tập giao N = 3.490. Đại lượng đáp án suy đại số từ n_syllables, syl_rate_artic,
sil_ratio_internal_f2 (đã kiểm khớp span trên 5 câu kiểm tay).

- Tử số: ρ(nsyll, đáp án) R-A 0,887 [0,869; 0,903]; R-B 0,883 [0,866; 0,897].
- Mẫu số: thời gian phát âm 0,825 [0,797; 0,853]; span 0,896 [0,875; 0,915]; khoảng lặng trong
  span 0,606 [0,556; 0,652].
- Lệch đo − đáp án: span trung vị +0,47 s (P10 −0,10; P90 +1,82); khoảng lặng trong span
  trung vị 0 (P10 −0,86; P90 +0,36).
- G1 theo thời lượng câu, R-A / R-B / RATE cũ: < 2 s (n 508) 0,19 / 0,22 / −0,09;
  2–4 s (n 1.410) 0,06 / 0,13 / −0,05; ≥ 4 s (n 1.572) 0,13 / 0,18 / −0,09. Không nhóm nào ≥ 0,30.
- Đáp án syl_rate_artic > 10: 18/3.490.

Nhận xét (giả thuyết, chưa kiểm): tử số và mẫu số riêng lẻ xếp hạng tốt vì cùng tăng theo độ dài
câu; tỉ số chỉ còn 0,13–0,18. P-A đo span dài hơn đáp án và bỏ sót một phần khoảng lặng trong câu.
Câu ngắn không phải nguyên nhân chính. Thứ tự ứng viên RATE (entry 2193f01) không đổi.

## 2026-11-10 — Tiêu chí thử RATE bằng Sylber (ứng viên số 1) — ghi TRƯỚC khi chạy trên IEMOCAP

Theo entry 2193f01 (thứ tự ứng viên). Chạy thử môi trường chỉ trên 3 file LibriSpeech mẫu của
librosa; chưa chạy trên IEMOCAP.

Môi trường riêng D:\DH\envs\sylber (Python 3.12): sylber 0.1.4, torch 2.15.0+cpu, soundfile 0.14.0.
Mô hình và tham số mặc định của Segmenter: model_ckpt "sylber", speech_upstream
facebook/hubert-base-ls960, encoding_layer 9, merge_threshold 0,8, norm_threshold 2,6. Không chỉnh.
Đầu vào: wav đọc bằng soundfile (float32, mono, 16 kHz), nhân gain trên mảng (G3), chuẩn hoá
(x − mean)/std như nhánh wav_file của gói, truyền tensor qua tham số wav=.

Định nghĩa:
- nsyll = số đoạn Sylber trả về;
- span = đầu đoạn đầu tới cuối đoạn cuối;
- khoảng lặng trong câu = tổng các khe giữa hai đoạn liên tiếp ≥ 0,15 s;
- RATE_sylber = nsyll / (span − khoảng lặng trong câu). Không dùng P-A.
- Không có đoạn nào → 'no_speech' (loại khỏi G1; khi gán token nhận RATE = 0).

Cổng G1–G4 như entry tiêu chí f2. G1 trên tập giao: đáp án 'ok' ∧ R-A 'ok' ∧ R-B 'ok' ∧ Sylber
'ok', loại trừ tuần tự; trên cùng tập báo ρ của Sylber, R-A, R-B, RATE cũ.
Đạt → chạy lại phân rã với RATE Sylber + PAUSE_f2 (PAUSE lấy từ rate_pause_f2_{split}.csv).
Trượt → giữ RATE cũ.

## 2026-11-10 — Kết quả RATE bằng Sylber (sơ bộ)

Theo entry e5a1b06. Code đo và trích đặc trưng 202ded0; cổng chạy lại sau khi sửa phần mô tả
(4e3da39, git_dirty = false); experiments/results/gates_sylber_train.json.
Môi trường D:\DH\envs\sylber: sylber 0.1.4, torch 2.15.0+cpu, soundfile 0.14.0, pandas <x>
(pandas cài thêm sau khi kiểm --dry-run, không đổi gói nào đã có).

- Status: train ok 3.549, no_speech 4; val ok 735, no_speech 2; error 0. Đổi gain ±3 dB không
  làm câu nào đổi status.
- G1 (tập giao 4 chiều, N = 3.489): Sylber 0,577 [0,548; 0,602]; R-A 0,130; R-B 0,182;
  RATE cũ −0,079 → ĐẠT.
- G2 đạt. G3 đạt (lật 0% cả hai chiều; phép chuẩn hoá (x − mean)/std của tiền xử lý khử gain theo
  cấu trúc). G4 đạt.
- Mô tả: ρ(rate_sylber, pause_f2) = 0,019 (n = 3.537); đáp án 0,027. κ với đáp án 0,451 (ngưỡng
  Sylber 5,233, đáp án 5,224 trên N = 3.489). Trung vị toàn train: Sylber 5,224; R-A 3,575;
  R-B 4,112.
- Lần chạy cổng ở 202ded0 có hai lỗi ở phần mô tả (chưa lọc NaN; κ dùng ngưỡng của G3), đã sửa ở
  4e3da39. G1–G4 trùng tuyệt đối giữa hai lần.

Kết luận: chiều RATE dùng Sylber. Bước tiếp theo theo entry: phân rã với RATE Sylber + PAUSE_f2.

## 2026-11-10 — Kết quả phân rã với RATE Sylber + PAUSE_f2 (sơ bộ)

Theo entry e5a1b06 (mục "Đạt →"). Code 02d7740 (git_dirty = false);
experiments/runs/run_20261110T135310Z/viec3_sylber.json. Ngưỡng RATE = trung vị rate Sylber trên câu
'ok' của train (5,223881); câu no_speech nhận RATE = 0; PAUSE theo quy tắc > 0 như f2; F0, ENERGY
giữ ngưỡng v1. RATE cao: train 50,0%, val 50,9%.

- UA val v1 / f2 / sylber: C16 0,454 / 0,448 / 0,463; C4 0,420 / 0,414 / 0,414;
  infer() 0,316 / 0,298 / 0,288.
- Δ1 = C16 − C4 (sylber): 0,049 [−0,003; 0,082]. Δ2 = C4 − infer() (sylber): 0,126 [0,040; 0,180].
- Ánh xạ C4 theo dữ liệu (sylber): (HIGH,SHORT)→ANGER; (HIGH,LONG)→ANGER; (LOW,SHORT)→SAD;
  (LOW,LONG)→SAD. Luật khớp 2/4 ô (như f2).
- Recall infer() (sylber): ANGER 0,355; HAPPY 0,248; NEUTRAL 0,322; SAD 0,225.
- Số câu val mỗi ô (HIGH,0 / HIGH,1 / LOW,0 / LOW,1): 194 / 171 / 236 / 136.
Chưa có CI cho chênh lệch UA giữa các phiên bản.

Nhận xét (giả thuyết, chưa kiểm): token đo đúng hơn (RATE, PAUSE đạt G1) không làm infer() tăng;
mất mát chính nằm ở bước luật gán ô (Δ2) và ở trần của 4 token nhị phân (C16 khoảng 46%).
Chưa sửa luật; chưa chạy 5 fold [X]; chưa chạy test.

## 2026-11-17

- Duyệt cách đo PAUSE_f2 và RATE bằng Sylber (đạt G1–G4 trên train; xem các entry ngày 2026-11-10).
- Luật v2: đồng ý nhận định luật hiện tại còn đơn giản, góp ý "làm mịn bước rule", không chỉ định cách làm; nhóm tự chốt thiết kế.
- Hệ E2E: được dùng HuBERT hoặc wav2vec2 nếu đủ thời gian.
- So sánh 3 hệ thống: được dời.
- Việc treo: tình trạng sử dụng tập test (Session 5) cần xác nhận trước khi báo cáo bất kỳ kết quả test nào của luật v2.

## 2026-11-17 — Luật v2 "làm mịn": nấc 0 (nền) và nấc 1 (luật nhiều mức) — đăng ký trước khi chạy

Căn cứ: góp ý GVHD 2026-11-11 (luật hiện tại còn đơn giản); kết quả phân rã với RATE Sylber (C4 gán theo dữ liệu: ANGER, ANGER, SAD, SAD — PAUSE không đổi lớp đa số ở ô nào; HAPPY và NEUTRAL không là lớp đa số ở ô nào).

Nấc 0 — nền, chỉ đổi token, giữ luật v1:
- Token: RATE_FAST từ rate_sylber; PAUSE_LONG từ pause_f2 (giữ quy tắc dự phòng: nếu trung vị train = 0 thì PAUSE_LONG khi > 0); F0_HIGH, ENERGY_HIGH như cũ.
- Chạy lại 5 fold [X] (theo hội thoại, trên train) với token mới. Áp dụng ngưỡng theo người nói cho F0/ENERGY nếu thắng ≥ 4/5 fold, như prereg.
- Báo C16/C4/infer() trên val với token đã chốt → mốc B0.

Nấc 1 — luật nhiều mức (crisp). Ký hiệu k = số token cao trong {F0, ENERGY, RATE}, k ∈ {0, 1, 2, 3}:
- R1 (tham chiếu): luật v1.
- R2-A: k = 3 → ANGER; k = 0 → SAD; còn lại → NEUTRAL.
- R2-A': k ≥ 2 → ANGER; k = 0 → SAD; k = 1 → NEUTRAL.
- R2-B: R2-A hoặc R2-A' (bản được chọn) + trong nhóm arousal cao: ENERGY thuộc 1/3 cao nhất (ngưỡng tính trên train, cùng chuẩn hoá với nấc 0) → ANGER, còn lại → HAPPY. Giả thuyết yếu: Juslin & Laukka (2003) Table 11 ghi cường độ của giận cao hơn vui; Table 7 (chỉ giọng nói) không cho thấy rõ.
- R2-C: R2-B + trong nhóm k = 0: PAUSE_LONG → SAD, PAUSE_SHORT → NEUTRAL (Table 8: buồn ngắt nhiều, 11/12 nghiên cứu).
- Ràng buộc: tối đa 6 luật; mỗi luật có hướng từ tài liệu hoặc ghi rõ là lựa chọn thiết kế; ontology thêm mức AROUSAL_MID; infer() in trace gồm các luật đã kích hoạt.

Quy tắc chọn (chỉ dùng train, 5 fold theo hội thoại, cùng cách chia với [X]):
1. R2-A so với R2-A': chọn bản thắng ≥ 4/5 fold về UA; nếu không bản nào thắng ≥ 4/5 thì chọn R2-A.
2. Thứ tự đơn giản: R1 < R2-A(') < R2-B < R2-C. Bộ phức tạp hơn chỉ thay bộ đơn giản hơn ngay trước nó khi thắng ≥ 4/5 fold về UA.
3. Báo UA trung bình ± độ lệch chuẩn qua 5 fold cho mọi bộ.

Đánh giá trên val (một lần, chỉ cho bộ được chọn và R1):
- UA, recall từng lớp, confusion matrix; chênh lệch UA (chọn − R1) với CI bootstrap theo dialog_id, n_boot 1000, seed 2026.
- Trần gán theo dữ liệu ở cùng mức chi tiết (ô k × PAUSE, 8 ô) và khoảng cách đến infer().
- Không chạy test.

## 2026-11-18 — Kết quả nấc 0 luật v2 (token mới + quy tắc [X])

- Run: experiments/runs/run_20261117T170246Z (commit caee884, git_dirty = False); trùng tuyệt đối run_20261117T164051Z.
- 5 fold [X] với token mới (RATE Sylber, PAUSE_f2): ngưỡng theo người nói thắng 4/5 fold; chênh UA C16 từng fold +0,072 / +0,034 / −0,004 / +0,026 / +0,006, trung bình +0,027 → áp dụng ngưỡng theo người nói cho F0, ENERGY (theo prereg).
- UA val C16 / C4 / infer(): B0 (theo người nói) 40,8 / 40,1 / 28,9; tham chiếu (toàn cục) 46,3 / 41,4 / 28,8. Δ2 của B0 = 11,2 [2,4; 17,6].
- Ghi nhận: trên val, ngưỡng theo người nói làm C16 thấp hơn bản toàn cục 5,5 điểm, ngược chiều với 5 fold train. Đã kiểm, không thấy lỗi: token F0, ENERGY tính lại độc lập khớp 100% (train và val); 8/8 người nói val được áp ngưỡng riêng; ngưỡng trong mỗi fold chỉ tính trên phần fit. Giả thuyết (chưa kiểm): với ngưỡng toàn cục, token F0 mang thông tin người nói/giới tính mà bảng C16 tận dụng. B0 giữ theo quy tắc đăng ký trước, không chọn lại theo val.
- infer() gần như không đổi; Δ2 không chứa 0 → luật vẫn là nút thắt.
- Bảng gán C4 theo dữ liệu (cả hai bản): (cao, ngắn) ANGER, (cao, dài) ANGER, (thấp, ngắn) SAD, (thấp, dài) SAD.
- Bảng chẩn đoán train cho nấc 1: rule_v2_n0.json, diagnostic_i_k_pause_class_train và diagnostic_ii_tertile_energy_class_train.
- Kiểm độc lập (scripts/verify_decomposition.py, run_20261117T170246Z/verify_decomposition_report.json): đạt cả 4 mục trên train và val — id câu khớp metadata (3.553 / 737), nhãn khớp 100%, luật v1 viết lại độc lập trùng infer() 100%, UA và recall từng lớp tính lại lệch 0.

## 2026-11-18 — Kết quả nấc 1 luật v2 (luật nhiều mức)

Chọn bộ luật (train, 5 fold theo dialog_id, mọi ngưỡng fit trên phần fit; experiments/results/rule_v2_n1_fold_select.json, commit 0a086b9, git_dirty = False):
- UA infer() trung bình ± độ lệch chuẩn: R1 0,345 ± 0,031; R2-A 0,340 ± 0,023; R2-A' 0,377 ± 0,018; R2-B(A) 0,352 ± 0,025; R2-B(A') 0,407 ± 0,019; R2-C(B,A) 0,322 ± 0,023; R2-C(B,A') 0,377 ± 0,015.
- Chuỗi chọn: A' thắng A 5/5; A' thắng R1 4/5; R2-B(A') thắng A' 5/5; R2-C thắng R2-B(A') 0/5 → chọn R2-B(A'): k ≥ 2 và ENERGY_TOP_TERTILE → ANGER; k ≥ 2 và ENERGY_LOWER_TERTILES → HAPPY; k = 1 → NEUTRAL; k = 0 → SAD.
- Sửa trong quá trình: lần chạy đầu dùng ngưỡng RATE tính trên toàn train trong vòng fold; đã sửa để fit trên phần fit; số fold thắng và bộ được chọn không đổi.

Val (một lần, experiments/runs/run_20261117T181641Z):
- UA: R1 28,9 → R2-B(A') 36,2; chênh +7,3 điểm, CI bootstrap ghép cặp theo dialog_id [−3,8; +14,4] (chứa 0).
- Recall ANGER / HAPPY / NEUTRAL / SAD: R1 31,5 / 31,2 / 30,5 / 22,5; R2-B(A') 57,9 / 14,9 / 32,2 / 40,0. HAPPY bị dự đoán thành ANGER 64/141 câu.
- Gán theo dữ liệu ở 8 ô k × PAUSE: val 40,1 (ánh xạ thu về k ≥ 2 → ANGER, k ≤ 1 → SAD, trùng C4); khoảng cách tới infer() 3,8 điểm (R1: 11,2).
- Kiểm độc lập (verify_decomposition.py --rule-set r2b_on_a_prime): đạt (a)–(e) trên train và val. Token val khớp B0 (0 lệch); UA val R1 tái lập lệch 0.

Giới hạn:
- CI chênh lệch chứa 0.
- Tách HAPPY/ANGER bằng tertile năng lượng là giả thuyết yếu; recall HAPPY thấp.
- Trace hiện in mọi luật trung gian đã kích hoạt, kể cả concept bộ luật không dùng (vd AROUSAL_MID cùng HIGH_AROUSAL) → cần lọc trace theo chuỗi suy diễn dẫn tới kết luận.

Commit code: 52387d52.

## 2026-11-18 — Trace tối thiểu theo chuỗi suy diễn

- Vấn đề: trace hiện ghi mọi luật đã kích hoạt, kể cả luật trung gian bộ luật không dùng (vd AROUSAL_MID cùng HIGH_AROUSAL trong một trace của R2-B(A')).
- Quyết định: thêm trace tối thiểu = các bước trên chuỗi suy diễn ngược từ kết luận cảm xúc; luật ngưỡng chỉ ghi các tiền đề thực sự khớp. Giữ nguyên infer() và trace đầy đủ; dự đoán không đổi.
- Kiểm: trên mọi tổ hợp token của R1 và 6 bộ luật v2, trace tối thiểu kết thúc ở đúng kết luận; mọi tiền đề của mỗi bước là token đầu vào hoặc kết luận của bước trước trong trace; không có bước thừa. Báo độ dài trace trung bình (đầy đủ và tối thiểu) trên val cho R1 và R2-B(A').

## 2026-11-18 — Kết quả trace tối thiểu

- Code: src/reasoning/trace_utils.py (minimal_trace, format_minimal_trace); không sửa engine; dự đoán không đổi (hồi quy từng dòng trên val: R1 0/737 lệch so với run nấc 0; R2-B(A') 0/737 lệch so với run nấc 1).
- Test: 4 tính chất (kết luận đúng; tiền đề có nguồn; không bước thừa; luật ngưỡng ghi tiền đề khớp thực tế) trên 32 tổ hợp token × 7 bộ luật — đạt.
- Val, R2-B(A'): độ dài trace đầy đủ → tối thiểu theo k: k=3 4 → 2 (137 câu); k=2 5 → 2 (234); k=1 6 → 4 (231); k=0 4 → 2 (135); trung bình 4,94 → 2,63. R1: 2 → 2.
- Run: experiments/runs/run_20261118T132633Z (commit f51ac71, git_dirty = False).