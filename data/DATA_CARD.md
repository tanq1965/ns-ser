# Data Card — NS-SER

## Dataset chính: IEMOCAP
- Nguồn: bản phát hành chính thức của USC SAIL (`IEMOCAP_full_release_withoutVideos`). Ngày tải: CHƯA GHI NHẬN — cần bổ sung thủ công nếu dùng cho báo cáo chính thức. KHÔNG phân phối lại audio/transcript/nhãn/alignment dưới bất kỳ hình thức nào (license USC SAIL).
- Class subset: 4-class (ANGER, HAPPY, SAD, NEUTRAL), ánh xạ theo `[CLASS-MAP]` (`docs/decisions_2026-10-03_prereg.md`): neu→NEUTRAL, hap/exc→HAPPY, ang→ANGER, sad→SAD; các nhãn khác (xxx, oth, fru, sur, fea, dis, …) bị loại khỏi tập 4-lớp nhưng vẫn giữ dòng trong `metadata.csv` (`emotion_4class` để trống).
- Số liệu thật (chạy `scripts/build_iemocap_metadata.py`, 6 kiểm tra mục 2 `docs/specs/spec_iemocap_prep.md` đều đạt — xem `docs/decisions.md` entry tương ứng):
  - Tổng số dòng nhãn: 10.039 (khớp đúng số file wav trên đĩa, không lệch chiều nào).
  - Số câu 4-lớp: **5.531** (khớp quy ước Ma et al., 2023).
  - 10 speaker (`Ses0{1-5}_{F,M}`), mỗi speaker đúng 1 session.
  - act ∈ [1,5] toàn bộ; wav 16kHz mono toàn bộ; `|duration_wav − duration_label|` ≤ 1,5e-4 s (không câu nào lệch > 0,1s).

### Số câu theo emotion_4class × session (toàn bộ metadata, 10.039 dòng)

| emotion_4class | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| ANGER | 229 | 137 | 240 | 327 | 170 |
| HAPPY | 278 | 327 | 286 | 303 | 442 |
| NEUTRAL | 384 | 362 | 320 | 258 | 384 |
| SAD | 194 | 197 | 305 | 143 | 245 |

### Số câu 4-lớp theo speaker_id

| speaker_id | Ses01_F | Ses01_M | Ses02_F | Ses02_M | Ses03_F | Ses03_M | Ses04_F | Ses04_M | Ses05_F | Ses05_M |
|---|---|---|---|---|---|---|---|---|---|---|
| Số câu 4-lớp | 528 | 557 | 481 | 542 | 522 | 629 | 528 | 503 | 590 | 651 |

### Split (dialog-level, `assign_splits`, xem entry decisions)

| session | split | #dialog (4-lớp) | #câu (4-lớp) |
|---|---|---|---|
| 1 | train | 24 | 963 |
| 1 | val | 4 | 122 |
| 2 | train | 25 | 820 |
| 2 | val | 5 | 203 |
| 3 | train | 27 | 944 |
| 3 | val | 5 | 207 |
| 4 | train | 25 | 826 |
| 4 | val | 5 | 205 |
| 5 | test | 31 | 1.241 |

Tổng theo split (mọi emotion_raw, không chỉ 4-lớp): train 6.501, val 1.368, test 2.170.

### act = 3,0 (tập con 4-lớp, theo split)
- train: 23,02% — val: 27,00% — test: 24,25% — toàn bộ 4-lớp: 23,83%

### Forced alignment (bước 5, chỉ kiểm tra — chưa dùng trong pipeline)
- **Đơn vị khung: 10 ms/khung (100 khung/giây)**, đo thực nghiệm trên 50 câu train ngẫu nhiên (seed 2026, tỉ số EFrm_cuối/duration_wav): trung bình 99,38 khung/giây, độ lệch chuẩn 0,36 — ổn định quanh 100, không giả định trước.
- Nhãn im lặng (xác minh thực nghiệm trên dữ liệu thật, không giả định trước):
  - `.wdseg`: `<sil>`, `<s>`, `</s>`
  - `.phseg`: `SIL`
  - `.syseg`: không có nhãn im lặng (file chỉ chứa âm tiết thật)
- Số câu 4-lớp có `has_alignment=True`: 5.530 / 5.531.
- **Câu bị thiếu alignment:** `Ses03M_impro03_M001` (dialog `Ses03M_impro03`, session 3, split train) — thiếu ít nhất 1 trong 3 file `.wdseg/.syseg/.phseg`. Câu này **KHÔNG bị loại khỏi `metadata.csv`** (`emotion_4class` vẫn có giá trị), chỉ không dùng được cho các tác vụ cần alignment (P1 — speaking rate/pause thật từ `.syseg`/`.phseg`) do `has_alignment=False`.

### Lưu trữ
- `data/iemocap/metadata.csv`: dữ liệu dẫn xuất từ nhãn IEMOCAP, nằm trong `.gitignore`, KHÔNG commit.

### Bản IEMOCAP đang dùng
- Nguồn: bản chính thức USC SAIL, tại
  `data/raw/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release`.
  Dung lượng: 24,065 GB, trong đó 76% là dữ liệu MOCAP (`.txt`);
  vẫn còn 28 file `.avi` dù tên thư mục là `withoutVideos`.
- Đề tài chỉ dùng:
  - `Session*/sentences/wav`: 10.039 file `.wav`, 16 kHz/16-bit/mono, 1,433 GB;
  - `Session*/sentences/ForcedAlignment`: 10.037 câu ×
    `.wdseg`/`.phseg`/`.syseg`/`.stseg`; thiếu `Ses03M_impro03_M001`,
    `Ses03F_impro07_M030`;
  - `Session*/dialog/EmoEvaluation`, `Session*/dialog/transcriptions`.
- `sentences/wav` có 4 file `.pk` có sẵn từ bản phát hành
  (`Ses01F_script01_3_F025`, `Ses02F_impro07_F019`, `Ses02M_script03_2_F041`,
  `Ses04F_impro08_F011`). Không dùng; không mở bằng pickle.

## Dataset dự phòng: MELD
- Dùng khi IEMOCAP access bị trễ quá thời hạn cho phép trong kế hoạch 14 tuần
- Split strategy: CHƯA CHỐT

## Concept labeling
- Phương pháp: rule-threshold — trích F0/energy/rate/pause thô, áp ngưỡng median-split tính trên tập train, gán concept token trực tiếp
- KHÔNG train MLP ở giai đoạn này
- Ngưỡng fit trên train, freeze cho val/test — không tính lại trên val/test (tránh leakage)
- Ngưỡng KHÔNG mang được giữa các dataset khác nhau (IEMOCAP/MELD/RAVDESS) — phải tính lại hoàn toàn nếu đổi dataset

## Lưu trữ
- Audio gốc và feature đã trích KHÔNG commit vào git (data/raw/, data/processed/ trong .gitignore) — license của IEMOCAP/MELD không cho phép phân phối lại
- Cấu trúc lưu trữ đầy đủ: xem docs/module_interfaces.md