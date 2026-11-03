# Spec Việc 2: K1–K5, P3, [P1-RATE]

Căn cứ: entry đăng ký trước `decisions_2026-10-03_prereg` (gọi tắt "prereg") và entry ngày 2026-10-17.

## Nguyên tắc chung

- **Viết code theo hợp đồng bảng dữ liệu (mục 1),** không phụ thuộc vào code pipeline. Kiểm thử bằng dữ liệu giả.
- **Chạy được ngay:** phần A (đáp án P1 từ forced alignment và transcript). Phần này không đụng tới đặc trưng hay token.
- **Chờ bảng đặc trưng:** phần B (K1–K5), C (P3), D (đánh giá [P1-RATE]).
- **Điều kiện bắt buộc trước khi chạy B, C, D trên dữ liệu thật:** entry prereg đã được commit. Script kiểm tra bằng `git log` có commit chứa file đó, ghi hash vào `prereg_commit` của config run; nếu không có thì dừng.
- **Chỉ dùng `split == "train"`.** Gọi `check_test_seal` ở mọi điểm vào. Val không dùng trong Việc 2.

---

## 1. Hợp đồng bảng đặc trưng

Một file cho mỗi (dataset, split): `data/<dataset>/features_<split>.csv`.

| Cột | Kiểu | Ghi chú |
|---|---|---|
| `audio_id` | str | khoá ghép với metadata |
| `dataset` | `MELD` hoặc `IEMOCAP` | |
| `split` | `train`, `val` hoặc `test` | |
| `dialog_id` | str | MELD: `Dialogue_ID`; IEMOCAP: `dialog_id` |
| `speaker_id` | str | MELD: cột `Speaker`; IEMOCAP: `SesXX_F/M` |
| `gender` | `F`, `M` hoặc trống | MELD: chỉ gán cho 6 nhân vật chính (theo prereg) |
| `emotion_4class` | str | |
| `duration_sec` | float | đúng thời lượng pipeline dùng làm mẫu số |
| `f0_mean`, `energy_mean`, `speaking_rate`, `pause_ratio` | float | 4 đặc trưng của pipeline |
| `num_pauses` | int | nếu pipeline có; không có thì để trống |
| `tok_F0`, `tok_ENERGY`, `tok_RATE`, `tok_PAUSE` | 0 hoặc 1 | 1 = HIGH, FAST hoặc LONG |
| `threshold_version` | str | ví dụ `MELD_train_2026-09-28` |

- Hàm `load_feature_table(path) -> DataFrame`:
  - Kiểm tra đủ cột và đúng kiểu.
  - Gọi `check_test_seal(split)`.
  - Báo số dòng thiếu giá trị theo từng cột. Không tự điền giá trị thiếu.
- Viết thêm `scripts/make_fake_features.py`: sinh bảng giả đúng hợp đồng, để chạy thử toàn bộ phần B–D.

---

## Phần A: Đáp án cho P1

### A1. IEMOCAP từ forced alignment (chỉ train, chỉ câu `has_alignment`)

Đơn vị khung là 10 ms, theo DATA_CARD.

| Cột | Cách tính |
|---|---|
| `n_syllables` | số dòng âm tiết trong `.syseg` |
| `syl_rate_total` | `n_syllables / duration_wav`. Mẫu số gồm cả khoảng lặng, cùng định nghĩa với `speaking_rate` theo prereg. |
| `sil_ratio_all` | tổng thời lượng các segment `SIL` trong `.phseg` / `duration_wav` |
| `sil_ratio_internal` | như trên, nhưng bỏ segment `SIL` ở đầu và cuối câu |
| `n_internal_pauses` | số segment `SIL` ở giữa câu dài ≥ 0,15 s. Chỉ để mô tả. |

Xuất ra `data/iemocap/p1_groundtruth_train.csv`. In thêm phân bố của từng cột.

### A2. MELD từ transcript (chỉ train)

- Đếm âm tiết của cột `Utterance` bằng CMU Pronouncing Dictionary (gói `pronouncing` hoặc `nltk` cmudict): số âm vị có chữ số trọng âm.
- Từ không có trong từ điển: đếm nhóm nguyên âm.
- Trước khi đếm, bỏ dấu câu và chuẩn hoá ký tự lỗi mã hoá của MELD.
- In tỉ lệ từ không có trong từ điển.
- Xuất ra `data/meld/p1_syllables_train.csv` với các cột `audio_id`, `n_syllables`, `oov_rate`. Mẫu số (`duration_sec`) lấy từ bảng đặc trưng khi ghép ở phần D.

**Kiểm thử:** đếm âm tiết đúng cho các từ mẫu "emotion" (3), "excuse" (2), "I" (1); đọc đúng `.phseg` và `.syseg` giả.

---

## Phần B: K1–K5 (chờ bảng đặc trưng; K1 cần code pipeline)

| Mã | Phép đo | Quy tắc kết luận (theo prereg) |
|---|---|---|
| K1 | (1) grep code: `normaliz`, `loudnorm`, `pyloudnorm`, `np.max(np.abs`. (2) Trên audio **sau khi qua `load_audio` của pipeline** (train): peak (dBFS) và RMS toàn file (dB) | Peak-normalized nếu ≥ 95% file có peak cách giá trị phổ biến nhất ≤ 0,1 dB. Loudness-normalized nếu độ lệch chuẩn RMS toàn file < 1 dB. Ngoài ra: không chuẩn hoá. |
| K2 | grep cách tính `voiced_segment_count`; Spearman ρ(`speaking_rate`, (`num_pauses` + 1)/`duration_sec`) | ρ ≥ 0,9 → RATE là đại lượng tần suất khoảng ngắt |
| K3 | Hiệu tập `audio_id` giữa metadata (4 lớp, train) và bảng đặc trưng | Liệt kê ID bị thiếu kèm lý do |
| K4 | grep cách tính `energy_mean`; Spearman ρ(`energy_mean`, `pause_ratio`) | Chỉ mô tả |
| K5 | Đếm NaN hoặc giá trị thay thế của `f0_mean` | Chỉ mô tả |

---

## Phần C: P3

### C1. Cramér's V có hiệu chỉnh chệch (Bergsma, 2013)

Bảng chéo có r hàng, k cột, n mẫu:

```
phi2      = chi2 / n                                   (chi2 Pearson, không hiệu chỉnh Yates)
phi2_corr = max(0, phi2 - (k-1)(r-1)/(n-1))
k_corr    = k - (k-1)^2/(n-1)
r_corr    = r - (r-1)^2/(n-1)
V_corr    = sqrt(phi2_corr / min(k_corr-1, r_corr-1))
```

- Trước khi chạy dữ liệu thật: đối chiếu công thức với bài gốc (https://doi.org/10.1016/j.jkss.2012.10.002) và ghi lại đã đối chiếu.
- **Kiểm thử:**
  - Dữ liệu độc lập, n lớn, 6 nhóm: V_corr ≈ 0 (< 0,02).
  - Liên hệ hoàn hảo: V_corr = 1.
  - Bảng 2×2 cân bằng 90/10 – 10/90: V_corr ≈ 0,8.

### C2. Các phép đo

**Trên MELD train**, chỉ dùng 6 nhân vật chính:
- V(`tok_d`, `speaker_id`) cho cả 4 dimension.
- V(`tok_F0`, `gender`).

**Trên IEMOCAP train** (Session 1–4, 8 speaker): các phép đo như trên, giới tính lấy từ metadata.

**Mỗi giá trị V báo cáo kèm:**
- Ước lượng điểm.
- 95% CI bằng bootstrap theo cụm `dialog_id` (1.000 lần, seed 2026).
- Cờ kích hoạt: `V_corr ≥ 0,30` trên ước lượng điểm, theo prereg [X].

**Phân tích độ nhạy** (không dùng để kích hoạt): cùng các V trên, nhưng chỉ tính trên câu NEUTRAL.

### C3. Ma trận Spearman (mô tả)

- Biến: 4 đặc trưng, cộng `duration_sec`, `1/duration_sec`, và (`num_pauses` + 1)/`duration_sec` nếu có.
- Làm riêng cho MELD train và IEMOCAP train.
- Đánh dấu riêng hai cặp RATE–PAUSE và ENERGY–PAUSE.

**Nếu [X] kích hoạt:** chỉ báo cáo và dừng. Quy tắc 5 fold để chọn phương án dùng C16, nên sẽ nằm trong spec Việc 3.

---

## Phần D: Đánh giá [P1-RATE] (chờ bảng đặc trưng)

| Dataset | Phép đo | Tiêu chí (prereg) |
|---|---|---|
| IEMOCAP train | Spearman ρ(`speaking_rate`, `syl_rate_total`) | Đạt nếu ρ ≥ 0,30 |
| MELD train | Spearman ρ(`speaking_rate`, `n_syllables` / `duration_sec`) | Đạt nếu ρ ≥ 0,30 |
| IEMOCAP train | Spearman ρ(`pause_ratio`, `sil_ratio_all`) và ρ(`pause_ratio`, `sil_ratio_internal`) | Chỉ mô tả |

Mỗi ρ báo cáo kèm 95% CI bootstrap theo cụm `dialog_id`. Kết luận đạt/không đạt dựa trên ước lượng điểm.

---

## 2. Đầu ra

- **Kết quả số:** `experiments/runs/<run_id>/viec2.json`, gồm mọi con số, các cờ, `prereg_commit`, `threshold_version`, và số mẫu dùng cho từng phép đo.
- **Config:** `experiments/configs/viec2.yaml`, gồm seed, số lần bootstrap, đường dẫn tới các bảng.
- **Báo cáo:**
  1. Kết quả K1–K5.
  2. Bảng V kèm cờ kích hoạt.
  3. Ma trận Spearman.
  4. Kết luận [P1-RATE] cho từng dataset.
