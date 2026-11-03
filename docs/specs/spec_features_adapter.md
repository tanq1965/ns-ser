# Spec: Adapter đặc trưng IEMOCAP → hợp đồng bảng Việc 2

Căn cứ: entry `docs/decisions.md` "2026-11-01 — Adapter đặc trưng IEMOCAP và
nhánh tích hợp tạm". Chạy trên nhánh `tmp/integrate` (không push, không vào
`main`). Mục tiêu: sinh `data/iemocap/features_train.csv` và
`features_val.csv` đúng hợp đồng bảng `docs/specs/spec_viec2_K_P3_P1rate.md` mục 1,
dùng trực tiếp hàm của module perception (nhánh
`feat/perception-iemocap-pipeline`).

**Ràng buộc xuyên suốt:**
- Không sửa code trong `src/perception` (lỗi gõ `xend_to_end_predict` đã sửa
  ở bước A3, không liên quan module này).
- Không đọc, không trích đặc trưng, không ghi bảng nào cho `split == "test"`
  (Session 5) — chặn bằng `check_test_seal` (`src/evaluation/guards.py:4`).
- Đường dẫn/hằng số đặt trong `experiments/configs/features_adapter_iemocap.yaml`,
  không hard-code trong script. Root IEMOCAP: ưu tiên biến môi trường
  `IEMOCAP_ROOT`, fallback về giá trị trong config
  (`data/raw/IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release`).
- Chạy Python với UTF-8 (`PYTHONIOENCODING=utf-8` hoặc `python -X utf8`).

---

## 1. Đầu vào

- Đọc `data/iemocap/metadata.csv`. Cột đã xác nhận có trong file (đọc trực
  tiếp ngày 1/11): `audio_id, session, dialog_id, dialog_type, speaker_id,
  gender, emotion_raw, emotion_4class, val, act, dom, n_cat_raters,
  n_dim_raters, start, end, duration_label, wav_relpath, duration_wav,
  has_alignment, split`.
- Lọc: `emotion_4class` khác rỗng (không `NaN`) **và** `split ∈ {"train",
  "val"}`. Không lọc theo `has_alignment` (cột đó phục vụ P1-groundtruth,
  không phải adapter đặc trưng).
- Đường dẫn audio: dùng trực tiếp cột `wav_relpath` (đã gồm cả
  `SessionX/sentences/wav/<dialog_id>/<audio_id>.wav`, vd
  `Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav`) nối với
  `IEMOCAP_ROOT` — không tự dựng lại path từ `session`/`dialog_id`/`audio_id`
  vì cột đã có sẵn, tránh lệch quy ước đặt tên.

**Số liệu đếm được (đọc `metadata.csv` ngày 1/11, chỉ đếm, không đọc audio):**

| split | số câu `emotion_4class` không rỗng |
|---|---|
| train | **3.553** |
| val | 737 |

Khớp `docs/decisions.md` (sửa ở `0e51d1d`): cả 2 entry liên quan ("Nguồn nhãn
IEMOCAP", "Adapter đặc trưng IEMOCAP...") đã ghi đúng **3.553** câu train.

---

## 2. Đặc trưng

Gọi `extract_features` của module perception —
[`src/perception/features.py:26`](../../src/perception/features.py#L26):

```python
def extract_features(audio_path: str, audio_id: Optional[str] = None) -> AcousticFeatures
```

Trả về `AcousticFeatures` (dataclass,
[`src/perception/types.py:7-27`](../../src/perception/types.py#L7-L27)) gồm
`audio_id`, `duration_sec` (xác nhận có field này:
[`src/perception/types.py:9`](../../src/perception/types.py#L9)),
`sample_rate`, `f0_mean`, `f0_median`, `f0_std`, `voiced_fraction`,
`energy_mean`, `energy_std`, `voiced_segment_count`, `speaking_rate`,
`num_pauses`, `total_pause_duration`, `mean_pause_duration`,
`max_pause_duration`, `pause_ratio`. Không gọi hàm nào khác để tính 4 đặc
trưng chính — đúng 4 field `f0_mean`, `energy_mean`, `speaking_rate`,
`pause_ratio` là input cho ngưỡng (mục 3) và cột bảng (mục 6); `duration_sec`
là input cho cột `duration_sec` ở mục 6 (KHÔNG dùng `duration_wav` của
metadata — xem ghi chú ở bảng mục 6). Không sửa hàm này (kể cả cách tính
PAUSE hay sentinel `f0_mean = 0.0` khi không có khung hữu thanh).

---

## 3. Ngưỡng

Gọi `fit_thresholds` của module perception —
[`src/perception/concepts.py:20`](../../src/perception/concepts.py#L20):

```python
def fit_thresholds(train_features: List[AcousticFeatures], dataset: str = "MELD", split: str = "train") -> Thresholds
```

- Trước khi trích đặc trưng: `assert len(metadata_train) == expected_n_train`
  (`expected_n_train` đọc từ `experiments/configs/features_adapter_iemocap.yaml`,
  giá trị hiện tại = 3553, khớp `docs/decisions.md` sau `0e51d1d`) — kiểm trên
  **số dòng train trong metadata** (trước khi trích), dừng ngay nếu không
  khớp, không chạy trích đặc trưng trên số liệu sai.
- `fit_thresholds` chỉ nhận `AcousticFeatures` của các câu **train trích
  thành công** (loại câu lỗi — xem mục 7), không phải toàn bộ
  `expected_n_train` câu. `Thresholds.n_samples` phản ánh đúng số câu thực tế
  dùng để fit (có thể < `expected_n_train` nếu có câu lỗi); báo cáo mục 9 ghi
  rõ số câu train bị bỏ (= `expected_n_train - n_samples`, nếu > 0).
- Gọi với `dataset="IEMOCAP"`, `split="train"`.
- Ghi YAML bằng `save_thresholds` của module perception
  (`src/perception/concepts.py:41`) — giữ nguyên, không tự viết hàm ghi/đọc
  riêng, để `load_thresholds` + `Thresholds(**data)` đọc lại được bình
  thường. Sau khi `save_thresholds` ghi xong
  `experiments/configs/perception_thresholds_iemocap_official.yaml`, adapter
  thêm 1 dòng chú thích ở đầu file: `# label_source: metadata.csv` (dòng
  comment YAML, `yaml.safe_load` bỏ qua, không phải field của `Thresholds`).

---

## 4. Token

Gọi `predict_concepts` của module perception —
[`src/perception/concepts.py:52`](../../src/perception/concepts.py#L52):

```python
def predict_concepts(features: AcousticFeatures, thresholds: Optional[Thresholds] = None) -> ConceptPrediction
```

Luôn truyền `thresholds=<Thresholds fit ở mục 3>` tường minh (không để
`None` — tránh load nhầm `_DEFAULT_THRESHOLDS_PATH` = ngưỡng MELD). Mỗi
`ConceptToken.name` map sang cột 0/1 của bảng:

| `ConceptToken.name` | cột | giá trị |
|---|---|---|
| `F0_HIGH` / `F0_LOW` | `tok_F0` | 1 / 0 |
| `ENERGY_HIGH` / `ENERGY_LOW` | `tok_ENERGY` | 1 / 0 |
| `RATE_FAST` / `RATE_SLOW` | `tok_RATE` | 1 / 0 |
| `PAUSE_LONG` / `PAUSE_SHORT` | `tok_PAUSE` | 1 / 0 |

(`predict_concepts` luôn emit đúng 1 token/dimension — không có trường hợp
0 hoặc 2 token cần xử lý thêm.)

---

## 5. `threshold_version`

`threshold_version = "<tên file ngưỡng>_<8 ký tự đầu sha256 nội dung file>"`,
vd `perception_thresholds_iemocap_official_a1b2c3d4`. Tính **sau khi** đã ghi
file YAML ở mục 3 ra đĩa (hash trên đúng bytes đã ghi, không hash trên dict
trong RAM — tránh lệch nếu `yaml.safe_dump` không serialize tất định tuyệt
đối). Cùng 1 giá trị `threshold_version` cho mọi dòng của `features_train.csv`
và `features_val.csv` trong 1 lần chạy (ngưỡng fit 1 lần trên train, áp dụng
cho cả hai).

---

## 6. Đầu ra

2 file: `data/iemocap/features_train.csv`, `data/iemocap/features_val.csv`
(đường dẫn khớp sẵn với `experiments/configs/viec2.yaml` mục
`iemocap.features_train_path`). Đúng cột hợp đồng
`docs/specs/spec_viec2_K_P3_P1rate.md` mục 1, cũng là `REQUIRED_COLUMNS` của
`src/evaluation/features.py:15-34`:

| Cột | Nguồn |
|---|---|
| `audio_id` | `metadata.csv` |
| `dataset` | hằng số `"IEMOCAP"` |
| `split` | `metadata.csv` (`train` hoặc `val`) |
| `dialog_id` | `metadata.csv` |
| `speaker_id` | `metadata.csv` (đã đúng dạng `SesXX_F/M`) |
| `gender` | `metadata.csv` |
| `emotion_4class` | `metadata.csv` |
| `duration_sec` | `AcousticFeatures.duration_sec` (không dùng `duration_wav` của metadata — lấy đúng số pipeline dùng làm mẫu số, theo ghi chú cột trong hợp đồng) |
| `f0_mean`, `energy_mean`, `speaking_rate`, `pause_ratio` | `AcousticFeatures` |
| `num_pauses` | `AcousticFeatures.num_pauses` |
| `tok_F0`, `tok_ENERGY`, `tok_RATE`, `tok_PAUSE` | `ConceptPrediction` (mục 4) |
| `threshold_version` | mục 5 |

Bỏ các field khác của `AcousticFeatures` (`f0_median`, `f0_std`,
`voiced_fraction`, `energy_std`, `voiced_segment_count`,
`total_pause_duration`, `mean_pause_duration`, `max_pause_duration`,
`sample_rate`) — không nằm trong hợp đồng bảng, không ghi vào CSV chính thức
(vẫn có thể dùng nội bộ cho báo cáo mục 9, vd `voiced_segment_count`).

---

## 7. Câu trích lỗi

Nếu `extract_features` raise lỗi (file audio thiếu, không đọc được, v.v.):
bỏ câu đó khỏi bảng đầu ra, liệt kê `audio_id` + loại lỗi vào báo cáo cuối
(mục 9). Số câu lỗi của split train chính là "số câu bị bỏ" dùng để đối
chiếu `expected_n_train` ở mục 3 (`expected_n_train - n_samples` = số câu
lỗi của train, vì `n_samples` chỉ tính câu train trích thành công). Nếu tỉ
lệ lỗi > 1% số câu của split đó → dừng toàn bộ, không ghi bảng (kể cả phần
đã chạy xong), báo cáo danh sách lỗi và dừng.

---

## 8. Chạy dài (cache)

Ghi kết quả `extract_features` từng câu vào `data/iemocap/cache/` (đã nằm
trong `.gitignore` qua pattern `data/*`, không cần thêm dòng mới) theo khoá
`audio_id`, kèm 1 field `code_version` = sha256 nối nội dung
`src/perception/features.py` + `src/perception/audio_io.py` (2 file quyết
định kết quả `extract_features` — `features.py` tính đặc trưng,
`audio_io.py` load/resample audio đầu vào). Chạy lại script: nếu `audio_id`
đã có trong cache **và** `code_version` lưu trong cache khớp `code_version`
tính lại từ 2 file hiện tại thì đọc lại kết quả cache, không trích xuất lại.
Nếu `code_version` không khớp (2 file đã đổi từ lần cache trước) → trích lại
câu đó dù đã có trong cache, ghi đè bằng kết quả mới + `code_version` mới.
Cache lưu kết quả `AcousticFeatures` thô (trước khi áp ngưỡng) — vì ngưỡng có
thể đổi giữa các lần chạy trong khi đặc trưng âm học thì không, trừ khi
chính code trích (`features.py`/`audio_io.py`) đổi — đó là lý do cần
`code_version`.

---

## 9. Báo cáo mô tả (KHÔNG quyết gì ở bước này)

Trên **train**, in (không raise, không chặn chạy tiếp):
- Số câu `f0_mean == 0.0` (sentinel "không có khung hữu thanh" —
  `src/perception/features.py:36`).
- Số câu `voiced_segment_count == 0`.
- Phân bố `pause_ratio`: min, p50, p90, p99, max, và tỉ lệ số câu có
  `pause_ratio > 0.20`.
- 4 giá trị ngưỡng đã fit (`f0_mean`, `energy_mean`, `speaking_rate`,
  `pause_ratio` của `Thresholds`).

Đây là báo cáo quan sát cho K5 và các bước sau (P3, [P1-RATE]) dùng, không
tự ý đổi ngưỡng hay loại câu dựa trên số này.

---

## 10. Test — `tests/test_build_features_table.py`

Toàn bộ dùng dữ liệu giả trong `tmp_path` (fixture tự tạo vài file `.wav`
ngắn hoặc monkeypatch `extract_features`/`load_audio` — **không đọc IEMOCAP
thật**, không cần `IEMOCAP_ROOT`). Các case bắt buộc:

1. Train ra đủ N/N câu theo metadata giả truyền vào (N nhỏ, vd 5) — kiểm tra
   không rơi câu nào ngoài lý do lỗi.
2. `emotion_4class`, `dialog_id`, `speaker_id`, `gender` trong bảng ra khớp
   100% với metadata giả đầu vào (join lại theo `audio_id` rồi so sánh).
3. Token tái tạo được: gọi lại `predict_concepts(features, thresholds)` trực
   tiếp trên `AcousticFeatures` tương ứng, so với cột `tok_*` trong bảng ra —
   phải khớp.
4. Ngưỡng fit đúng số câu train giả truyền vào (không lẫn câu val).
5. Bảng ra chỉ có `split ∈ {train, val}` — không dòng nào `split == "test"`,
   dù metadata giả truyền vào có cả 3 split.
6. Hàm xây bảng nhận tham số `splits` (danh sách split được yêu cầu, từ CLI
   `--splits`, mặc định `["train", "val"]`) và chỉ gọi
   `check_test_seal(s, final_comparison=...)` cho **từng split trong
   `splits`** — KHÔNG lặp qua các giá trị split có trong `metadata` (khác
   `iemocap_p1_groundtruth`: xem kết quả kiểm Việc 1 cùng ngày —
   `metadata.csv` thật luôn có `split=="test"`, nếu guard theo mọi split có
   trong metadata thì mọi lời gọi, kể cả chỉ xin train/val, đều raise). Test
   case: gọi với `splits=["test"]`, `final_comparison=False` → raise
   `RuntimeError`, không ghi gì ra đĩa. Gọi với `splits=["train", "val"]`
   (metadata giả vẫn có vài dòng `split=="test"` không được yêu cầu) → KHÔNG
   raise, chạy bình thường.
7. **Assert số câu train thật = 3.553** (không phải 3.552 — xem mục 1) chỉ
   khi test đọc `data/iemocap/metadata.csv` thật để kiểm số lượng (không đọc
   audio thật) — nếu không cần, bỏ qua case này, chỉ kiểm bằng dữ liệu giả ở
   case 1–4.

---
