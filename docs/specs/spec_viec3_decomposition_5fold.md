# Spec Việc 3: phân rã C16/C4/infer() và quy tắc 5 fold cho [X]

Căn cứ: `docs/decisions_2026-10-03_prereg.md` (mục `[X]` dòng 52-71, mục `[Z]`
dòng 86-100: `UA(E2E) − UA(NS) = [E2E−C16] + [C16−C4] + [C4−infer()]`),
`docs/decisions_2026-10-03_prereg.md` mục `[P1-RATE]` dòng 186-191,
`docs/decisions.md` entry `2026-11-02 — Kết quả Việc 2`.

**Nguồn định nghĩa P5 và phân rã UA:** tài liệu D6 "NS-SER — Proxy
validation + Evaluation metrics" (29/9/2026), Phần A mục P5 và mục "Phân rã
UA · 3 mức, 2 khoảng chênh". **File D6 không có trong repo** — các định
nghĩa dưới đây (ánh xạ theo P(ô | lớp), ô rỗng theo ô chứa, quan hệ
C16 ≥ C4 ≥ infer() trên tập fit) lấy từ D6, không phải suy ra từ prompt.

## Nguyên tắc chung

- Chỉ dùng `split == "train"` (fit) và `split == "val"` (đánh giá). Gọi
  `check_test_seal` theo split được yêu cầu — không đọc `split == "test"`.
- Không sửa `src/perception`, `src/reasoning`, file prereg. Hằng số (seed,
  số fold, số lần bootstrap, ngưỡng kích hoạt) đặt trong
  `experiments/configs/viec3.yaml`.
- Không đổi token hay ngưỡng chính thức (`tok_*`, `threshold_version` trong
  `features_train.csv`/`features_val.csv`) — kết quả v1 dùng nguyên các cột
  này. Phần 5-fold tính ngưỡng/token riêng, chỉ để báo cáo, không ghi đè.

---

## 1. Định nghĩa ô

- **C16** = tổ hợp `(tok_F0, tok_ENERGY, tok_RATE, tok_PAUSE)` — 16 ô
  (2⁴), lấy trực tiếp từ 4 cột `tok_*` đã có trong bảng đặc trưng.
- **C4** = `AROUSAL × PAUSE` (4 ô). `AROUSAL = HIGH` nếu `tok_F0 +
  tok_ENERGY + tok_RATE ≥ 2` (khớp `R_AROUSAL_HIGH`, `min_matches=2`, input
  `[F0_HIGH, ENERGY_HIGH, RATE_FAST]` trong `knowledge/rules/arousal.yaml`
  dòng 1-9), ngược lại `LOW` (khớp `R_AROUSAL_LOW`). `PAUSE` lấy trực tiếp
  từ `tok_PAUSE`. 4 ô: `(HIGH, LONG)`, `(HIGH, SHORT)`, `(LOW, LONG)`,
  `(LOW, SHORT)`.
- **infer()**: gọi `src.reasoning.infer` thật, nạp KG thật bằng
  `src.knowledge.kg.load_kg("knowledge")`. Dựng `ConceptPrediction` từ 4 cột
  `tok_*` của mỗi dòng: `tok_d=1` → thêm token HIGH/FAST/LONG của dimension
  đó vào `concepts`; `tok_d=0` → thêm token LOW/SLOW/SHORT. `infer()` trả
  `emotion=None` khi không match rule nào (`no_match`) — **tính là sai
  trong recall và UA** (D6); báo thêm riêng tỉ lệ no-match.

## 2. Bảng ánh xạ ô → lớp (fit trên train)

- Với mỗi ô (của C16 hoặc C4), ước lượng `P(ô | lớp)` trên tập fit bằng tỉ
  lệ `count(lớp, ô) / count(lớp)` (chuẩn hoá theo cột lớp trước, **không**
  phải theo lớp đa số trong ô). Gán ô cho lớp có `P(ô | lớp)` lớn nhất.
- **Hoà điểm:** thứ tự cố định `ANGER < HAPPY < NEUTRAL < SAD` — chọn lớp
  nhỏ nhất trong thứ tự này khi có từ 2 lớp đạt max bằng nhau.
- **Ô rỗng trên tập fit:**
  - C16: dùng ánh xạ **đã fit** của ô C4 chứa nó (D6, khớp entry
    `docs/decisions.md` 2026-11-02). Chỉ khi ô C4 đó **cũng rỗng** mới gán
    theo nhãn mà `infer()` suy ra cho ô C4 đó.
  - C4: gán theo nhãn mà `infer()` suy ra cho ô C4 đó (ví dụ `(HIGH, LONG)`
    → `R_HAPPY`).
  - (`infer()` không có khái niệm "ô rỗng" — luôn tính được từ rule set,
    nên không cần xử lý riêng.)
- Test dựng ví dụ cố ý lệch lớp để P(ô|lớp) max và "lớp đa số trong ô" cho
  kết quả khác nhau, xác nhận code dùng đúng P(ô|lớp).

## 3. Đo lường

- **UA** = trung bình recall 4 lớp (`ANGER, HAPPY, NEUTRAL, SAD`).
- Báo `UA(C16)`, `UA(C4)`, `UA(infer)` trên **cả train và val** (train để
  kiểm `C16 ≥ C4 ≥ infer()` theo cấu trúc — D6; đây là tính chất kỳ vọng
  trên tập fit, **không** kỳ vọng đúng trên val).
- Recall từng lớp riêng cho cả 3 mức, trên cả 2 split.
- Tỉ lệ no-match của `infer()` (riêng, không tính là 1 lớp).
- Bảng đếm lớp × ô cho C4 (4 ô × 4 lớp, trên val) + lớp được bảng ánh xạ
  gán cho từng ô trong 4 ô đó — **nêu riêng ô `(HIGH, LONG)`** (đây là ô
  `R_HAPPY` dùng trong `infer()`, theo `knowledge/rules/emotion.yaml`
  dòng 7-15).

### Hai khoảng chênh — CI bootstrap theo cặp (không lấy hiệu hai CI riêng)

- `Δ1 = UA(C16) − UA(C4)`, `Δ2 = UA(C4) − UA(infer)`, tính trên val.
- CI 95%: bootstrap 1000 lần theo cụm `dialog_id` (seed 2026). **Mỗi lần
  resample**, dùng CÙNG một mẫu giả (cùng tập `dialog_id` được chọn lại)
  để tính cả `UA(C16)` và `UA(C4)` (hoặc `UA(C4)` và `UA(infer)`), rồi lấy
  hiệu ngay trên mẫu đó — không bootstrap `UA(C16)` và `UA(C4)` độc lập rồi
  lấy hiệu của hai CI.
- `src/evaluation/stats_utils.bootstrap_ci` chỉ nhận 1 `compute_stat` trên
  1 bảng — không hỗ trợ tính đồng thời 2 thống kê trên cùng mẫu giả rồi lấy
  hiệu. Viết hàm riêng `paired_bootstrap_ci(compute_pair, data, cluster_col,
  n_boot, seed)` trong `decomposition.py`: giống `bootstrap_ci` nhưng
  `compute_pair(d) -> (stat_a, stat_b)`, trả về CI của `stat_a − stat_b`
  theo đúng cách resample-một-lần-dùng-chung ở trên. Có test riêng (so với
  tính tay trên ví dụ nhỏ).

## 4. 5 fold cho [X] (chỉ báo cáo, không áp dụng)

Chỉ áp cho **F0 và ENERGY** (2 chiều kích hoạt `[X]` theo kết quả Việc 2;
RATE, PAUSE không kích hoạt).

- Xáo danh sách `dialog_id` của train bằng seed 2026 (`numpy.random.default_
  rng(2026).permutation`), chia 5 nhóm gần bằng nhau (chênh lệch cỡ nhóm
  tối đa 1 `dialog_id`).
- Với mỗi fold: phần fit = 4 nhóm còn lại, phần kiểm định = nhóm giữ lại.
- **(i) ngưỡng toàn cục:** trung vị của `f0_mean`/`energy_mean` trên **mọi
  câu** của phần fit (kể cả câu `f0_mean == 0`/`energy_mean == 0` —
  không loại trừ). `tok = 1` khi `giá trị ≥ ngưỡng`.
- **(ii) ngưỡng riêng theo `speaker_id`:** trung vị `f0_mean`/`energy_mean`
  riêng cho từng `speaker_id` trong phần fit. Train IEMOCAP có **8**
  `speaker_id` (Session 1-4, không phải 10 — 10 diễn viên là tổng cả 5
  Session, Session 5 là test). RATE và PAUSE giữ ngưỡng toàn cục (không
  kích hoạt `[X]`, không cần đổi). Speaker nào **không có mặt** trong phần
  fit của fold đó (0 dòng) thì dùng ngưỡng toàn cục của fold đó cho F0/ENERGY
  (prereg dòng 64-65: "Người nói khác dùng ngưỡng toàn cục").
- Fit lại bảng ánh xạ C16 (mục 2) trên phần fit, bằng token vừa tính (i)
  hoặc (ii) — không dùng `tok_*` gốc của file. Tính `UA(C16)` trên phần
  kiểm định cho cả (i) và (ii).
- Báo: `UA(i)`, `UA(ii)` từng fold, số fold (ii) **thắng** (`UA(ii) >
  UA(i)` — nghiêm ngặt; bằng nhau không tính là thắng), chênh lệch trung
  bình `UA(ii) − UA(i)` trên 5 fold. Theo quy tắc prereg (dòng 69): "chọn
  (ii) nếu thắng ≥ 4/5" — **chỉ nêu kết quả theo quy tắc này, không áp
  dụng** (không đổi token chính thức).

## 5. Kiểm nhất quán token (điều kiện bắt buộc)

- Tính ngưỡng toàn cục (mục 4.(i), trung vị trên mọi câu, kể cả
  `f0_mean == 0`) trên **toàn bộ `features_train.csv`** cho **cả 4 chiều**
  (F0, ENERGY, RATE, PAUSE), suy ra `tok_F0`, `tok_ENERGY`, `tok_RATE`,
  `tok_PAUSE` theo `giá trị ≥ ngưỡng`.
- So với 4 cột `tok_*` đã có trong file: phải khớp **100% dòng**, cả 4
  cột.
- **Không đạt 100% → DỪNG script và báo lỗi ngay, không tự điều chỉnh cách
  tính** (không đổi hướng so sánh, không loại trừ dòng `f0_mean == 0`, không
  đổi theo ngưỡng/token khác để "cho khớp").

## 6. Test (dữ liệu giả, `tmp_path`)

1. `C16 ≥ C4 ≥ infer()` theo UA trên tập fit (dựng bảng nhỏ sao cho C16 tách
   hoàn hảo, C4 kém hơn, infer() kém hơn hoặc bằng C4).
2. Ánh xạ chọn lớp theo `P(ô|lớp)` max, không theo lớp đa số trong ô — ví
   dụ cụ thể hai cách cho kết quả khác nhau.
3. Ô rỗng và hoà điểm (thứ tự `ANGER<HAPPY<NEUTRAL<SAD`): dựng 2 trường hợp
   cho C16 rỗng — (a) ô C4 chứa nó CÓ dữ liệu trên tập fit → C16 rỗng nhận
   đúng nhãn ánh xạ đã fit của ô C4 đó; (b) ô C4 chứa nó CŨNG rỗng → C16
   rỗng nhận nhãn mà `infer()` suy ra cho ô C4 đó. Dựng riêng 1 trường hợp
   C4 rỗng → nhận nhãn `infer()`.
4. Chia fold theo `dialog_id`: không có `dialog_id` nào (và do đó không
   câu nào của cùng hội thoại) nằm ở 2 fold khác nhau.
5. Yêu cầu `split="test"` mà không truyền `--final-comparison` → bị chặn
   (`check_test_seal`).
6. `paired_bootstrap_ci`: so với tính tay trên ví dụ nhỏ (vài cụm, giá trị
   cố định) — xác nhận lấy hiệu **trong cùng 1 lần resample**, không phải
   hiệu của 2 CI tính riêng.
7. Kiểm nhất quán token: ví dụ có 1 dòng bị sửa lệch tok để xác nhận hàm
   phát hiện và dừng (raise), không âm thầm bỏ qua.
