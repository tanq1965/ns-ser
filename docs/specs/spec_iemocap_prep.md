# Spec: Chuẩn bị IEMOCAP cho NS-SER (bước 3–6)

Dữ liệu IEMOCAP nằm **ngoài** repo; repo chỉ chứa code, config và metadata không kèm audio.

Hạn: pipeline chạy xong trên IEMOCAP trước 26/10/2026, theo quy tắc chọn bộ dữ liệu chính trong entry [Z].

---

## 0. Tiền điều kiện

1. **Python.** Trước khi làm gì khác, xác nhận Python 3.10+ chạy được trong môi trường của repo, có `soundfile`, `librosa`, `pandas`, `numpy`, `pyyaml`. Nếu thiếu, dừng lại và báo cáo; không cài vào môi trường hệ thống khi chưa hỏi.
2. **Đường dẫn dữ liệu.** Đọc đường dẫn gốc từ biến môi trường `IEMOCAP_ROOT`, trỏ tới `.../IEMOCAP_full_release_withoutVideos/IEMOCAP_full_release`. Không hard-code đường dẫn tuyệt đối trong code hay config đã commit.
3. **Git.**
   - Thêm vào `.gitignore`: `data/raw/`, `*.wav`, `*.avi`, và mọi file đặc trưng hoặc cache sinh từ audio.
   - Kiểm tra `git status` để chắc không có audio nào được stage.
4. **License.** Không commit, không upload, không chia sẻ bất kỳ file nào của IEMOCAP: audio, transcript, nhãn, alignment. File `metadata.csv` (mục 2) là dữ liệu dẫn xuất từ nhãn của IEMOCAP, nên cũng phải nằm trong `.gitignore`. Chỉ commit code sinh ra file đó.

---

## 1. Những gì đã xác minh về cấu trúc (đọc ngày 17/10/2026)

| Thành phần | Đường dẫn | Ghi chú |
|---|---|---|
| Audio từng câu | `SessionX/sentences/wav/<dialog_id>/<turn_name>.wav` | 16 kHz, mono, PCM 16-bit. Tổng 10.039 file (S1 1.819, S2 1.811, S3 2.136, S4 2.103, S5 2.170). |
| Nhãn | `SessionX/dialog/EmoEvaluation/<dialog_id>.txt` | Chỉ đọc file ở cấp ngoài cùng; bỏ qua các thư mục con. |
| Dòng nhãn | `[6.2901 - 8.2357]  Ses01F_impro01_F000  neu  [2.5000, 2.5000, 2.5000]` | Header của file ghi `[V, A, D]` = valence, **activation**, dominance (khớp README gốc). |
| Dòng của từng người chấm | `C-E2: Neutral; ()` cho nhãn loại; `A-E3: val 3; act 2; dom 2; ()` cho nhãn chiều | Chỉ dùng để đếm số người chấm |
| Forced alignment | `SessionX/sentences/ForcedAlignment/<dialog_id>/<turn_name>.{wdseg,syseg,phseg,stseg}` | `.wdseg` (từ), `.syseg` (âm tiết), `.phseg` (âm vị) là text. `.stseg` có phần nhị phân: bỏ qua. Cột `SFrm EFrm …`, đơn vị khung chưa xác minh (xem mục 4). |

---

## 2. Bước 3: lấy nhãn → `data/iemocap/metadata.csv`

Module: `src/data/iemocap.py`, hàm `build_metadata(root: Path) -> pd.DataFrame`. Script chạy: `scripts/build_iemocap_metadata.py`.

**Cách đọc nhãn:**
- Với mỗi file `EmoEvaluation/*.txt`, chỉ lấy các dòng khớp regex:
  ```
  ^\[(\d+\.\d+) - (\d+\.\d+)\]\s+(\S+)\s+(\w+)\s+\[(\d+\.\d+), (\d+\.\d+), (\d+\.\d+)\]
  ```
  Các nhóm theo thứ tự: start, end, turn_name, emotion_raw, val, act, dom.
- `n_cat_raters`: số dòng bắt đầu bằng `C-` thuộc khối của câu đó.
- `n_dim_raters`: số dòng bắt đầu bằng `A-` thuộc khối của câu đó.

**Cách lấy người nói:**
- Lấy giới tính bằng regex `_([FM])\d{3}$` trên `turn_name`. Ví dụ `Ses05M_script01_1_F002` ra `F`.
- Chữ F hoặc M trong `SesXXF` / `SesXXM` **không** phải người nói. Không dùng nó.
- `speaker_id` = `Ses{XX}_{gender}`, ví dụ `Ses05_F`. Phải có đúng 10 speaker.

**Ánh xạ 4 lớp** (theo entry [CLASS-MAP]):

| emotion_raw | emotion_4class |
|---|---|
| neu | NEUTRAL |
| hap, exc | HAPPY |
| ang | ANGER |
| sad | SAD |
| mọi nhãn khác (xxx, oth, fru, sur, fea, dis, …) | bỏ (để trống, không xoá dòng) |

**Cột của `metadata.csv`:**

| Cột | Nội dung |
|---|---|
| `audio_id` | `turn_name` |
| `session` | 1–5 |
| `dialog_id` | ví dụ `Ses01F_impro01` |
| `dialog_type` | `impro` hoặc `script` |
| `speaker_id`, `gender` | |
| `emotion_raw`, `emotion_4class` | |
| `val`, `act`, `dom` | số thực, giữ nguyên giá trị trung bình trong ngoặc |
| `n_cat_raters`, `n_dim_raters` | |
| `start`, `end`, `duration_label` | giây |
| `duration_wav` | đọc từ header wav |
| `wav_relpath` | đường dẫn tương đối so với `IEMOCAP_ROOT` |
| `has_alignment` | có đủ `.wdseg`, `.syseg`, `.phseg` hay không |
| `split` | điền ở bước 4 |

**Kiểm tra bắt buộc.** Nếu không đạt thì dừng và báo cáo; không tự sửa số liệu cho khớp.
1. Số dòng nhãn và số file wav: in cả hai, cùng danh sách câu có nhãn mà không có wav và ngược lại.
2. Số câu có `emotion_4class` khác trống **= 5.531**, theo quy ước trong Ma et al. (2023). Nếu lệch, in phân bố `emotion_raw` và dừng.
3. Có đúng 10 `speaker_id`, mỗi speaker chỉ thuộc 1 session.
4. Mọi `act` nằm trong [1, 5].
5. Toàn bộ wav dùng tới đều 16 kHz, mono.
6. `|duration_wav − duration_label|`: in phân bố, và liệt kê các câu lệch quá 0,1 s.

**In ra** (để ghi vào DATA_CARD): số câu theo `emotion_4class` × session, số câu theo `speaker_id`, tỉ lệ câu có `act` đúng bằng 3,0.

---

## 3. Bước 4: chia tập

| Split | Gồm | Ghi chú |
|---|---|---|
| `test` | Session 5 | Niêm phong (xem dưới) |
| `val` | 15% số `dialog_id` của **mỗi** session 1–4, chọn ngẫu nhiên với seed 2026 | Chỉ dùng để chọn seed cho CB và E2E |
| `train` | Phần còn lại của session 1–4 | Fit ngưỡng, chạy mọi kiểm tra K, P |

- Chia theo `dialog_id`: mọi câu của một hội thoại nằm trong cùng một split.
- Kiểm tra: không `dialog_id` nào nằm ở 2 split; không câu nào của Session 5 nằm ngoài `test`.

**Niêm phong test.** Được trích đặc trưng và sinh token cho Session 5. **Không** được tính metric nào trên test (UA, recall, confusion, phân bố dự đoán) trước khi chạy so sánh 3 hệ thống ở Tuần 8-9. Mọi hàm đánh giá nhận tham số `split`; nếu `split == "test"` mà không có cờ `--final-comparison`, hàm phải raise lỗi.

---

## 4. Bước 5: forced alignment (chỉ kiểm tra, chưa dùng)

1. Đếm số câu 4 lớp có `has_alignment = True`.
2. **Xác định đơn vị khung:** với 50 câu ngẫu nhiên trong train, so `EFrm` cuối cùng trong `.phseg` với `duration_wav`, và in tỉ số `EFrm_cuối / duration_wav`. Nếu tỉ số ổn định quanh một hằng số (ví dụ 100, tức 10 ms mỗi khung), ghi hằng số đó vào DATA_CARD. Không giả định trước.
3. Viết hàm đọc (`read_syseg`, `read_wdseg`, `read_phseg`) trả về DataFrame `start_s, end_s, label`, có loại các segment im lặng. Cần kiểm tra trên file thật các nhãn im lặng dùng trong từng loại file, ví dụ `SIL` trong `.phseg`, và in danh sách nhãn không phải từ hoặc âm tiết xuất hiện nhiều nhất.

Các hàm này sẽ dùng cho P1: tốc độ âm tiết thật từ `.syseg`, khoảng lặng thật từ `.phseg`. Chúng tốt hơn cách đếm âm tiết từ transcript dùng cho MELD.

---

## 5. Bước 6: chạy pipeline trên IEMOCAP

1. Viết adapter để IEMOCAP đi qua đúng các stage A–F như MELD: input là `metadata.csv`, chỉ giữ câu có `emotion_4class`. Không sửa logic trích đặc trưng; chỉ thêm phần đọc dữ liệu.
2. Trích đặc trưng cho cả 3 split. Lưu vào `data/iemocap/features/` (đã gitignore).
3. `fit_thresholds()` chỉ trên `split == "train"`. Ghi file ngưỡng với `dataset: IEMOCAP`, `split: train`, `n_samples`, `fitted_at`. Không dùng val hay test để fit.
4. Sinh token và chạy `infer()` cho train và val. Được in phân bố token và phân bố dự đoán trên **train**. Với test: chỉ sinh token, không in gì.
5. Ghi `prereg_commit` (hash của commit chứa entry đăng ký trước) vào config của lần chạy.

---

## 6. Ghi chép

**`data/DATA_CARD.md`**, mục IEMOCAP:
- Nguồn: bản phát hành chính thức của USC SAIL, ngày tải. Ghi rõ không phân phối lại.
- Bảng số câu từ mục 2.
- Đơn vị khung của forced alignment.
- Số câu bị loại và lý do.

**`docs/decisions.md`**, entry mới (ngắn):
- Cách chia val: 15% số hội thoại mỗi session, seed 2026.
- Ngưỡng fit trên train, không gồm val.
- Session 5 niêm phong như trên.
- Ghi chú: [P1-RATE] trên IEMOCAP dùng `.syseg` thay cho đếm âm tiết từ transcript, cùng ngưỡng 0,30.

---

## Đầu ra cần báo lại

1. Kết quả 6 kiểm tra của mục 2.
2. Bảng số câu theo lớp × session.
3. Đơn vị khung của forced alignment.
4. Ngưỡng median IEMOCAP (4 giá trị) và phân bố token trên train.
