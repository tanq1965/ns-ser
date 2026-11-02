# NS-SER

Neuro-symbolic Speech Emotion Recognition (SER): trích xuất đặc trưng âm học
(F0/energy/rate/pause) → rời rạc hóa thành concept token bằng ngưỡng (threshold)
→ suy luận biểu tượng (forward-chaining) trên knowledge graph (`knowledge/ontology.yaml`
+ `knowledge/rules/*.yaml`) → dự đoán 4 lớp cảm xúc (ANGER / HAPPY / SAD / NEUTRAL).

Chi tiết thiết kế: xem `docs/module_interfaces.md`, `docs/speech_to_concept_prototype.md`,
`data/DATA_CARD.md`.

Quyết định thiết kế theo thời gian (nguồn dữ liệu, bộ chính, niêm phong test...): xem `docs/decisions.md`.

## 1. Cài đặt môi trường

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Yêu cầu Python 3.10+ (do dùng `librosa`/`scikit-learn` bản mới).

## 2. Chuẩn bị dữ liệu

Audio gốc và feature đã trích **không commit vào git** (license IEMOCAP/MELD không
cho phép phân phối lại — xem `data/DATA_CARD.md`). Bạn cần tự tải và đặt vào đúng
cấu trúc:

```
data/
  IEMOCAP/
    training_data.csv        # metadata: sample_id, audio_path, emotion, speaker_id, split...
    audio_files/              # wav gốc
    processed/                 # sinh ra ở bước 3, không cần tạo tay
```

IEMOCAP yêu cầu ký license với USC SAIL (không tự do tải). MELD được dùng làm
dataset dự phòng khi chưa có access IEMOCAP (xem `notebooks/meld_improved_pipeline.ipynb`
cho pipeline chạy trên MELD).

## 3. Trích xuất đặc trưng (chạy 1 lần)

```bash
python scripts/extract_iemocap_features.py
```

Đọc `data/IEMOCAP/training_data.csv` + `audio_files/`, ghi đặc trưng ra
`data/IEMOCAP/processed/{train,test}_features.jsonl` để các bước sau dùng lại
(không phải trích lại mỗi lần chạy pipeline).

## 4. Chạy pipeline + đánh giá

```bash
python scripts/run_iemocap_baseline.py
```

Fit ngưỡng concept trên train (median), chạy suy luận symbolic trên tập test,
so sánh với baseline majority-class, và ghi kết quả vào
`experiments/runs/iemocap_smoke_run_<ngày>/metrics.json`.

Lưu ý: ngưỡng threshold **không dùng chung giữa các dataset** — nếu đổi sang
MELD hoặc dataset khác phải fit lại từ đầu trên train split tương ứng
(xem `experiments/configs/perception_thresholds*.yaml` cho các config đã fit sẵn).

## 5. Chạy test

```bash
pytest
```

`pytest.ini` đã set `pythonpath = src` nên không cần set `PYTHONPATH` tay.

## Trạng thái hiện tại

Pipeline symbolic hiện thắng majority-class baseline về macro-F1 nhưng vẫn
**thua về accuracy thô**, trên cả MELD và IEMOCAP — xem các run trong
`experiments/runs/` để so sánh. Nguyên nhân nghi ngờ: rule set còn yếu
(`R_HAPPY` trong ontology được đánh dấu là heuristic chưa có cơ sở literature,
chỉ 2 chiều âm học nuôi arousal/pause). Đây là vấn đề trọng tâm chưa giải quyết
của project.
