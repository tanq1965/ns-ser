# Speech-to-Concept Prototype & Initial Concept Classifier Experiment

> **Project:** Neuro-Symbolic Speech Emotion Recognition (NS-SER)\
> **Phase:** Giai đoạn 1 -- Speech-to-Concept prototype\
> **Status:** Initial experiment / preliminary result\
> **Dataset:** IEMOCAP (primary candidate), MELD as backup

## 1. Mục tiêu

Prototype này hiện thực hóa tầng đầu tiên của pipeline NS-SER:

``` text
Audio
  ↓
Acoustic Feature Extraction
  ├── F0 / Pitch
  ├── Energy
  ├── Speaking Rate
  └── Pause
  ↓
Concept Discretization / Concept Classifier
  ├── F0_HIGH / F0_LOW
  ├── ENERGY_HIGH / ENERGY_LOW
  ├── RATE_FAST / RATE_SLOW
  └── PAUSE_LONG / PAUSE_SHORT
  ↓
Discrete Acoustic Concepts
```

Theo scope Giai đoạn 1, Speech-to-Concept chỉ giới hạn ở **4 nhóm
concept âm học: F0, ENERGY, RATE và PAUSE**. Đây là tầng perception,
chưa bao gồm Knowledge Graph hoặc rule-based reasoning.
fileciteturn2file0

Mục tiêu của thực nghiệm đầu là kiểm tra xem audio có thể được chuyển
thành các concept âm học rời rạc một cách ổn định hay không, trước khi
đưa concept vào tầng symbolic reasoning.

------------------------------------------------------------------------

## 2. Input

Mỗi sample đầu vào là một câu nói đơn kênh (mono), ngắn, có emotion
label từ dataset.

### Input format

``` text
audio/
├── sample_001.wav
├── sample_002.wav
└── ...
```

Mỗi audio sample có:

  Field          Description
  -------------- ---------------------------
  `audio_path`   Đường dẫn tới file audio
  `emotion`      Emotion label của dataset
  `speaker_id`   Speaker ID nếu có
  `sample_id`    ID của utterance

Prototype chỉ sử dụng **audio** để trích xuất concept; không sử dụng
text, facial expression hoặc modality khác. Scope này phù hợp với thiết
kế Giai đoạn 1 của NS-SER. fileciteturn2file0

------------------------------------------------------------------------

## 3. Acoustic Features

### 3.1 F0 / Pitch

F0 (fundamental frequency) biểu diễn tần số cơ bản của giọng nói, thường
liên quan tới pitch.

Feature có thể được tổng hợp từ frame-level F0 thành một hoặc nhiều
statistic:

``` text
f0_mean
f0_median
f0_std
```

Sau đó discretize thành concept:

``` text
F0_HIGH
F0_LOW
```

> **Lưu ý:** Ngưỡng HIGH/LOW phải được xác định trước bằng một phương
> pháp có thể giải thích được, ví dụ threshold dựa trên training set.
> Không nên chọn threshold sau khi nhìn vào test-set result.

------------------------------------------------------------------------

### 3.2 Energy

Energy biểu diễn mức năng lượng/cường độ của tín hiệu speech.

Ví dụ statistic:

``` text
energy_mean
energy_median
energy_std
```

Discretization:

``` text
ENERGY_HIGH
ENERGY_LOW
```

------------------------------------------------------------------------

### 3.3 Speaking Rate

Speaking rate mô tả tốc độ nói.

Tùy cách triển khai, có thể biểu diễn bằng:

``` text
speech_duration
estimated syllable/word rate
voiced segment rate
```

Sau đó chuyển thành:

``` text
RATE_FAST
RATE_SLOW
```

Cần ghi rõ cách định nghĩa speaking rate trong implementation để kết quả
có thể reproduce.

------------------------------------------------------------------------

### 3.4 Pause

Pause biểu diễn khoảng ngắt trong speech.

Có thể trích xuất:

``` text
number_of_pauses
total_pause_duration
mean_pause_duration
max_pause_duration
```

Sau đó discretize thành:

``` text
PAUSE_LONG
PAUSE_SHORT
```

------------------------------------------------------------------------

## 4. Concept Representation

Output trung gian của Speech-to-Concept có dạng:

``` json
{
  "sample_id": "sample_001",
  "F0": "F0_HIGH",
  "ENERGY": "ENERGY_HIGH",
  "RATE": "RATE_FAST",
  "PAUSE": "PAUSE_SHORT"
}
```

Hoặc dạng vector:

``` text
[F0_HIGH, ENERGY_HIGH, RATE_FAST, PAUSE_SHORT]
```

Đây là representation mà tầng KG + rule engine sẽ sử dụng ở các bước
sau.

Pipeline tổng thể được định nghĩa trong deliverables là:

``` text
Audio
  ↓
F0 / Energy / Speaking Rate / Pause
  ↓
Discrete Concepts
  ↓
Knowledge Graph + Forward Chaining
  ↓
Intermediate Concept
  ↓
Emotion
```

fileciteturn2file0

------------------------------------------------------------------------

# 5. Concept Classifier

## 5.1 Mục tiêu

Initial experiment kiểm tra khả năng dự đoán các concept âm học từ
audio.

Một cách triển khai baseline là:

``` text
Audio
  ↓
Acoustic Feature Extraction
  ↓
Feature Vector
  ↓
Concept Classifier
  ↓
Concept Token
```

Ví dụ:

``` text
[F0_mean, F0_std, energy_mean, rate, pause_duration, ...]
                         ↓
                  Concept Classifier
                         ↓
       F0_HIGH / ENERGY_HIGH / RATE_FAST / PAUSE_LONG
```

### 5.2 Classification task

Có thể triển khai mỗi concept như một binary classification task:

``` text
F0:
    F0_HIGH vs F0_LOW

Energy:
    ENERGY_HIGH vs ENERGY_LOW

Rate:
    RATE_FAST vs RATE_SLOW

Pause:
    PAUSE_LONG vs PAUSE_SHORT
```

Hoặc một classifier multi-output:

``` text
Audio features
       ↓
   Shared model
       ├── F0 head
       ├── Energy head
       ├── Rate head
       └── Pause head
```

Trong prototype ban đầu, nên ưu tiên thiết kế đơn giản để kiểm tra
pipeline trước khi tăng độ phức tạp.

------------------------------------------------------------------------

# 6. Concept Labels / Proxy Ground Truth

Một vấn đề quan trọng là IEMOCAP cung cấp **emotion labels**, không trực
tiếp cung cấp ground-truth cho các concept như:

``` text
F0_HIGH
ENERGY_HIGH
RATE_FAST
PAUSE_LONG
```

Vì vậy, concept classifier cần một cách tạo label/proxy label.

Một hướng phù hợp với prototype:

``` text
Training split
    ↓
Extract acoustic feature
    ↓
Calculate threshold
    ↓
Feature value
    ↓
Discretize
    ↓
Concept label
```

Ví dụ:

``` text
F0 >= threshold_F0
        → F0_HIGH

F0 < threshold_F0
        → F0_LOW
```

Tương tự cho Energy, Rate và Pause.

### Important

Threshold phải được tính **chỉ trên training split**.

Không được:

``` text
train + validation + test
          ↓
     calculate threshold
```

vì điều này gây data leakage.

Thay vào đó:

``` text
TRAIN
  ↓
calculate thresholds
  ↓
freeze thresholds
  ↓
VALID / TEST
  ↓
apply thresholds
```

Concept accuracy sau đó phản ánh khả năng reproduce một discretization
rule đã được xác định từ training data.

------------------------------------------------------------------------

# 7. Setup

## 7.1 Environment

Khuyến nghị:

``` text
Python >= 3.10
```

Tạo environment:

``` bash
python -m venv .venv
```

Windows:

``` bash
.venv\Scripts\activate
```

Linux/macOS:

``` bash
source .venv/bin/activate
```

------------------------------------------------------------------------

## 7.2 Dependencies

Prototype có thể bắt đầu với:

``` bash
pip install numpy pandas scipy scikit-learn librosa soundfile matplotlib seaborn
```

Nếu sử dụng Parselmouth cho pitch:

``` bash
pip install praat-parselmouth
```

Các thư viện chính:

  Library               Purpose
  --------------------- ---------------------------------------------
  `librosa`             Audio loading + acoustic feature extraction
  `praat-parselmouth`   F0 / speech analysis nếu cần
  `numpy`               Numerical processing
  `pandas`              Dataset / feature table
  `scikit-learn`        Concept classifier + metrics
  `matplotlib`          Visualization
  `soundfile`           Audio I/O

------------------------------------------------------------------------

# 8. Suggested Project Structure

``` text
speech_to_concept/
│
├── data/
│   ├── raw/
│   │   └── IEMOCAP/
│   ├── metadata/
│   └── processed/
│
├── src/
│   ├── audio_loader.py
│   ├── feature_extraction.py
│   ├── concept_labeling.py
│   ├── concept_classifier.py
│   └── evaluation.py
│
├── experiments/
│   └── exp_001_concept_classifier/
│
├── visualizations/
│
├── requirements.txt
└── README.md
```

------------------------------------------------------------------------

# 9. Experimental Pipeline

## Step 1 --- Load metadata

``` text
IEMOCAP metadata
      ↓
sample_id
speaker_id
emotion
audio_path
```

## Step 2 --- Extract acoustic features

``` text
audio
 ↓
F0
energy
speaking rate
pause
 ↓
feature vector
```

## Step 3 --- Create concept labels

``` text
feature vector
 ↓
training-set thresholds
 ↓
concept labels
```

## Step 4 --- Split dataset

Recommended:

``` text
TRAIN
VALIDATION
TEST
```

Speaker leakage cần được tránh. Nếu có thể, split theo speaker/session
thay vì random utterance để test set không chứa cùng speaker với
training set.

## Step 5 --- Train concept classifier

Ví dụ với một classifier nhẹ:

``` text
features → Logistic Regression / Random Forest / MLP → concept
```

Mục tiêu của experiment đầu là kiểm tra feasibility của
Speech-to-Concept, không phải tối ưu model.

## Step 6 --- Evaluate

Tính:

``` text
Accuracy
Precision
Recall
F1
Confusion Matrix
```

cho từng concept.

------------------------------------------------------------------------

# 10. Expected Output

Sau khi chạy prototype, expected output gồm:

### 10.1 Feature table

``` text
sample_id | f0_mean | energy_mean | rate | pause | emotion
----------------------------------------------------------------
001       | ...     | ...         | ...  | ...   | angry
002       | ...     | ...         | ...  | ...   | happy
...
```

### 10.2 Concept table

``` text
sample_id | F0        | ENERGY       | RATE      | PAUSE
-----------------------------------------------------------
001       | F0_HIGH   | ENERGY_HIGH  | RATE_FAST | PAUSE_SHORT
002       | F0_LOW    | ENERGY_LOW   | RATE_SLOW | PAUSE_LONG
```

### 10.3 Prediction result

``` text
sample_id | true_F0   | pred_F0   | true_RATE | pred_RATE
-----------------------------------------------------------
001       | F0_HIGH   | F0_HIGH   | RATE_FAST | RATE_FAST
002       | F0_LOW    | F0_HIGH   | RATE_SLOW | RATE_SLOW
```

### 10.4 Metrics

Expected report format:

``` text
Concept          Accuracy    Precision    Recall    F1
---------------------------------------------------------
F0               [result]    [result]     [result] [result]
Energy           [result]    [result]     [result] [result]
Rate             [result]    [result]     [result] [result]
Pause            [result]    [result]     [result] [result]
---------------------------------------------------------
Macro Avg        [result]    [result]     [result] [result]
```

> Các ô `[result]` phải được thay bằng kết quả chạy thực tế. Không
> hard-code số liệu khi chưa chạy experiment.

------------------------------------------------------------------------

# 11. Visualization

## 11.1 Feature Distribution

Vẽ distribution của acoustic features:

``` text
F0
Energy
Speaking Rate
Pause Duration
```

Mục đích:

-   kiểm tra feature distribution;
-   xem có outlier hay không;
-   kiểm tra threshold có hợp lý;
-   phát hiện feature extraction failure.

Ví dụ:

``` text
F0 distribution
       │
       │        ███
       │      ███████
       │   ███████████
       │████████████████
       └──────────────────
             F0
                ↑
           threshold
```

------------------------------------------------------------------------

## 11.2 Concept Distribution

Bar chart:

``` text
F0:
F0_HIGH    █████████████
F0_LOW     █████████

Energy:
ENERGY_HIGH ██████████
ENERGY_LOW  ███████████
```

Mục đích:

-   kiểm tra class imbalance;
-   phát hiện threshold tạo ra class quá lệch;
-   hỗ trợ giải thích concept classifier.

------------------------------------------------------------------------

## 11.3 Confusion Matrix

Mỗi concept có confusion matrix riêng.

Ví dụ:

``` text
                Predicted
              LOW    HIGH
Actual LOW     TN      FP
       HIGH    FN      TP
```

Confusion matrix giúp xác định classifier thường nhầm:

``` text
F0_HIGH → F0_LOW
```

hay ngược lại.

------------------------------------------------------------------------

## 11.4 Feature vs Emotion

Có thể visualization acoustic feature theo emotion để kiểm tra liệu các
concept có liên hệ với emotion hay không.

Ví dụ:

``` text
Emotion
  ↑
  │     ● ●
  │   ● ● ●
  │
  │ ● ●
  └────────────────→ F0
```

Visualization này **chỉ dùng để phân tích dữ liệu**, không nên được diễn
giải thành causal relationship.

------------------------------------------------------------------------

# 12. Initial Experiment Result

## 12.1 Quantitative Result

Điền kết quả thực tế sau khi chạy:

  Concept       Accuracy   Precision   Recall    F1
  ----------- ---------- ----------- -------- -----
  F0                 TBD         TBD      TBD   TBD
  Energy             TBD         TBD      TBD   TBD
  Rate               TBD         TBD      TBD   TBD
  Pause              TBD         TBD      TBD   TBD
  Macro Avg          TBD         TBD      TBD   TBD

### Dataset split

``` text
Dataset: IEMOCAP
Train: TBD
Validation: TBD
Test: TBD
Split strategy: TBD
Speaker-independent: TBD
```

------------------------------------------------------------------------

## 12.2 Qualitative Result

Một số sample nên được lưu lại để kiểm tra thủ công:

``` text
Sample: XXXXX

Ground-truth / proxy concepts:
    F0_HIGH
    ENERGY_HIGH
    RATE_FAST
    PAUSE_SHORT

Predicted:
    F0_HIGH
    ENERGY_HIGH
    RATE_FAST
    PAUSE_LONG

Result:
    3 / 4 concepts correct
```

Mục đích là xem classifier sai ở concept nào và sai trong trường hợp âm
thanh nào.

------------------------------------------------------------------------

# 13. Analysis

## 13.1 Concept Accuracy

Concept accuracy là metric quan trọng vì Speech-to-Concept nằm ở đầu
pipeline.

Nếu concept prediction kém:

``` text
Audio
  ↓
Wrong concept
  ↓
KG
  ↓
Wrong rule activation
  ↓
Wrong emotion
```

Do đó lỗi ở perception layer có thể lan truyền sang symbolic reasoning
layer.

Ngược lại, concept classifier tốt giúp tầng KG/rule nhận được các
symbolic facts đáng tin cậy hơn.

------------------------------------------------------------------------

## 13.2 Class Imbalance

Nếu concept distribution bị lệch mạnh:

``` text
F0_HIGH  = 80%
F0_LOW   = 20%
```

thì accuracy cao chưa chắc phản ánh classifier tốt.

Vì vậy cần xem đồng thời:

``` text
Accuracy
Macro-F1
Confusion Matrix
```

và phân bố concept.

------------------------------------------------------------------------

## 13.3 Threshold Sensitivity

Concepts hiện được tạo bằng discretization:

``` text
continuous feature
        ↓
    threshold
        ↓
discrete concept
```

Do đó kết quả phụ thuộc vào threshold.

Cần ghi lại:

``` text
threshold_F0
threshold_energy
threshold_rate
threshold_pause
```

và cách threshold được tính.

Trong Giai đoạn 1, chưa cần làm ablation sâu về threshold; mục tiêu
trước mắt là có một cách discretization rõ ràng và reproducible. Điều
này phù hợp với phạm vi hiện tại, trong đó deep ablation được để ngoài
scope. fileciteturn2file1

------------------------------------------------------------------------

## 13.4 Error Analysis

Các lỗi nên được phân loại thành:

### A. Feature extraction error

Ví dụ:

``` text
F0 = NaN
```

hoặc pitch tracker nhận nhầm noise thành pitch.

### B. Threshold / proxy-label error

Feature thực tế nằm sát threshold:

``` text
F0 = threshold ± small amount
```

→ concept có thể thay đổi chỉ vì một sai khác nhỏ.

### C. Classifier error

Feature extraction đúng nhưng classifier dự đoán concept sai.

### D. Ambiguous acoustic signal

Một utterance có thể có:

``` text
high pitch
low energy
fast rate
long pause
```

và không nhất thiết tạo thành một emotion duy nhất.

Điều này cần được giữ riêng với lỗi classifier.

------------------------------------------------------------------------

# 14. Visualization Checklist

Experiment đầu nên xuất tối thiểu:

``` text
[ ] F0 distribution
[ ] Energy distribution
[ ] Speaking-rate distribution
[ ] Pause distribution

[ ] F0 concept distribution
[ ] Energy concept distribution
[ ] Rate concept distribution
[ ] Pause concept distribution

[ ] Confusion matrix – F0
[ ] Confusion matrix – Energy
[ ] Confusion matrix – Rate
[ ] Confusion matrix – Pause

[ ] Feature vs emotion visualization
```

------------------------------------------------------------------------

# 15. Criteria for Completing the Prototype

Prototype được xem là hoàn thành khi có:

-   [ ] IEMOCAP được load thành công.
-   [ ] Audio được chuyển thành acoustic features.
-   [ ] Có 4 concept groups: F0, ENERGY, RATE, PAUSE.
-   [ ] Có quy tắc tạo concept labels/proxy labels.
-   [ ] Threshold được tính từ training data và freeze trước test.
-   [ ] Concept classifier chạy được trên validation/test set.
-   [ ] Có Accuracy/F1 cho từng concept.
-   [ ] Có confusion matrix.
-   [ ] Có visualization của feature/concept distribution.
-   [ ] Có ít nhất một phần qualitative error analysis.
-   [ ] Có thể xuất concept tokens cho một audio sample.

------------------------------------------------------------------------

# 16. Relationship with the Next NS-SER Stage

Speech-to-Concept prototype là tiền đề cho symbolic reasoning:

``` text
              CURRENT PROTOTYPE
                     │
Audio ──→ Features ──→ Concepts
                         │
                         ▼
                  NEXT STAGE
                         │
                         ▼
                   Knowledge Graph
                         │
                         ▼
                 Forward Chaining
                         │
                         ▼
                Intermediate Concept
                         │
                         ▼
                     Emotion
                         │
                         ▼
                 Reasoning Trace
```

Do đó, output của prototype cần được giữ ở dạng **discrete,
interpretable concept tokens** thay vì chỉ giữ continuous feature
vector.

Ví dụ:

``` text
F0_HIGH
ENERGY_HIGH
RATE_FAST
PAUSE_LONG
```

sẽ trở thành input facts cho rule engine ở các bước tiếp theo.

------------------------------------------------------------------------

# 17. Current Limitations

1.  IEMOCAP không cung cấp trực tiếp ground-truth cho `F0_HIGH`,
    `ENERGY_HIGH`, `RATE_FAST`, `PAUSE_LONG`; concept labels trong
    prototype cần được xây dựng bằng proxy/discretization rule.
2.  Chất lượng concept phụ thuộc vào acoustic feature extraction và
    threshold.
3.  Concept classifier hiện chỉ đánh giá tầng Speech-to-Concept, chưa
    chứng minh được symbolic reasoning cải thiện emotion recognition.
4.  Chưa thực hiện deep ablation study theo scope Giai đoạn 1.
5.  Chưa đánh giá cross-corpus/generalization.
6.  Chưa có real-time inference hoặc deployment.

Các giới hạn này phù hợp với scope Giai đoạn 1 hiện tại, trong đó hệ
thống tập trung vào một dataset chính, 4 acoustic concepts, KG nhỏ,
forward chaining đơn giản và reasoning trace dạng text.
fileciteturn2file0

------------------------------------------------------------------------

# 18. Next Step

Sau khi prototype ổn định:

``` text
1. Freeze Speech-to-Concept pipeline
             ↓
2. Export concept tokens
             ↓
3. Design small ontology
             ↓
4. Build Knowledge Graph
             ↓
5. Define IF-THEN rules
             ↓
6. Implement forward chaining
             ↓
7. Generate reasoning trace
             ↓
8. Integrate with emotion output
```

Cuối cùng, Speech-to-Concept sẽ trở thành tầng perception chung cho cả:

``` text
Concept-Based Baseline
```

và

``` text
NS-SER
```

để hai hệ thống có thể được so sánh trên cùng một concept
representation.
