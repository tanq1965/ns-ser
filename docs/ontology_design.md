## Ontology + KG + Rule set + Reasoning engine

### 1. Ontology

3 lớp, quan hệ 2 tầng (concept → arousal → emotion), giữ đúng nguyên tắc "4 concept token cố định":

```yaml
# knowledge/ontology.yaml
acoustic_concepts:
  - F0_HIGH
  - F0_LOW
  - ENERGY_HIGH
  - ENERGY_LOW
  - RATE_FAST
  - RATE_SLOW
  - PAUSE_LONG
  - PAUSE_SHORT
intermediate_concepts:
  - HIGH_AROUSAL
  - LOW_AROUSAL
emotions:
  - ANGER
  - HAPPY
  - SAD
  - NEUTRAL
```

**Quyết định: mỗi dimension chỉ 2 state (HIGH/LOW hoặc FAST/SLOW, LONG/SHORT), median split trên tập train.** Không dùng 3 mức (có NEUTRAL band) — giữ rule set nhỏ nhất có thể, đúng nguyên tắc "kích thước kiểm soát được".

**Giới hạn đã biết:** median tính trên toàn bộ tập train (gộp nhiều speaker) không đảm bảo cùng ý nghĩa giữa các speaker có tầm vực giọng khác nhau — VD 1 speaker trầm có thể gần như toàn bộ utterance rơi vào LOW dù không liên quan tới arousal thấp. IEMOCAP split theo Session (đã chốt ở D3) giảm phần nào rủi ro train/test leakage nhưng không loại bỏ hoàn toàn nguy cơ này. Không xử lý per-speaker normalization ở Phase 1 (ngoài scope) — ghi nhận là giới hạn cần nêu ở error analysis Tuần 10-11.

**Contract cho src/perception/:** mỗi dimension phải emit đúng 1 token, không 0 không 2: F0 ∈ {F0_HIGH, F0_LOW}, ENERGY ∈ {ENERGY_HIGH, ENERGY_LOW}, RATE ∈ {RATE_FAST, RATE_SLOW}, PAUSE ∈ {PAUSE_LONG, PAUSE_SHORT}. reasoning engine validate điều này và raise ValueError nếu vi phạm (xem mục 4).

**Chỉ 1 intermediate concept: AROUSAL** (không làm VALENCE riêng). Lý do: tương quan F0/energy/rate với arousal là finding được lặp lại nhiều nhất trong tài liệu vocal-affect (Scherer 2003); Valence được loại khỏi ontology ở giai đoạn này vì tín hiệu prosody đơn thuần cung cấp bằng chứng hạn chế và phụ thuộc ngữ cảnh cho suy luận valence đáng tin cậy — đây là quyết định về phạm vi (scope limitation), không phải kết luận rằng valence không thể suy luận được từ giọng nói. PAUSE dùng làm tie-break trực tiếp ở tầng emotion thay vì làm intermediate concept riêng, để không overclaim cơ sở lý thuyết cho nó.

**Cập nhật 2026-11-29 — quyết định loại VALENCE ở trên không còn áp dụng, nhưng theo hướng khác với dự kiến.** IEMOCAP gốc (`EmoEvaluation/*.txt`) có sẵn nhãn Valence/Arousal do annotator tự rate (không suy từ prosody — xem `data/DATA_CARD.md` §VAD labels), nên lý do loại trừ ban đầu ("prosody đơn thuần không đủ evidence") không còn là rào cản — VALENCE giờ được thêm vào ontology dưới dạng 1 concept **được train** (`src/perception/affect.py`, không phải rule-threshold), song song với pipeline rule cũ (`knowledge/v3_affect_3level/`, `knowledge/v3_affect_binary/`, không sửa `knowledge/ontology.yaml` gốc).

Kết quả thực nghiệm (`scripts/run_iemocap_affect_experiment.py`, IEMOCAP clean test) cho thấy 1 nhận định quan trọng khác: **regressor dự đoán Valence từ 14 acoustic feature có Pearson r=0.26 trên test (yếu) — đúng với lo ngại ban đầu của quyết định D-cũ** (prosody đơn thuần hạn chế cho valence), còn Arousal thì học tốt hơn nhiều (r=0.66). Nhưng **chính sách discretize bù lại được phần nào tín hiệu yếu**: dùng ngưỡng ngữ nghĩa cố định 3 mức (NEGATIVE/NEUTRAL/POSITIVE, ≤2/2-4/≥4) sụp đổ gần hết về NEUTRAL (prediction bị kéo về trung bình, hiếm khi vượt ngưỡng tuyệt đối) → acc=0.3151, macroF1 chỉ 0.1338. Dùng median-split (2 mức, tự thích nghi theo phân phối prediction của chính model) → acc=0.4327, thắng có ý nghĩa thống kê so với majority-class (McNemar χ²=33.93) và rule v1 F0-norm (χ²=17.96), và thống kê không khác biệt với rule v2 F0-norm tốt nhất hiện có (χ²=0.63, p>0.05) — tức là neural perception thật (có train, nhãn độc lập) đã bắt kịp rule-set đã tune kỹ nhất, dù chỉ bằng tín hiệu valence yếu.

**Lưu ý về semantics:** mỗi acoustic concept là một *discretized feature* (raw feature → median-split trên tập train → binary token), không phải nhãn có ý nghĩa độc lập. "F0_HIGH" nghĩa là "F0 cao hơn median của tập train", không phải ngưỡng sinh lý/âm học tuyệt đối — pipeline đầy đủ: `raw feature → threshold (median, fit trên train, freeze) → concept token → symbolic reasoning`.

### 2. Quyết định biểu diễn KG: **networkx, không dùng rdflib/.ttl**

Lý do: không cần OWL reasoner hay SPARQL — reasoning engine tự viết forward-chaining, rdflib chỉ thêm dependency/cú pháp Turtle không cần thiết cho KG ~14 node. `knowledge/ontology.ttl` trong D2 đổi thành `knowledge/ontology.yaml` (ở trên).

**Biểu diễn cụ thể: bipartite fact-rule graph** (giống tinh thần Rete network) — mỗi rule là 1 node riêng, không phải edge trực tiếp giữa 2 fact, vì có rule cần 3 input (threshold "≥2/3") mà edge thường (1→1) không biểu diễn được:

```
concept nodes ──premise──▶ rule node ──conclusion──▶ concept/intermediate/emotion node
```

`load_kg()` dựng graph này 1 lần từ `ontology.yaml` + `rules/*.yaml` lúc khởi động, không cần persist ra file KG riêng.

### 3. Rule set tối thiểu (6 rule, phủ đầy đủ 2×2×2 → 4 lớp)

```yaml
# knowledge/rules/arousal.yaml
- id: R_AROUSAL_HIGH
  type: threshold
  inputs: [F0_HIGH, ENERGY_HIGH, RATE_FAST]
  min_matches: 2
  conclusion: HIGH_AROUSAL
  explanation: "Khi ≥2/3 đặc trưng (F0, energy, tốc độ nói) ở mức cao, suy ra arousal cao — tương quan prosody-arousal được ghi nhận rộng rãi (Scherer, 2003)."

- id: R_AROUSAL_LOW
  type: threshold
  inputs: [F0_LOW, ENERGY_LOW, RATE_SLOW]
  min_matches: 2
  conclusion: LOW_AROUSAL
  explanation: "Khi ≥2/3 đặc trưng ở mức thấp, suy ra arousal thấp."
```

```yaml
# knowledge/rules/emotion.yaml
- id: R_ANGER
  type: all
  inputs: [HIGH_AROUSAL, PAUSE_SHORT]
  conclusion: ANGER
  explanation: "Arousal cao + ít ngắt quãng — khớp mô tả vocal cues của anger (nói dồn dập, ít pause) trong Scherer (2003)."

- id: R_HAPPY
  type: all
  inputs: [HIGH_AROUSAL, PAUSE_LONG]
  conclusion: HAPPY
  explanation: "Heuristic yếu nhất trong rule set — happy không có tương quan pause rõ ràng như anger trong tài liệu; dùng làm nhánh còn lại để rule set đầy đủ. Dự kiến là nguồn lỗi chính, cần xác nhận ở error analysis Tuần 10-11."

- id: R_SAD
  type: all
  inputs: [LOW_AROUSAL, PAUSE_LONG]
  conclusion: SAD
  explanation: "Arousal thấp + nhiều khoảng lặng — khớp mô tả vocal cues của sadness (chậm, trầm, ngắt quãng nhiều)."

- id: R_NEUTRAL
  type: all
  inputs: [LOW_AROUSAL, PAUSE_SHORT]
  conclusion: NEUTRAL
  explanation: "Arousal thấp, không ngắt quãng bất thường — dùng làm nhánh mặc định trong không gian low-arousal."
  note: "Nhánh mặc định trong không gian low-arousal, KHÔNG phải bằng chứng dương tính mạnh cho 'neutral' cụ thể — một utterance SAD nhưng ít biến thiên prosody (nói đều, ít pause) có thể bị gán nhầm NEUTRAL. Giới hạn cần theo dõi ở error analysis, tương tự R_HAPPY."
```

Rule set tạo một exhaustive partition trên state space nhị phân (AROUSAL × PAUSE = 4 tổ hợp, mỗi tổ hợp có đúng 1 rule match) — đây là tính chất của logical coverage, KHÔNG phải claim rằng 4 emotion class là mutually exclusive về mặt ground-truth/semantic (một audio thực tế có thể mang cues của nhiều cảm xúc cùng lúc).

### 4. Reasoning engine — thuật toán forward-chaining

Khớp đúng signature D2 đã chốt (`infer(concepts, kg) -> EmotionPrediction`):

```
facts = {tên các concept token trong ConceptPrediction}      # vd {F0_HIGH, ENERGY_LOW, RATE_FAST, PAUSE_SHORT}
trace = []
lặp đến khi không còn rule mới match (fixpoint, KHÔNG hardcode số bước):
    với mỗi rule chưa fire:
        nếu type="all": match khi mọi input ⊆ facts
        nếu type="threshold": match khi |inputs ∩ facts| ≥ min_matches
        nếu match: thêm conclusion vào facts, ghi TraceStep(rule.id, inputs khớp, conclusion, rule.explanation)
emotion = fact thuộc lớp Emotion trong facts   # đúng 1 với rule set này
```

**Cardinality của emotion output:** 0 fact thuộc kind=emotion → no-match (mục 5-6). Đúng 1 → trả kết quả bình thường. NHIỀU HƠN 1 (không thể xảy ra với 6 rule hiện tại vì mỗi tổ hợp AROUSAL×PAUSE chỉ map 1 rule — nhưng có thể xảy ra khi mở rộng rule set sau này) → raise RuntimeError, KHÔNG silently chọn 1 cái. Engine phải fail loud khi rule set được mở rộng theo cách tạo conflict, không âm thầm trả kết quả sai.

**Quyết định phụ:**
- `confidence` trong `ConceptToken` KHÔNG dùng để match rule ở giai đoạn này (chỉ facts nhị phân) — giữ đơn giản, có thể nâng cấp sau.
- Nếu hết fixpoint mà không có Emotion nào trong facts (không xảy ra với rule set hiện tại, nhưng cần cho robustness): `EmotionPrediction(emotion=None, trace=[TraceStep(..., conclusion="no_match")])` — evaluation module dùng chính flag này để tính rule coverage, khớp thiết kế `trace is not None` đã chốt ở D2.
- Vòng lặp fixpoint (không phải depth cố định) để dễ mở rộng khi thêm rule sau này (VD lên 6-class) mà không cần sửa engine.

Phần này đủ chi tiết để đưa cho Claude Code. Bạn đã sẵn sàng chuyển sang phần của Trí (perception + baseline neural) luôn, hay muốn mình rà lại điểm nào trong 4 mục trên trước?

### 5. Semantics của no-match

**Nguyên lý (pigeonhole):** `R_AROUSAL_HIGH`/`R_AROUSAL_LOW` dùng `min_matches=2` trên 3 input nhị phân (F0/ENERGY/RATE). Nếu cả 3 dimension đều có token — bất kể giá trị gì — tổng luôn bằng 3, nên một phía HIGH/LOW chắc chắn đạt ≥2. Do đó no-match ở tầng AROUSAL **chỉ xảy ra khi thiếu hẳn ≥1 trong 3 token F0/ENERGY/RATE**, không bao giờ do "tín hiệu lẫn lộn" khi đủ cả 3 — pipeline thực tế luôn trích đủ 4 dimension nên đây là case biên (robustness), không phải luồng suy luận thường gặp.

no-match có 2 nhánh, khác nhau về độ dài trace vì engine **append** vào trace thật thay vì thay thế (xem mục 4):

**Nhánh A — đủ 3 token arousal, thiếu PAUSE.** Arousal suy ra được (1 rule fire), nhưng không rule emotion nào match tiếp vì thiếu PAUSE_LONG/PAUSE_SHORT. Trace dài 2 bước.

```
facts = {F0_HIGH, ENERGY_HIGH, RATE_FAST}
→ R_AROUSAL_HIGH fires → HIGH_AROUSAL
→ không rule emotion nào fire (thiếu PAUSE)
→ trace = [R_AROUSAL_HIGH→HIGH_AROUSAL, none→no_match], emotion=None
```

**Nhánh B — thiếu 1 trong 3 token arousal.** Không rule arousal nào đạt `min_matches=2`, nên không có rule nào fire trong toàn bộ fixpoint. Trace dài 1 bước.

```
facts = {F0_HIGH, ENERGY_LOW, PAUSE_SHORT} # RATE token vắng mặt
→ R_AROUSAL_HIGH: chỉ khớp F0_HIGH (1/3) < 2 → không fire
→ R_AROUSAL_LOW: chỉ khớp ENERGY_LOW (1/3) < 2 → không fire
→ trace = [none→no_match], emotion=None
```

Với rule set hiện tại, MỘT KHI arousal đã suy ra được VÀ có PAUSE concept, emotion luôn suy ra được (4 tổ hợp AROUSAL×PAUSE cover đủ). Sơ đồ:

```
Acoustic concepts (đủ 4 dimension)
│
▼
Arousal inference
├─ matched (nhánh A nếu thiếu PAUSE) ──▶ có PAUSE? ─┬─ có ──▶ Emotion
│ └─ không ─▶ no-match (2-step trace)
└─ insufficient evidence (thiếu token, nhánh B) ──────────────▶ no-match (1-step trace)
```

### 6. Hành vi trace khi no-match

no-match APPEND 1 `TraceStep(rule_id="none", conclusion="no_match", ...)` vào trace đã ghi được, KHÔNG thay thế toàn bộ trace. Lý do: nếu 1 rule đã thực sự fire trước khi tắc (như nhánh A ở mục 5), xoá mất bước đó sẽ làm mất thông tin suy luận đã đi được tới đâu — ngược với mục tiêu explainability của reasoning trace.

### 7. Speech-to-concept từ pretrained speech representation — thêm 2026-12-01

Đề tài Giai đoạn 1 mục 2 yêu cầu "xây dựng hoặc kế thừa speech-to-concept module từ các mô hình speech representation có sẵn". Đường cũ (`perception/features.py`) chỉ dùng hand-crafted DSP (F0/energy/rate/pause qua `librosa`), không dùng pretrained model nào — đọc sát yêu cầu thì chưa khớp.

**Giải pháp: thêm nhánh thứ 2, chạy song song, không sửa nhánh cũ.**

```
.wav ──► perception/ssl_embeddings.py ──► perception/ssl_affect.py ──► ConceptToken (VALENCE_*/AROUSAL_*)
         (HuBERT-base, mean-pool        (regressor Valence/Arousal,          │
          last_hidden_state, 768-dim)    cùng kiến trúc affect.py)            ▼
                                                                    cùng knowledge/v3_affect_*/
                                                                    cùng reasoning.infer() với
                                                                    nhánh hand-crafted
```

- **Model:** `facebook/hubert-base-ls960` — theo khảo sát literature, nhỉnh hơn wav2vec2-base vài điểm trên IEMOCAP speaker-independent, generalize cross-dataset tốt hơn (arxiv 2111.02735).
- **Target:** Valence/Arousal thật (`iemocap_vad.py`), KHÔNG train lại 4 concept F0/ENERGY/RATE/PAUSE gốc — tái dùng đúng pattern "neural perception" đã có ở mục 1 (regressor, không phải rule-threshold), chỉ đổi input từ 14-dim AcousticFeatures sang 768-dim SSL embedding. Discretize dùng lại nguyên `discretize_3level`/`discretize_binary` của `affect.py` (re-export trong `ssl_affect.py`, không duplicate).
- **Không sửa `knowledge/ontology.yaml` gốc** — giống nguyên tắc đã áp dụng khi thêm VALENCE ở mục 1, nhánh SSL dùng chung `knowledge/v3_affect_3level/` và `knowledge/v3_affect_binary/` đã có sẵn.
- **Mục đích so sánh:** `scripts/run_iemocap_ssl_affect_experiment.py` chạy 2 regressor (hand-crafted vs SSL embedding) trên CÙNG target, CÙNG test split, đối chiếu MAE/Pearson r + acc/macroF1 + McNemar — trả lời câu hỏi "SSL embedding có cải thiện affect pipeline so với hand-crafted feature không", không phải để thay thế hand-crafted path.
- **Giới hạn đã biết:** HuBERT-base forward pass là frozen (không fine-tune) — chỉ dùng làm feature extractor, giữ đúng tinh thần "kế thừa" của yêu cầu đề tài, không phải "huấn luyện lại representation model".

**Kết quả thực nghiệm** (`scripts/run_iemocap_ssl_affect_experiment.py`, IEMOCAP clean test, n_train=4289/n_test=1240 — 2 sample bị loại vì lệch nhãn giữa `processed_clean` và `training_data.csv` hiện tại, xem ví dụ `Ses02F_script02_2_F034`): kết quả **không đồng nhất theo 1 chiều**, trái với kỳ vọng "SSL luôn tốt hơn hand-crafted":

| | Valence (Pearson r) | Arousal (Pearson r) |
|---|---|---|
| Hand-crafted (14 feature) | 0.2537 | **0.6585** |
| SSL embedding (HuBERT-base) | **0.3687** | 0.5310 |

SSL embedding cho tín hiệu Valence tốt hơn (đúng hướng literature: Valence cần nhiều hơn prosody thô, embedding ngữ nghĩa/paralinguistic nắm được phần nào tín hiệu này) nhưng lại cho tín hiệu Arousal **yếu hơn** hand-crafted — hợp lý vì Arousal tương quan trực tiếp với chính F0/energy/rate thô (Scherer, 2003), nên feature thiết kế tay sát đúng mục tiêu hơn 1 embedding tổng quát (huấn luyện ban đầu cho ASR, không phải cho affect).

Sau discretize + symbolic reasoning, SSL thắng ở cả 2 scheme:

| Scheme | Hand-crafted (acc / macroF1) | SSL (acc / macroF1) | McNemar χ² |
|---|---|---|---|
| 3-level | 0.3137 / 0.1298 | 0.3782 / 0.3218 | **24.38 (p<0.001, có ý nghĩa)** |
| binary | 0.4210 / 0.4187 | 0.4403 / 0.4358 | 1.01 (p>0.05, không khác biệt) |

Ở scheme 3-level, SSL thắng hand-crafted có ý nghĩa thống kê rõ — macroF1 gấp gần 2.5 lần (0.32 vs 0.13), dù chính Valence regressor của SSL cũng chỉ r=0.37 (yếu). Ở scheme binary, 2 nguồn không khác biệt có ý nghĩa. Kết luận: pretrained SSL representation **cải thiện được** chất lượng pipeline symbolic ở ít nhất 1 chính sách discretize, nhưng không phải "càng SSL càng tốt" một cách tuyệt đối trên mọi chỉ số — đúng tinh thần đối chiếu công bằng 2 nguồn, không phải chọn 1 làm "chính thức".

**Thử nghiệm hybrid (per-target source selection) — `scripts/run_iemocap_ssl_hybrid_experiment.py`.** Vì Valence r thắng về SSL nhưng Arousal r thắng về hand-crafted (bảng trên), có giả thuyết: dùng SSL cho Valence + hand-crafted cho Arousal có thể tốt hơn dùng 1 nguồn duy nhất cho cả 2. Để tránh test-set leakage/HARKing (không được dùng chính số liệu trên test để chọn kiến trúc rồi báo cáo lại trên cùng test), kiến trúc được chọn qua 1 dev set tách riêng từ train: Session 1-3 = train_inner, Session 4 = dev, Session 5 = test (không đụng đến cho tới bước đánh giá cuối).

Trên dev, cả 2 scheme đều đồng thuận: `valence=SSL, arousal=hand-crafted` thắng macroF1. Áp kiến trúc này lên test (đánh giá đúng 1 lần):

| Scheme | full hand-crafted | full SSL | hybrid (valence=SSL, arousal=hand-crafted) | McNemar hybrid vs full-SSL |
|---|---|---|---|---|
| 3-level | 0.3137 / 0.1298 | 0.3782 / 0.3218 | **0.3855 / 0.3393** | χ²=3.76, p≈0.053 (cận ngưỡng, chưa đạt) |
| binary | 0.4210 / 0.4187 | 0.4403 / 0.4358 | **0.4435 / 0.4472** | χ²=0.04, p≈0.84 (không khác biệt) |

Hybrid nhất quán nhích cao hơn full-SSL ở cả 2 scheme (quy trình chọn kiến trúc hợp lệ, không leak), nhưng **chưa đạt ý nghĩa thống kê** so với full-SSL — số điểm bất đồng giữa 2 cấu hình trên test quá ít (17 điểm ở 3-level, 226 ở binary) để χ² vượt ngưỡng. Kết luận trung thực: hybrid là hướng có cơ sở (khớp lý do kỹ thuật: Valence cần semantic hơn SSL nắm được, Arousal cần prosody trực tiếp hơn hand-crafted nắm được), đáng ghi nhận là lựa chọn nhất quán trên dev, nhưng KHÔNG nên khẳng định "hybrid tốt hơn full-SSL" như 1 kết luận chắc chắn — chỉ full-SSL/hybrid thắng full-hand-crafted là kết luận đủ vững (đặc biệt scheme 3-level).

### 8. Oracle Experiment — chẩn đoán nguồn gốc sai số — thêm 2026-12-01

Xem báo cáo đầy đủ: `docs/oracle_experiment_report.md` (`scripts/run_iemocap_oracle_experiment.py`). Tóm tắt 2 phát hiện cốt lõi, đảo ngược hẳn hướng ưu tiên so với giả định ban đầu ở mục 1 (ontology này từng coi Arousal là trục chính, Valence là bổ sung yếu):

1. **Sai số Valence áp đảo hoàn toàn sai số Arousal** đối với emotion classification cuối (Oracle hoá Arousal: Δacc ≈ 0, không có ý nghĩa thống kê ở mọi representation/scheme; Oracle hoá Valence: Δacc +14% đến +42%, có ý nghĩa thống kê mạnh).
2. **Rule-to-Ceiling Gap = 0** ở cả 2 scheme (verify thủ công, khớp rule-vs-majority-test 4/4 và 6/6) — rule base hiện tại đã khai thác tối đa thông tin từ 2 token AROUSAL/VALENCE. Nút nghẽn thực sự là **Concept Representation** (Empirical Concept Ceiling chỉ 62.9%/70.8%, do 1 tổ hợp AROUSAL×VALENCE chứa nhiều emotion khác nhau — vd (HIGH,NEGATIVE) binary: ANGER chỉ 46% dominant), không phải rule set hay reasoning engine.

→ Kết luận cho ĐATN: ưu tiên (1) cải thiện Neural Perception riêng cho Valence, (2) mở rộng Concept Representation (vượt ra ngoài 2D Arousal-Valence); **không** cần đầu tư thêm vào symbolic reasoning engine/conflict/fallback — các cơ chế này đã tối ưu tuyệt đối với concept space hiện tại (rule_coverage=100%, fallback=0%, conflict=0% đo thực nghiệm ở mọi config).