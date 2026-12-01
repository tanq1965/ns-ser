# Oracle Experiment — Error Source Analysis cho NS-SER

**Chạy:** 2026-12-01 · **Script:** `scripts/run_iemocap_oracle_experiment.py` · **Kết quả đầy đủ:** `experiments/runs/iemocap_oracle_experiment_2026_12_01/metrics.json` (+ `per_sample_predictions.jsonl`)

> **Lưu ý phương pháp luận (đọc trước khi dùng số liệu này):** Session 5 (test) đã được dùng ở các thực nghiệm trước (`run_iemocap_ssl_affect_experiment.py`, `run_iemocap_ssl_hybrid_experiment.py`). Toàn bộ phân tích dưới đây là **post-hoc/exploratory diagnostic** trên chính test đã dùng, **không phải đánh giá generalization độc lập**. Ground-truth V/A là nhãn annotator (rate tay, thang 1-5, `EmoEvaluation/*.txt`), không phải trạng thái cảm xúc "tuyệt đối đúng". Concept Ceiling chỉ là giới hạn thực nghiệm hậu nghiệm trên tập mẫu đang phân tích, không phải giới hạn trên tuyệt đối của SER. Không rule/threshold nào bị chỉnh sửa dựa trên kết quả Oracle.

## 1. Thiết lập

- **Sample:** train n=4289 (Session 1-4), test n=1240 (Session 5) — 2 sample bị loại do lệch nhãn giữa `processed_clean` và `training_data.csv` hiện tại (đã biết từ trước, xem `docs/ontology_design.md` mục 7).
- **Threshold discretize:** cố định = median trên **train, nhãn V/A thật** (arousal=3.0, valence=3.0) — dùng chung cho **mọi** Oracle config, không fit lại trên test hay trên giá trị đã oracle-hoá.
- **3 representation:** hand-crafted (14 feature), SSL (HuBERT-base 768-dim), hybrid (valence=SSL, arousal=hand-crafted — kiến trúc đã chọn trên dev Session 4 ở thực nghiệm trước).
- **Xác nhận từ code (không giả định):** `knowledge/v3_affect_3level/ontology.yaml` và `v3_affect_binary/ontology.yaml` đều có `acoustic_concepts: []` — symbolic layer **chỉ** nhận 2 token AROUSAL+VALENCE, không dùng F0/ENERGY/RATE/PAUSE. Rule set là bảng tra tất định, phủ đầy đủ mọi tổ hợp (3-level: 6 rule/6 tổ hợp, binary: 4 rule/4 tổ hợp).

## 2. Bảng 1 — Oracle Experiment

| Representation | Scheme | Config | Acc | UA | Macro-F1 | Δ Acc |
|---|---|---|---|---|---|---|
| Hand-crafted | 3-level | O0 (Baseline) | 0.3137 | 0.2556 | 0.1298 | — |
| Hand-crafted | 3-level | O1 (Valence Oracle) | 0.7290 | 0.7121 | 0.7185 | **+0.4153** |
| Hand-crafted | 3-level | O2 (Arousal Oracle) | 0.3113 | 0.2525 | 0.1237 | −0.0024 |
| SSL | 3-level | O0 | 0.3782 | 0.3344 | 0.3218 | — |
| SSL | 3-level | O1 | 0.7048 | 0.6769 | 0.6779 | **+0.3266** |
| SSL | 3-level | O2 | 0.3798 | 0.3427 | 0.3228 | +0.0016 |
| Hybrid | 3-level | O0 | 0.3855 | 0.3476 | 0.3393 | — |
| Hybrid | 3-level | O1 | 0.7290 | 0.7121 | 0.7185 | **+0.3435** |
| Hybrid | 3-level | O2 | 0.3798 | 0.3427 | 0.3228 | −0.0056 |
| **Shared** | 3-level | **O3 (Full Oracle)** | **0.7081** | 0.6922 | 0.6775 | vs hc +0.3944 / ssl +0.3298 / hybrid +0.3226 |
| Hand-crafted | binary | O0 | 0.4210 | 0.4826 | 0.4187 | — |
| Hand-crafted | binary | O1 | 0.5976 | 0.6430 | 0.6131 | **+0.1766** |
| Hand-crafted | binary | O2 | 0.4065 | 0.4598 | 0.4043 | −0.0145 |
| SSL | binary | O0 | 0.4403 | 0.4547 | 0.4358 | — |
| SSL | binary | O1 | 0.5782 | 0.6036 | 0.5783 | **+0.1379** |
| SSL | binary | O2 | 0.4548 | 0.4731 | 0.4334 | +0.0145 |
| Hybrid | binary | O0 | 0.4435 | 0.4717 | 0.4472 | — |
| Hybrid | binary | O1 | 0.5976 | 0.6430 | 0.6131 | **+0.1540** |
| Hybrid | binary | O2 | 0.4548 | 0.4731 | 0.4334 | +0.0113 |
| **Shared** | binary | **O3** | **0.6290** | 0.6524 | 0.6045 | vs hc +0.2081 / ssl +0.1887 / hybrid +0.1855 |

**Phát hiện chính:** Valence Oracle (O1) áp đảo hoàn toàn Arousal Oracle (O2) ở **cả 2 scheme**, và áp đảo gần như tuyệt đối ở 3-level — Arousal Oracle ở 3-level cho Δacc ≈ 0 (thậm chí âm nhẹ với hand-crafted/hybrid). Ở binary, Arousal Oracle vẫn có tác động dương nhỏ (+1.1% đến +1.5%) nhưng vẫn nhỏ hơn Valence Oracle 10-12 lần.

## 3. Bảng 2 — Concept Representation Analysis

| Scheme | Hybrid Acc | Full Oracle Acc | Concept Ceiling | Oracle Gain | Rule-to-Ceiling Gap |
|---|---|---|---|---|---|
| Binary | 0.4435 | 0.6290 | 0.6290 | +0.1855 | **0.0000** |
| 3-level | 0.3855 | 0.7081 | 0.7081 | +0.3226 | **0.0000** |

**Rule-to-Ceiling Gap = 0 ở cả 2 scheme — đã verify thủ công, không phải bug:** đối chiếu trực tiếp conclusion của từng rule với majority-emotion thật trên chính test set cho từng tổ hợp (AROUSAL, VALENCE), khớp tuyệt đối 4/4 (binary) và 6/6 (3-level). Diễn giải theo đúng khung mục 7.2 của spec: **"Ceiling cao nhưng Full Oracle thấp"** không xảy ra ở đây — ngược lại, rule base hiện tại đã khai thác **tối đa** thông tin có trong 2 concept AROUSAL/VALENCE, không còn room cải thiện nào ở tầng rule/reasoning. Toàn bộ phần "Full Oracle vẫn chỉ đạt 63-71%, không đạt 100%" là do **concept representation quá thô** (chỉ 4-6 tổ hợp cho 4 lớp cảm xúc), không phải do luật tồi hay engine suy luận kém.

## 4. Reasoning instrumentation (mục 6.3)

Đo thực nghiệm (không chỉ suy luận lý thuyết), trên **mọi** config/representation/scheme:

```
rule_coverage = 1.0   fallback_rate = 0.0   conflict_rate = 0.0
mean_rules_fired = 1.0   mean_trace_length = 1.0
```

Đây là **hệ quả tất định của thiết kế ontology** (`acoustic_concepts: []`, rule set exhaustive-partition) — không phải bằng chứng "symbolic reasoning hoạt động tốt" theo nghĩa thống kê. Không có conflict, không có fallback nào để phân tích thêm trong cấu hình hiện tại.

## 5. Concept prediction metrics (mục 6.2)

| Representation / Scheme | Valence concept Acc | Arousal concept Acc | Valence lỗi gần ngưỡng | Arousal lỗi gần ngưỡng |
|---|---|---|---|---|
| hand-crafted / 3-level | 0.4403 | 0.6734 | 92.9% | 87.7% |
| hand-crafted / binary | 0.5887 | 0.6734 | 48.0% | 87.7% |
| SSL / 3-level | 0.4839 | 0.6613 | 85.9% | 84.3% |
| SSL / binary | 0.6347 | 0.6613 | 51.2% | 84.3% |
| hybrid / 3-level | 0.4839 | 0.6734 | 85.9% | 87.7% |
| hybrid / binary | 0.6347 | 0.6734 | 51.2% | 87.7% |

("lỗi gần ngưỡng" = trong số sample bị sai concept, % có giá trị thật nằm trong ±0.5 điểm quanh 1 ngưỡng cắt — band chọn tuỳ ý, ghi rõ để tái lập.)

**Diễn giải quan trọng:** Valence concept accuracy (44-63%) thấp hơn rõ rệt Arousal (66-67%) ở mọi representation — khớp trực tiếp với Bảng 1 (vì sao Valence Oracle tác động mạnh hơn). Đồng thời, **84-93% lỗi là lỗi biên** (gần ngưỡng cắt) — không phải model đoán sai hướng hoàn toàn, mà giá trị dự đoán nằm sát ranh giới discretize. Scheme 3-level có 2 ngưỡng cắt (2.0 và 4.0) nên tỷ lệ "gần 1 trong 2 ngưỡng" cao hơn binary (chỉ 1 ngưỡng) một cách cơ học — đây là 1 phần giải thích vì sao 3-level tổn thất nặng hơn: không chỉ vì Valence quan trọng hơn, mà vì 3-level nhân đôi số ranh giới có thể gây lỗi biên.

## 6. Concept Collision Analysis (mục 7)

Phân phối emotion trong mỗi tổ hợp (Full Oracle, ground-truth concept) — xem đầy đủ trong `metrics.json → collision_analysis`. Tóm tắt: **100% sample nằm trong tổ hợp có ≥2 nhãn emotion khác nhau** ở cả 2 scheme — với chỉ 4-6 tổ hợp khả dĩ cho 4 lớp cảm xúc, điều này gần như chắc chắn xảy ra và **không phải thống kê hữu ích độc lập** — số có ý nghĩa hơn là **Concept Ceiling** (Bảng 2): 62.9% (binary) / 70.8% (3-level) là **giới hạn trên thực nghiệm tuyệt đối** cho bất kỳ classifier tất định nào (rule-based hay learned) chỉ nhận đúng 2 token AROUSAL/VALENCE làm input, trên chính test set này.

Ví dụ tổ hợp rõ nhất minh hoạ collision (binary, AROUSAL_HIGH × VALENCE_NEGATIVE, n=337): `{NEUTRAL: 67, ANGER: 155, SAD: 99, HAPPY: 16}` — ANGER chỉ chiếm 46% (dominant yếu), nghĩa là **dù dự đoán V/A hoàn hảo**, một classifier tất định trên 2 token này vẫn sai ít nhất 54% các case rơi vào đúng tổ hợp này.

## 7. McNemar + Holm correction (mục 6.4)

18 so sánh (3 representation × 2 scheme × 3 cặp O0-vs-{O1,O2,O3}), Holm-corrected trên toàn bộ 18:

- **O0 vs O1 (Valence Oracle):** có ý nghĩa thống kê mạnh ở **mọi** representation × scheme (p_holm < 0.0001).
- **O0 vs O3 (Full Oracle):** có ý nghĩa thống kê mạnh ở **mọi** representation × scheme (p_holm < 0.0001).
- **O0 vs O2 (Arousal Oracle):** **không** có ý nghĩa thống kê ở bất kỳ representation × scheme nào (p_holm ≥ 0.86 trong mọi trường hợp) — khớp hoàn toàn với Bảng 1.

(Dùng exact binomial khi số discordant pair <25, chi-square hiệu chỉnh continuity khi ≥25 — chi tiết từng test trong `metrics.json → mcnemar`.)

## 8. Error Source Analysis (mục 9) — representation = hybrid

| Error Category | Count | % | Mẫu số |
|---|---|---|---|
| Baseline errors (3-level) | 762 | — | 1240 test |
| → sửa được bởi Valence Oracle | 494 | 64.8% | / 762 baseline errors |
| → sửa được bởi Arousal Oracle | 5 | 0.7% | / 762 |
| → sửa được bởi Full Oracle | 476 | 62.5% | / 762 |
| → còn sai sau Full Oracle | 286 | 37.5% | / 762 |
| Đúng bị Oracle làm sai (Full) | 76 | 15.9% | / 478 baseline correct |
| Baseline errors (binary) | 690 | — | 1240 test |
| → sửa được bởi Valence Oracle | 247 | 35.8% | / 690 |
| → sửa được bởi Arousal Oracle | 127 | 18.4% | / 690 |
| → sửa được bởi Full Oracle | 378 | 54.8% | / 690 |
| → còn sai sau Full Oracle | 312 | 45.2% | / 690 |
| Đúng bị Oracle làm sai (Full) | 148 | 26.9% | / 550 baseline correct |

**Lưu ý không cộng dồn:** fixed_by_valence (494) + fixed_by_arousal (5) ≠ fixed_by_full (476) ở 3-level — 2 dimension tương tác phi tuyến qua discretize+rule, đúng cảnh báo trong spec mục 9.2. Đáng chú ý: **"Đúng bị Oracle làm sai"** không phải 0 — 76-148 sample baseline đang đúng (có thể đúng "nhờ may" từ 1 trong 2 lỗi V/A bù trừ nhau) bị Full Oracle sửa thành sai. Đây là bằng chứng rằng model hiện tại đôi khi đúng kết quả nhờ 2 sai số bù trừ ngẫu nhiên, không phải vì hiểu đúng — một giới hạn thực sự của cách đánh giá chỉ bằng accuracy.

Case study chi tiết (sample ID, trace, concept trước/sau) lưu đầy đủ trong `metrics.json → case_studies_hybrid`.

## 9. Trả lời câu hỏi nghiên cứu (mục 13)

1. **Neural Perception có phải điểm nghẽn quan trọng?** Có, nhưng **chỉ ở Valence** — Arousal prediction hiện tại đã gần như không giới hạn hiệu năng (Oracle hoá Arousal không cải thiện gì đáng kể). Valence prediction là nút nghẽn perception rõ ràng nhất.
2. **Valence hay Arousal ảnh hưởng nhiều hơn?** **Valence, áp đảo** — gấp 10-60 lần tác động của Arousal tuỳ scheme, có ý nghĩa thống kê mạnh (Arousal thì không).
3. **Full Oracle cải thiện bao nhiêu?** +32-39 điểm % (3-level), +18-21 điểm % (binary) so với 3 representation hiện tại.
4. **Concept Representation hiện tại có đủ thông tin?** **Không** — Concept Ceiling chỉ 62.9%/70.8%, tức dù Valence/Arousal được đoán hoàn hảo, vẫn có giới hạn cứng không vượt qua được chỉ với 2 token AROUSAL/VALENCE.
5. **Binary hay 3-level có tiềm năng tốt hơn với ground-truth concept?** 3-level có Ceiling cao hơn (70.8% vs 62.9%) — tách VALENCE_NEUTRAL ra giúp phân biệt tốt hơn **khi** Valence được đoán đúng, nhưng 3-level cũng nhạy hơn với lỗi biên (2 ngưỡng cắt) nên performance thực tế (predicted) lại **thấp hơn** binary ở baseline.
6. **Hiệu năng thấp liên quan đến đâu?** Hoàn toàn liên quan đến (a) Neural Perception (Valence) và (b) Concept Representation (ceiling thấp). **Không** liên quan đến discretization-boundary-gây-conflict, rule coverage, conflict, hay fallback — các cơ chế này đã được đo thực nghiệm = hoàn hảo/không kích hoạt (mục 4).
7. **Tập luật còn cách Ceiling bao xa?** **0.** Rule base hiện tại đã đạt chính xác Empirical Concept Ceiling ở cả 2 scheme — không còn gì để cải thiện ở tầng rule với concept space hiện tại.
8. **Giữ Hybrid làm ứng viên chính?** Hybrid vẫn là representation tốt nhất trong 3 (Bảng 1), nhưng bản thân sự khác biệt giữa 3 representation (baseline O0: 31-44% acc) **nhỏ hơn nhiều** so với khoảng cách tới Concept Ceiling (63-71%) hoặc tới Full Oracle. Cải thiện thêm representation V/A sẽ có lợi suất giảm dần nếu không giải quyết đồng thời Concept Representation.
9. **Ưu tiên ĐATN?** Theo đúng bằng chứng, thứ tự ưu tiên hợp lý:
   - **(1) Cải thiện Neural Perception cho Valence cụ thể** (không phải Arousal) — lợi suất cao nhất, đã chứng minh bằng Oracle.
   - **(2) Bổ sung/thiết kế lại Concept Representation** — ceiling 63-71% là giới hạn cứng, cần nhiều hơn 2 token AROUSAL/VALENCE để vượt qua (vd thêm Dominance, hoặc concept khác ngoài circumplex 2D).
   - **Không cần** đầu tư thêm vào Symbolic Reasoning Engine/conflict resolution/fallback — đã tối ưu tuyệt đối với concept space hiện tại, không có "nợ kỹ thuật" nào ở đây.
   - Cải thiện Ontology/Rule Base **chỉ có giá trị nếu đi kèm concept mới** — với 2 token hiện tại, rule base đã chạm ceiling, sửa rule không giúp được gì thêm.
10. **Giả định nào được/chưa được hỗ trợ?**
    - **Được hỗ trợ mạnh:** "neuro-symbolic cần cả 2 tầng tốt" — tầng symbolic đã hoàn hảo cho concept space hiện có, nút nghẽn nằm ở tầng neural (Valence) và tầng ontology/concept design (độ phân giải concept).
    - **Chưa được hỗ trợ:** giả định ban đầu (ontology_design.md) rằng Arousal là trục quan trọng, Valence là bổ sung yếu — Oracle experiment cho thấy **ngược lại** hoàn toàn đối với khả năng phân biệt 4 lớp cảm xúc cuối.
    - **Cần kiểm chứng tiếp:** liệu thêm Dominance hoặc concept khác (không chỉ V/A) có nâng được ceiling, hay cần representation liên tục hơn (không discretize) ở tầng cuối.

## 10. Phạm vi không thực hiện (có lý do)

Mục 8 (Learned Oracle Concept Classifier, C1/C2/C3) **không thực hiện** trong lượt này — spec tự đánh dấu đây là thí nghiệm bổ sung, ưu tiên thấp hơn Oracle + Collision. Lý do cụ thể: Rule-to-Ceiling Gap = 0 đã cho thấy rule-based hiện tại **đạt chính xác** giới hạn tối đa có thể từ concept space — nên so sánh "learned classifier vs rule-based trên cùng concept" (C2 vs C3) khó có thể cho thêm insight mới (cả 2 đều bị chặn bởi cùng ceiling). Thí nghiệm C1 vs C2 (mất thông tin do discretization) vẫn có giá trị riêng nếu muốn làm tiếp, nhưng cần train+validate đúng chuẩn (dev split, không leak test) — để ngỏ cho ĐATN nếu nhóm muốn định lượng chính xác "mất bao nhiêu thông tin do discretize" tách biệt khỏi "concept 2D có đủ hay không".

## 11. Reproducibility

```
git commit: 7efc1a1cde9170d144e040a94e2a26096d3e8849 (branch feat/ssl-speech-representation)
random_state=42 (train_affect_regressor, train_ssl_affect_regressor)
Dataset: data/IEMOCAP/processed_clean (hand-crafted) + processed_clean_ssl (SSL embedding)
Split: Session 1-4 = train (n=4289), Session 5 = test (n=1240)
KG: knowledge/v3_affect_3level, knowledge/v3_affect_binary (không sửa)
Command: python scripts/run_iemocap_oracle_experiment.py
```
