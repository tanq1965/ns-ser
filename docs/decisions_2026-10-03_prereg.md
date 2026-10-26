## 2026-10-03 — Đăng ký trước tham số proxy validation và D6; giả định về pipeline; thuật ngữ KG

**Trạng thái:** CHỐT.

- Commit entry này trước khi chạy K1–K5 và P3.
- Ghi commit hash vào trường `prereg_commit` trong config của mọi run K, P1–P5 và của lần so sánh 3 hệ thống. Hash là bằng chứng đăng ký trước.
- Không sửa entry này sau khi có số liệu. Mọi thay đổi ghi thành entry mới, kèm lý do.

Xác nhận các giả định ở mục "Giả định về pipeline" khi có thể; nếu kiểm tra K1–K5 cho kết quả khác suy đoán, ghi entry mới.

**Những gì đã biết trước khi chốt** (ghi ra để người đọc đánh giá được tính độc lập):

- Kết quả NS-SER rule-threshold trên MELD test (báo cáo Tuần 2-3, ngưỡng fit 2026-09-28): UA ≈ 26,3%, WA ≈ 38,8%, kèm confusion matrix. Không giá trị nào dưới đây được chọn dựa trên các số này.
- Ước lượng nửa độ rộng CI cho [Z]: dùng số mẫu theo lớp và `Dialogue_ID` của MELD test. Chỉ dùng nhãn, không dùng dự đoán (`z_halfwidth_check.py`).
- Metadata MELD train (chỉ nhãn, transcript và mốc thời gian; chưa dùng đặc trưng âm học):
  - Phân bố `Speaker`.
  - V(speaker, emotion) = 0,055 và V(giới tính, emotion) = 0,067 trên 6 nhân vật chính.
  - Thời lượng utterance: trung vị 2,49 s.
  - Tốc độ từ theo transcript: trung vị 2,57 từ/s.
- Mô tả pipeline trong báo cáo Tuần 2-3.
- Chưa có: số liệu K1–K5, P1–P5; baseline CB và end-to-end (E2E). Chưa xem liên hệ token–speaker.

### Tóm tắt

| Mục | Giá trị chốt | Dùng ở |
|---|---|---|
| [X] | Cramér's V (hiệu chỉnh chệch) ≥ 0,30; có quy tắc chấp nhận nếu kích hoạt | P3 |
| [Y] | Tỉ lệ lật tối đa khi đổi gain ±3 dB: F0 5%, RATE 5%, PAUSE 10%, ENERGY 20% | P2 |
| [Z] | Cận trên 95% CI của UA(CB) − UA(NS-SER) ≤ 6 điểm %; kèm điều kiện diễn giải và điều kiện giữ ≥ 50% phần UA vượt ngẫu nhiên | So sánh 3 hệ thống |
| [CB-INPUT] | (a) 4 token nhị phân; huấn luyện có trọng số lớp, 5 seed | CB (Tuần 6-7) |
| [CLASS-MAP] | IEMOCAP: gộp excited vào happy. MELD: joy/anger/sadness/neutral → 4 lớp, bỏ 3 lớp còn lại | P4, P5, D6 |
| [AROUSAL-GT] | Có dùng (chỉ IEMOCAP). Chính: Cliff's δ, kèm ngưỡng độ lớn 0,147. Phụ: > 3 cao, < 3 thấp, = 3 loại | P4(b), D6 Nhóm 3 |
| [P1-RATE] | Spearman ρ(speaking_rate, số âm tiết theo transcript / thời lượng) ≥ 0,30 trên MELD train | P1 |
| Thuật ngữ | "Knowledge Graph (KG)" theo định nghĩa bao hàm của Hogan et al. (2021); nêu rõ KG hiện tại tương đương bảng quyết định 16 dòng | Báo cáo, slide |

---

### Giả định về pipeline

Các kiểm tra K1–K5 chạy trên MELD train trước P3. Chúng chỉ xác minh pipeline đang làm gì, không chạm tới nhãn emotion hay speaker.

| Mã | Câu hỏi | Suy đoán | Căn cứ | Kiểm tra | Quy tắc kết luận |
|---|---|---|---|---|---|
| K1 | Pipeline có chuẩn hoá âm lượng không? | Không | Stage B liệt kê: mp4 → wav, đọc bằng soundfile, ép mono, resample bằng librosa. Không bước nào chuẩn hoá biên độ. Chưa rõ tham số lệnh chuyển mp4 → wav. | (1) grep code: `normaliz`, `loudnorm`, `pyloudnorm`, `np.max(np.abs`. (2) Tính peak và RMS toàn file (dB) cho mọi wav train. | Peak-normalized nếu ≥ 95% file có peak cách giá trị phổ biến nhất ≤ 0,1 dB. Loudness-normalized nếu độ lệch chuẩn RMS toàn file < 1 dB. Ngoài hai trường hợp đó: không chuẩn hoá. |
| K2 | `voiced_segment_count` lấy từ đâu? | Số đoạn tiếng nói liền mạch giữa các khoảng lặng của mặt nạ RMS. Không phải đoạn hữu thanh của pyin, cũng không phải âm tiết. | Trung vị 0,74 đoạn/s × 2,49 s ≈ 1,85 đoạn mỗi câu, trong khi transcript cho ≈ 2,57 từ/s. Vậy mỗi đoạn dài ≈ 3,5 từ. Đoạn hữu thanh của pyin bị cắt ở mỗi phụ âm vô thanh, nên sẽ cho nhiều đoạn trong mỗi từ. | (1) grep code. (2) Spearman ρ(speaking_rate, (num_pauses + 1)/duration_sec). | ρ ≥ 0,9 → RATE là đại lượng tần suất khoảng ngắt, dùng chung mặt nạ RMS với PAUSE. |
| K3 | Vì sao train có 8.244 mẫu, trong khi CSV gốc sau ánh xạ có 8.245? | 1 clip không đọc hoặc không chuyển được. Báo cáo quy toàn bộ phần thiếu cho việc bỏ 3 lớp, nên mẫu này chưa được giải thích. Test khớp CSV (2.211). | Đếm từ CSV MELD gốc | Hiệu tập `audio_id` giữa CSV đã ánh xạ và file đặc trưng | Ghi ID và lý do vào `data/DATA_CARD.md`. Ảnh hưởng tới median: không đáng kể. |
| K4 | `energy_mean` có tính cả khung lặng không? | Có (cách tính đơn giản nhất; báo cáo không nói chỉ tính trên khung có tiếng) | Stage C chỉ ghi "energy_mean, energy_std" | grep code; Spearman ρ(energy_mean, pause_ratio) báo cáo trong P3 | Mô tả, không có ngưỡng |
| K5 | Utterance không có khung hữu thanh nào thì `f0_mean` xử lý ra sao? | Chưa rõ | Báo cáo không đề cập | Đếm NaN hoặc giá trị thay thế của `f0_mean` trên train | Ghi số lượng và cách xử lý vào DATA_CARD |

**Hệ quả nếu K2 và K4 đúng như suy đoán:** 2 trong 3 phiếu của AROUSAL (ENERGY, RATE) dùng chung mặt nạ RMS với PAUSE. Lưới AROUSAL × PAUSE khi đó không gồm hai trục độc lập, và RATE_FAST gần nghĩa với "nhiều khoảng ngắt / câu ngắn" hơn là "nói nhanh". P3 kiểm tra trực tiếp điều này; [P1-RATE] kiểm tra RATE có đo tốc độ nói không. Không đổi định nghĩa đặc trưng trước khi có kết quả trên train.

### [X] Ngưỡng mở lại quyết định chuẩn hoá theo người nói (P3)

- **Giá trị:** 0,30.
- **Đại lượng:** Cramér's V có hiệu chỉnh chệch (Bergsma, 2013), tính trên bảng chéo token × nhóm.
- **Dữ liệu:** MELD train, token sinh từ ngưỡng đã freeze (2026-09-28). Chỉ dùng 6 nhân vật chính: Chandler, Joey, Monica, Phoebe, Rachel, Ross. Nhóm này có 6.810/8.245 utterance 4 lớp (82,6%); người nói thứ 7 chỉ có 40 utterance. Tập này chọn theo số mẫu, trước khi xem bất kỳ liên hệ nào.
- **Giới tính (gán tay):** nam là Chandler, Joey, Ross; nữ là Monica, Phoebe, Rachel.
- **Điều kiện kích hoạt** (so trên ước lượng điểm): V(token, speaker) của bất kỳ dimension nào ≥ 0,30, hoặc V(F0 token, giới tính) ≥ 0,30.
- **Lý do chọn 0,30:** token là nhị phân nên bảng chéo có 2 hàng; khi đó V trùng với chỉ số w của Cohen. Theo quy ước của Cohen, w = 0,30 là mức liên hệ trung bình (Cohen, 1988; 1992).
- **Lý do giới hạn ở 6 nhân vật:** với 249 speaker, V chưa hiệu chỉnh vẫn ≈ 0,17 dù không có liên hệ thật (kỳ vọng V² ≈ df/n ≈ 248/8.245). Với 6 speaker, hiệu chỉnh gần như không làm đổi giá trị. Vẫn giữ hiệu chỉnh để định nghĩa không phụ thuộc số nhóm.
- **Vì sao liên hệ qua cảm xúc không đáng kể:** trên 6 nhân vật này, V(speaker, emotion) = 0,055 và V(giới tính, emotion) = 0,067. Liên hệ token–speaker truyền qua đường "nhân vật → cảm xúc → token" vì thế không thể tiến gần 0,30. P3 vẫn báo cáo thêm V tính riêng trên NEUTRAL, chỉ làm phân tích độ nhạy, không dùng để kích hoạt.
- **Quy tắc chấp nhận khi kích hoạt** (quyết định trên MELD train):
  1. Chia train thành 5 fold theo `Dialogue_ID` (seed 2026).
  2. So sánh hai phương án:
     - (i) ngưỡng median toàn cục, như hiện tại;
     - (ii) ngưỡng median riêng cho từng người trong 6 nhân vật chính, áp cho các dimension đã vượt ngưỡng (nếu chỉ F0 × giới tính vượt thì chuẩn hoá F0). Người nói khác dùng ngưỡng toàn cục.
     Ngưỡng của cả hai phương án fit trên fold huấn luyện.
  3. Thước đo: UA của C16 (ánh xạ tối ưu UA trên 16 ô, theo P5) trên fold kiểm định.
  4. Chọn (ii) nếu UA cao hơn (i) ở ít nhất 4/5 fold; ngược lại giữ (i). Báo cáo chênh lệch trung bình.
  5. Nếu chọn (ii): token v2 thay token v1, chạy lại P2–P5 trên v2; trên test báo cáo cả v1 và v2. Demo với người nói lạ dùng ngưỡng toàn cục.
- **IEMOCAP:** chạy lại với cùng ngưỡng và cùng quy tắc. Speaker là 10 diễn viên, giới tính lấy từ metadata.

### [Y] Độ bền của token khi đổi gain (P2)

| Dimension | Tỉ lệ lật tối đa | Lý do |
|---|---|---|
| F0 | 5% | Cao độ không phụ thuộc mức thu âm; pyin dò chu kỳ |
| RATE | 5% | Tốc độ nói không phụ thuộc mức thu âm. Nếu K2 xác nhận RATE dựa trên mặt nạ RMS, RATE có thể không đạt mức này; đó là một phát hiện, không phải lý do để nới ngưỡng. |
| PAUSE | 10% | Khoảng lặng phát hiện bằng ngưỡng RMS tuyệt đối, nên bị gain tác động trực tiếp hơn |
| ENERGY | 20% | RMS tỉ lệ thuận với gain, nên mọi mẫu nằm trong ±3 dB quanh ngưỡng đều lật. Tỉ lệ lật vì thế đo phần token được quyết định bởi chênh lệch nhỏ hơn biến động mức thu âm hợp lý. Nếu log-năng lượng xấp xỉ phân phối chuẩn, mức 20% tương đương độ lệch chuẩn năng lượng giữa các utterance ≳ 5,7 dB. |

- **Định nghĩa:** tỉ lệ lật là phần trăm mẫu MELD train có token đổi khi nhân tín hiệu với 10^(±3/20) (×1,413 và ×0,708), giữ ngưỡng đã freeze. Giá trị bằng ngưỡng xếp về phía HIGH/FAST/LONG, như pipeline hiện tại. Tính riêng +3 dB và −3 dB; tiêu chí áp cho giá trị lớn hơn.
- **Tiền điều kiện K1:** nếu pipeline có chuẩn hoá âm lượng, phép thử gain cho ENERGY ghi N/A kèm lý do, và ENERGY được hiểu là mức năng lượng tương đối.
- **Phần mô tả, không có ngưỡng:** thêm nhiễu và bootstrap khoảng tin cậy của ngưỡng (P2 trong D6) chỉ báo cáo. Hai phép này không có thang nhiễu tự nhiên để đặt ngưỡng trước.

### [Z] Biên không-kém-hơn

**Quy tắc quyết định.** Các đại lượng tính trên tập test của bộ dữ liệu chính; mọi CI 95% bằng bootstrap theo cụm `Dialogue_ID`.

1. **Điều kiện diễn giải:** cận dưới CI của UA(CB) và của UA(NS-SER) đều > 25%. 25% là UA của mọi bộ phân loại không dùng input (UA = 1/K, không phụ thuộc phân bố lớp).
2. **Biên tuyệt đối:** cận trên CI của ΔUA = UA(CB) − UA(NS-SER) ≤ 6 điểm %.
3. **Giữ phần lớn hiệu quả:** (UA_NS − 25) ≥ 0,5 · (UA_CB − 25), trên ước lượng điểm. Tự thoả mãn khi UA_NS ≥ UA_CB.

| Trạng thái | Điều kiện |
|---|---|
| ĐẠT | (1), (2) và (3) đều thoả |
| KHÔNG ĐẠT | (1) thoả, nhưng (2) hoặc (3) không thoả |
| KHÔNG KẾT LUẬN | (1) không thoả. Khi một hệ thống không hơn ngẫu nhiên, nói nó "không kém hơn" là vô nghĩa. |

- **Với E2E:** không đặt tiêu chí. Báo cáo ΔUA(E2E − NS-SER) kèm CI và phép phân rã UA(E2E) − UA(NS) = [E2E − C16] + [C16 − C4] + [C4 − infer()].
- **Lý do so với CB:** với [CB-INPUT] = (a), CB và NS-SER đọc cùng 4 token, nên ΔUA đo đúng phần accuracy mất đi do cấu trúc rule/KG.
- **Bộ dữ liệu chính:** IEMOCAP (test Session 5), nếu đã có quyền truy cập và pipeline chạy xong trên IEMOCAP trước khi bắt đầu thực nghiệm đầy đủ Tuần 8-9 (26/10/2026). Nếu không, dùng MELD (split test chính thức). Bộ còn lại báo cáo phụ với cùng quy tắc. Ghi lựa chọn vào `docs/decisions.md` trước khi chạy so sánh.
- **Biến thiên huấn luyện:** CB và E2E huấn luyện với 5 seed. Chọn seed theo UA trên tập kiểm định: MELD dev (897 mẫu); với IEMOCAP, 15% hội thoại tách từ Session 1–4. Không chọn theo test. Báo cáo thêm trung bình và độ lệch chuẩn UA test qua 5 seed. NS-SER không có seed vì là tất định.

**Cách chọn giá trị 6: ước lượng nửa độ rộng CI từ số mẫu từng lớp của MELD test**

Mỗi utterance có hiệu D = 1[CB đúng] − 1[NS-SER đúng], nhận giá trị −1, 0 hoặc 1. Vì UA là trung bình K recall:

```
SE(ΔUA) = (1/K) · sqrt( Σ_k Var(D) · deff_k / n_k )
deff_k  = 1 + (m~_k − 1) · ρ        (design effect, Kish 1965)
h       = 1,96 · SE(ΔUA)
```

- **Var(D):** không vượt tỉ lệ hai hệ thống bất đồng. Giá trị lập kế hoạch là 0,5, ứng với hai hệ thống độc lập có recall 50%. Đây là giả định thận trọng, vì CB và NS-SER đọc cùng token nên thường bất đồng ít hơn.
- **m~_k = Σm²/Σm:** m là số utterance lớp k trong từng hội thoại. Kish dùng cỡ cụm trung bình; trung bình có trọng số theo cỡ cụm lớn hơn, nên cho ước lượng thận trọng hơn.
- **ρ:** tương quan nội cụm (ICC) của D giữa các utterance cùng hội thoại. Chưa đo được, nên xét một khoảng giá trị.

Dữ liệu (MELD test, 4 lớp, 2.211 utterance, 278 hội thoại):

| Lớp | n_k | Số hội thoại | m~_k | Phần đóng góp vào Var(ΔUA) khi ρ = 0 |
|---|---|---|---|---|
| ANGER | 345 | 137 | 4,36 | 26% |
| HAPPY | 402 | 165 | 3,74 | 23% |
| NEUTRAL | 1.256 | 259 | 6,87 | 7% |
| SAD | 208 | 97 | 3,40 | 44% |

Nửa độ rộng h (điểm %):

| ρ | h (Var(D) = 0,5) | h (Var(D) = 1, chặn trên lý thuyết) |
|---|---|---|
| 0 | 3,6 | 5,1 |
| 0,05 | 3,9 | 5,5 |
| 0,10 | 4,1 | 5,9 |
| 0,20 | 4,6 | 6,5 |

Hệ quả cho Z (Var(D) = 0,5; ρ từ 0 đến 0,10):

| Z | ΔUA quan sát tối đa để đạt | P(đạt) khi Δ thật = 0 | P(đạt) khi Δ thật = 2 |
|---|---|---|---|
| 5 | 0,9–1,4 | 0,66–0,77 | 0,29–0,37 |
| 6 | 1,9–2,4 | 0,81–0,90 | 0,47–0,58 |

Công thức: P(đạt | Δ) = Φ((Z − Δ)/SE − 1,96).

- **Quy tắc chọn:** Z là số nguyên nhỏ nhất sao cho một NS-SER ngang CB đạt (2) với xác suất ≥ 80% khi ρ ≤ 0,10. Kết quả: Z = 6.
- **Mốc so sánh thực chất cho điều kiện (3):** biên không-kém-hơn thường được đặt để giữ lại một phần hiệu quả của đối chứng. Ví dụ, FDA (2016) ghi nhận việc chọn biên bằng 50% hiệu quả của đối chứng đã thành thông lệ trong thử nghiệm tim mạch. Tương tự ở đây: "hiệu quả" là phần UA vượt mức ngẫu nhiên. Theo các giả định lập kế hoạch, (1) và (2) cùng thoả đã kéo theo NS-SER giữ ≥ 50–61% phần đó. Điều kiện (3) ghi rõ mức 50% để kết luận không phụ thuộc vào h thực tế.
- **Giới hạn cần nêu trong báo cáo:**
  - SER chưa có biên không-kém-hơn chuẩn. Z = 6 phản ánh độ phân giải của tập test, kết hợp với mốc giữ 50%.
  - Ước lượng h bỏ qua tương quan giữa recall các lớp trong cùng hội thoại.
  - Tiêu chí được nêu trước và diễn giải qua khoảng tin cậy (Piaggio et al., 2012).

### [CB-INPUT] = (a) token nhị phân

- CB nhận đúng 4 token nhị phân mà NS-SER dùng (cùng phiên bản token, v1 hoặc v2 theo [X]). Không dùng confidence, không dùng đặc trưng liên tục. Contract của `concept_bottleneck_predict` giữ nguyên.
- **Huấn luyện:**
  - Mô hình biểu diễn được mọi ánh xạ trên 16 ô, ví dụ MLP nhỏ, hoặc one-hot 16 ô + softmax.
  - Cross-entropy với trọng số lớp tỉ lệ nghịch với tần suất trên train.
  - 5 seed, chọn seed theo [Z].
- **Lý do:** với trọng số lớp này, quyết định tối ưu ở mỗi ô là lớp có P(ô | lớp) lớn nhất, cùng tiêu chí với C16. CB khi đó là phiên bản học được của C16, tức hệ thống mạnh nhất có thể dựng trên cùng 4 token. Nếu CB tối ưu WA, UA của nó bị kéo xuống và [Z] dễ đạt một cách giả tạo.

### [CLASS-MAP]

**MELD:** joy → HAPPY, anger → ANGER, sadness → SAD, neutral → NEUTRAL; bỏ surprise, fear, disgust (17,5% utterance train). Số utterance sau ánh xạ theo CSV gốc:

| Split | Số utterance | Ghi chú |
|---|---|---|
| train | 8.245 | Pipeline: 8.244, xem K3 |
| dev | 897 | |
| test | 2.211 | ANGER 345, HAPPY 402, NEUTRAL 1.256, SAD 208; 278 hội thoại |

**IEMOCAP:** neutral, happy + excited → HAPPY, angry, sad. Theo quy ước phổ biến, tổng 5.531 utterance (Ma et al., 2023). Test là Session 5 theo D6, nên không so trực tiếp với số báo cáo theo leave-one-session-out.

**Giới hạn:** hệ thống hoạt động theo giả định thế giới đóng 4 lớp. Mọi con số chỉ áp cho tập con 4 lớp.

### [AROUSAL-GT]

- **Có dùng, chỉ với IEMOCAP.** MELD không có nhãn activation, nên chỉ dùng proxy theo lớp như D6 Nhóm 3, và chỉ để tham khảo.
- **Chỉ số chính:** Cliff's δ giữa activation của nhóm utterance được NS-SER gán HIGH_AROUSAL và nhóm được gán LOW_AROUSAL (Cliff, 1993).
  - Công thức: δ = P(A_H > A_L) − P(A_H < A_L).
  - 95% CI bằng bootstrap theo cụm hội thoại.
  - Được tuyên bố "node AROUSAL bám theo activation" chỉ khi cận dưới CI > 0 và δ̂ ≥ 0,147, tức vượt mức "không đáng kể" theo Romano et al. (2006). Báo cáo kèm mức độ lớn theo cùng thang.
- **Chỉ số phụ:** nhị phân hoá activation (> 3 cao, < 3 thấp, = 3 loại). Báo cáo accuracy của node AROUSAL và tỉ lệ mẫu bị loại. Việc loại các mẫu = 3 khiến accuracy thiên lệch lên, vì vậy đây chỉ là chỉ số phụ.
- Nhãn activation chỉ dùng để đánh giá, không làm target.

### [P1-RATE] RATE có đo tốc độ nói không

- **Tiêu chí:** Spearman ρ(speaking_rate, số âm tiết / duration_sec) ≥ 0,30 trên MELD train. Số âm tiết đếm từ cột `Utterance`. Mẫu số dùng cùng thời lượng với pipeline (tính cả khoảng lặng), cho cùng định nghĩa với đặc trưng.
- **Lý do:** 0,30 là mức tương quan trung bình theo quy ước của Cohen cho r (Cohen, 1992).
- **Thời điểm:** chạy cùng đợt với P3, vì K2 nghi RATE đang đo tần suất khoảng ngắt.
- **Nếu không đạt:** đánh dấu RATE "không đạt L1" trong báo cáo. Định nghĩa đặc trưng thay thế quyết định ở entry riêng, fit trên train, sau đó chạy lại P2–P5.

### Thuật ngữ: Knowledge Graph

- Báo cáo và slide dùng "Knowledge Graph (KG)", khớp với tên đề tài đã đăng ký.
- **Định nghĩa** (ghi một lần ở chương thiết kế): theo định nghĩa bao hàm của Hogan et al. (2021), KG là đồ thị dữ liệu dùng để tích luỹ và truyền đạt tri thức. Node là thực thể quan tâm, cạnh là quan hệ giữa chúng. Đồ thị có thể được bổ sung ontology và/hoặc rule.
- **Mô tả cụ thể cho NS-SER:** KG nhỏ dạng fact–rule.
  - Node concept: 8 acoustic, 2 arousal, 4 emotion.
  - Node rule: 6.
  - Cạnh: premise → rule → conclusion.
- **Nêu rõ trong báo cáo:**
  - Với rule set hiện tại, KG tương đương một bảng quyết định 16 dòng, và chuỗi suy luận dài 2 bước (concept → arousal → emotion).
  - Đóng góp của Giai đoạn 1 là biểu diễn tri thức tách khỏi engine, trace sinh từ đường đi trên đồ thị, và khung đánh giá. Không phải độ sâu suy luận.
  - Engine forward chaining không giới hạn số bước; Giai đoạn 2 mở rộng thêm concept trung gian.
- **Không tuyên bố:** dùng RDF/OWL hay một entailment regime chuẩn; KG quy mô lớn.

### Phản biện đã xem xét

| Câu hỏi phản biện | Xử lý |
|---|---|
| Ngưỡng 0,30 tuỳ ý; kích hoạt xong thì quyết định thế nào? | Giữ 0,30 (quy ước Cohen). Thêm quy tắc chấp nhận bằng CV trên train để không còn quyết định tuỳ ý sau khi thấy số. |
| Chọn 6 nhân vật là lọc dữ liệu cho có lợi? | Giữ. Tiêu chí chỉ dựa trên số mẫu và chốt trước khi xem liên hệ; khoảng cách 1.039 với 40 mẫu là rõ ràng. |
| V(token, speaker) có thể do nhân vật hay giận hơn chứ không phải nhiễu đo lường? | Giữ. V(speaker, emotion) = 0,055 nên đường truyền qua cảm xúc không đáng kể. Thêm V trong NEUTRAL làm phân tích độ nhạy. |
| ENERGY lật 20% là quá dễ dãi? | Giữ. Ghi rõ cách hiểu: phần token nằm trong dải biến động mức thu âm, và tương đương độ lệch chuẩn năng lượng ≳ 5,7 dB. |
| Chỉ đăng ký ngưỡng cho gain mà không cho nhiễu là chọn lọc? | Điều chỉnh. Ghi rõ phép thử nhiễu và bootstrap chỉ mô tả, kèm lý do. |
| Z chọn theo cỡ mẫu nên "chấp nhận được" là theo tiện lợi? | Điều chỉnh. Thêm điều kiện (3) giữ ≥ 50% phần UA vượt ngẫu nhiên, theo thông lệ chọn biên trong FDA (2016). |
| CI bootstrap bỏ qua biến thiên giữa các lần huấn luyện baseline? | Điều chỉnh. CB và E2E chạy 5 seed, chọn theo dev, báo cáo độ lệch. |
| Hai dataset thì chọn cái nào có lợi? | Điều chỉnh. Quy tắc chọn bộ dữ liệu chính được chốt trước Tuần 8-9. |
| CB nhị phân là đối chứng yếu? | Giữ. Đây là hệ mạnh nhất trên cùng token (C16 là trần UA). CB dùng input giàu hơn trả lời một câu hỏi khác, đã có phân rã với E2E lo phần đó. |
| Bỏ 17,5% dữ liệu và gộp excited vào happy? | Giữ (quy ước benchmark). Ghi giới hạn thế giới đóng 4 lớp. |
| Chỉ cần δ > 0 thì không bác bỏ được? | Điều chỉnh. Thêm ngưỡng độ lớn 0,147 (Romano et al., 2006). |
| KG chỉ là bảng tra; "multi-step" chỉ 2 bước? | Điều chỉnh cách tuyên bố. Nêu rõ tương đương bảng 16 dòng và chuỗi 2 bước; đóng góp nằm ở biểu diễn tách rời, trace và khung đánh giá. |
| RATE có thật sự là tốc độ nói? | Điều chỉnh. Thêm K2, K4 và [P1-RATE] chạy cùng P3. |
| Đã thấy số test trước khi đăng ký thì còn gọi là đăng ký trước? | Giữ. Đã công khai những gì đã biết; các đại lượng dùng để quyết định (ΔUA với CB, P2–P5, K) chưa được quan sát. |

### Tài liệu tham khảo

- Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42(3), 323–328. https://doi.org/10.1016/j.jkss.2012.10.002
- Cliff, N. (1993). Dominance statistics: Ordinal analyses to answer ordinal questions. *Psychological Bulletin*, 114(3), 494–509. https://doi.org/10.1037/0033-2909.114.3.494
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum. https://doi.org/10.4324/9780203771587
- Cohen, J. (1992). A power primer. *Psychological Bulletin*, 112(1), 155–159. https://doi.org/10.1037/0033-2909.112.1.155 (Table 1: w = 0,30 và r = 0,30 là mức trung bình)
- Hogan, A., Blomqvist, E., Cochez, M., et al. (2021). Knowledge Graphs. *ACM Computing Surveys*, 54(4), Article 71. https://doi.org/10.1145/3447772 (arXiv:2003.02320, mục 1 và 3)
- Kish, L. (1965). *Survey Sampling*. Wiley. https://archive.org/details/surveysampling00kish
- Ma, Z., Wu, W., Zheng, Z., Guo, Y., Chen, Q., Zhang, S., & Chen, X. (2023). Leveraging Speech PTM, Text LLM, and Emotional TTS for Speech Emotion Recognition. arXiv:2309.10294. https://arxiv.org/abs/2309.10294 (mục 3.1.1)
- Piaggio, G., Elbourne, D. R., Pocock, S. J., Evans, S. J., & Altman, D. G., for the CONSORT Group (2012). Reporting of noninferiority and equivalence randomized trials: Extension of the CONSORT 2010 statement. *JAMA*, 308(24), 2594–2604. https://doi.org/10.1001/jama.2012.87802
- Poria, S., Hazarika, D., Majumder, N., et al. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. *ACL 2019*. https://aclanthology.org/P19-1050/
- Romano, J., Kromrey, J. D., Coraggio, J., & Skowronek, J. (2006). Appropriate statistics for ordinal level data: Should we really be using t-test and Cohen's d for evaluating group differences on the NSSE and other surveys? *Annual Meeting of the Florida Association of Institutional Research*. https://www.researchgate.net/publication/237544991
- U.S. Food and Drug Administration (2016). *Non-Inferiority Clinical Trials to Establish Effectiveness: Guidance for Industry*. https://www.fda.gov/media/78504/download
