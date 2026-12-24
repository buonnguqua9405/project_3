# Đề xuất cải thiện H1 để tự học thứ tự request và quyết định STOP

**Mục tiêu** là tối đa hóa tỷ lệ chấp nhận SFC (AR). Câu hỏi nghiên cứu là liệu H1 có thể tìm được thứ tự phục vụ tốt hơn Small-first + STOP khi dùng cùng L1, và có thể duy trì hiệu năng khi bỏ điểm ưu tiên heuristic lúc suy luận hay không.

**Khuyến nghị** — Thứ tự request vẫn còn chỗ cải thiện, nhưng nhỏ. Với L1 cố định, phạt mạnh hơn thời gian giữ tài nguyên và đẩy request ít DC khả thi ra sau giúp tăng khoảng 0,2–0,5 điểm phần trăm AR so với Small-first + STOP (mục 3.4). Các bước tiếp theo như sau.

1. Dùng luật mới `C × holding^0,5 × (1 + 0,5 × khan hiếm)` làm prior của H1 và làm mốc cần vượt (mục 3.5).
2. Giữ λ = 1. Sửa dữ liệu học của H1 bằng cách để L1 greedy khi H1 khám phá và lấy replay trải đều 50 slot (mục 4).
3. Giảm dao động của L1 giữa các checkpoint. Mức dao động khoảng 2 điểm lớn hơn nhiều so với lợi ích đã đo của thứ tự request.
4. Chỉ làm v9 khi có bằng chứng còn thứ tự tốt hơn luật mới (mục 3.2) mà v8.1 không học được, hoặc khi đề tài yêu cầu H1 chạy không cần heuristic (mục 5).

Mục 1 phân tích v8 tại **episode 72 sau resume**, seed mô hình 1, gamma 1. V8 đã train xong 200 episode, checkpoint tốt nhất là episode 96 với AR validation 51,68%. Mục 3.4 là kết quả đo trên checkpoint này. Phép thử λ có kết quả riêng trong [H1_LAMBDA_PILOT.md](H1_LAMBDA_PILOT.md). Phần tách nguồn khám phá, prior mới và v9 là đề xuất chưa có kết quả thực nghiệm. Xem [kiến trúc hiện tại](ARCHITECTURE.md), [đặc tả Residual H1](RESIDUAL_H1.md) và [dataset v1](DATASETS.md).

## 1. H1 đang gặp vấn đề gì?

### 1.1. V3 chưa vượt V2 một cách ổn định

Ba chế độ dùng cùng checkpoint tại mỗi mốc, cùng L1 greedy và cùng 16 trace validation Cogent Hard rate 50. V1 dùng Small-first, tắt STOP. V2 dùng Small-first + STOP ngưỡng 0,20. V3 dùng H1 học được để chọn cả request và STOP.

| Episode | AR V1 | AR V2 | AR V3 | V3 − V2 (điểm %) | Trace V3 thắng |
|---|---:|---:|---:|---:|---:|
| 8 | 47,56% | 49,56% | 49,55% | −0,017 | 0/16 |
| 24 | 46,49% | 48,85% | 48,93% | +0,075 | 10/16 |
| 48 sau resume | 47,85% | 50,30% | 50,23% | −0,070 | 7/16 |
| 72 | 46,00% | 49,33% | 49,30% | −0,035 | 7/16 |

Chênh lệch được tính trước khi làm tròn. Phiên train đã chạy lại episode 41–48 từ checkpoint episode 40. Nhánh trước khi dừng đạt V3 = 50,87% ở episode 48 và được lưu riêng. Bảng dùng nhánh tiếp tục đến episode 72. Hai nhánh cùng cấu hình, cùng xuất phát từ episode 40 đã lệch nhau 0,64 điểm AR V3 ở episode 48. Vì vậy chênh lệch AR tuyệt đối dưới mức này giữa hai phiên train chưa đủ để kết luận.

Tại episode 72, V3 nhận 19.746/40.054 request, ít hơn V2 14 request. Chênh lệch trung bình theo cặp là −0,036 điểm phần trăm, sai số chuẩn 0,091. V3 vẫn vượt baseline Small-first + Load Balancing + STOP (48,93%) khoảng 0,37 điểm. Kết quả này chưa chứng minh đóng góp riêng của H1. V1 và V2 cùng giảm so với episode 48, nên cần theo dõi cả L1 và encoder dùng chung.

### 1.2. H1 đang bám sát heuristic

| Chỉ số validation tại episode 72 | Giá trị |
|---|---:|
| Quyết định trùng Small-first + STOP | 95,33% |
| Quyết định dừng hoặc tiếp tục trùng ngưỡng | 99,80% |
| Độ lệch chuẩn residual / độ lệch chuẩn prior | 0,84% |
| Residual bão hòa | 0% |
| Đạo hàm trung bình qua tanh | 0,9979 |

V8 cộng prior Small-first vào Advantage và giới hạn phần học thêm bằng `δ × tanh(raw / δ)`. Với α = 0,1 và δ = 0,002, H1 greedy chỉ chọn được request có score cao hơn mức nhỏ nhất tối đa 0,04. H1 chỉ có thể đổi quyết định STOP so với heuristic khi score nhỏ nhất nằm trong khoảng 0,16–0,24. Khám phá ngẫu nhiên vẫn có thể chọn mọi hành động hợp lệ.

**Phạt L2 có thể đang quá mạnh.** Trung bình trị tuyệt đối của raw Advantage giảm từ 0,000145 ở episode 24 xuống 0,000086 ở episode 48 sau resume và 0,000064 ở episode 72, tức khoảng 3% của δ. Tanh chưa phải yếu tố giới hạn ở mức này.

L2 phạt mọi hành động hợp lệ, còn TD loss chỉ học từ một hành động đã chọn. Nếu coi các hành động độc lập và bỏ qua phép trừ trung bình của Dueling, phần tín hiệu giữ lại là `p / (p + 2λ)`, với p là tần suất hành động được chọn tại trạng thái đó.

| λ | p = 85% | p = 10% | p = 1% |
|---:|---:|---:|---:|
| 1 | 30% | 5% | 0,5% |
| 0,1 | 81% | 33% | 5% |
| 0,01 | 98% | 83% | 33% |

Hành động ít được thử bị kéo về 0 mạnh nhất. Mạng thật chia sẻ trọng số giữa các hành động nên bảng chỉ cho biết xu hướng. Residual nhỏ cũng có thể do H1 không có tín hiệu hữu ích để học, log hiện tại chưa tách được hai nguyên nhân. Tỷ lệ trùng cao cũng có thể xuất hiện khi heuristic đã chọn tốt. Cần đo lợi ích của những lần H1 đổi quyết định.

### 1.3. Tín hiệu học dài hạn

Trung bình 200 update kết thúc ở update 16.053 của episode 72.

| Chỉ số H1 | Giá trị |
|---|---:|
| TD loss | 0,000534 |
| TD error tuyệt đối | 0,02221 |
| Phạt L2 với hệ số 1,0 | 0,000000348 |
| Số quyết định H1 mỗi trace học | 4,92 |
| Trace vượt ranh giới slot | 16,63% |
| Trace bị cắt do hành động khác greedy ở một trong hai cấp | 95,23% |
| Trace bootstrap sang L1 | 48,80% |

Một request có thể giữ tài nguyên tới 20 slot. Phần lớn trace học kết thúc trong cùng slot, nên H1 phải dựa nhiều vào giá trị bootstrap để dự đoán chi phí cơ hội về sau. Tỷ lệ cắt cao chưa đủ để kết luận target sai. Giá trị phạt L2 chỉ khoảng 0,065% TD loss, nhưng tỷ lệ giữa hai loss không cho biết tỷ lệ gradient trên Advantage Head.

**H1 và L1 đang khám phá cùng lúc.** [collector.py](../collector.py) bốc một nguồn hành động cho cả request và L1 dùng lại nguồn đó, đúng theo [ARCHITECTURE.md](ARCHITECTURE.md). Khi H1 thử một request ngẫu nhiên, L1 cũng chọn ngẫu nhiên. Trace H1 khi đó thường bị cắt ngay trước hành động L1 đầu tiên, không chứa reward thật và lấy target từ Q của L1.

- Tỷ lệ trace H1 chỉ có một quyết định giảm từ khoảng 35% xuống 15% khi epsilon giảm, phù hợp với cơ chế này.
- TD error tuyệt đối của L1 khoảng 0,013, trong khi residual của H1 bị giới hạn ở ±0,002. Sai số từ L1 có thể che mất khác biệt nhỏ giữa các request.

Những lần thử khác heuristic vì thế có tín hiệu kém nhất. Giảm phạt L2 không sửa được điểm này. Mục 4.3 đề xuất tách nguồn khám phá.

Nguồn kiểm tra trong workspace gồm `runs/v8-g1-s1/metrics.jsonl`, `updates.jsonl` cùng [learner.py](../learner.py), [replay.py](../replay.py) và [collector.py](../collector.py).

### 1.4. Ví dụ về quyết định H1 cần học

| Thuộc tính minh họa | Request A | Request B |
|---|---:|---:|
| Score tài nguyên × holding | 0,050 | 0,065 |
| Số DC khả thi | 12 | 1 |
| Delay slack | 0,90 | 0,05 |
| Reward khi nhận thành công | 1 | 1 |

Small-first ưu tiên A. Nếu L1 đặt A vào DC duy nhất của B, B có thể thất bại. Phục vụ B trước có thể cho phép A sử dụng một DC khác và nhận được cả hai request. H1 cần học ảnh hưởng của thứ tự lên số request nhận được sau đó. Chênh lệch score 0,015 trong ví dụ vẫn nằm trong phạm vi v8 có thể điều chỉnh.

Đây là tình huống giả định cho một quyết định. Phép đo ở mục 3.4 cho kết quả ngược lại khi áp dụng thành quy tắc chung. Luôn ưu tiên request ít DC khả thi làm AR giảm 0,94 điểm, còn đẩy chúng ra sau làm AR tăng 0,24 điểm.

## 2. So sánh các hướng cải thiện

| Hướng | Cơ chế | Lợi ích kỳ vọng | Rủi ro hoặc chi phí |
|---|---|---|---|
| A | Giảm L2, tách nguồn khám phá của H1 và L1 | Kiểm tra H1 bị ràng buộc quá chặt hay thiếu tín hiệu | Có thể bão hòa hoặc phá thứ tự tốt. Chỉ đổi một yếu tố mỗi lần |
| B | Bỏ prior, giảm dần phạt KL với heuristic | Tăng quyền quyết định của mạng | Policy có thể suy giảm nếu chưa học được quy tắc |
| C | Behavior Cloning rồi PPO | Học cách khởi tạo policy tốt từ dữ liệu heuristic | Có thể học lại cả nhược điểm của heuristic |
| D | Counterfactual rollout | So sánh nhiều hành động từ cùng trạng thái | Cần sao chép môi trường và chạy thêm L1 |
| E | Masked PPO và kiểm soát KL | Học xác suất hành động trực tiếp, theo dõi mức thay đổi policy | Tốn dữ liệu mới, cần xử lý sự thay đổi của L1 |
| F | Learning to Rank từ rollout | Học xếp hạng các ứng viên có kết quả khác nhau | Nhãn phụ thuộc tập ứng viên, L1 và độ dài mô phỏng |

Dùng luật mở rộng, rồi D nếu cần, để đo chỗ cải thiện trước (mục 3). Tiếp theo thử A vì cần thay đổi ít nhất. V9 kết hợp B, C và E. Có thể dùng F làm loss phụ nếu nhãn từ D đủ ổn định.

## 3. Đo chỗ cải thiện trước khi đổi thuật toán

Mục này kiểm tra có thứ tự nào tốt hơn Small-first + STOP khi giữ nguyên L1 hay không. Nếu không có, đổi DDQN sang PPO cũng không giúp tăng AR. Mục 3.1 đã được thực hiện, kết quả ở mục 3.4. Mục 3.2 chưa chạy.

### 3.1. Thử luật mở rộng

Dùng L1 của checkpoint v8 có AR V2 validation cao nhất và cố định trong toàn bộ phép đo. Chọn request có điểm nhỏ nhất theo

```text
S_i = C_i × (1 + w_dc × khan_hiếm_i + w_delay × gấp_i)
```

Trong đó C_i là score tài nguyên × holding, khan_hiếm_i nằm trong [0, 1] và càng lớn khi càng ít DC khả thi, gấp_i nằm trong [0, 1] và càng lớn khi delay slack càng nhỏ. Trọng số âm ưu tiên request khó đặt. Giữ STOP theo min C_i để tách ảnh hưởng của thứ tự, sau đó mới đổi ngưỡng STOP.

1. Thử khoảng 12 cấu hình trên 16 trace **train**, gồm V2 gốc làm đối chứng.
2. Chọn một cấu hình rồi so theo cặp với V2 trên 16 trace validation. Không chọn trọng số bằng validation và không dùng test.

Một lượt đo 16 trace mất khoảng 210 giây trên laptop, nên 12 cấu hình cần khoảng 45 phút.

### 3.2. Mô phỏng nhiều nhánh từ cùng trạng thái

Dùng khi luật mở rộng không vượt V2, vì khi đó vẫn có thể còn thứ tự tốt mà vài trọng số không biểu diễn được. Mỗi nhánh thử một hành động đầu tiên rồi dùng chung policy tiếp diễn và cùng L1.

**Tập ứng viên** gồm request nhỏ nhất, request có ít DC khả thi nhất, request có delay slack nhỏ nhất, lựa chọn của H1 và STOP. Loại ứng viên trùng, giữ nguyên mask DP. Sao chép độc lập tài nguyên, lịch giải phóng, hàng đợi, slot và trạng thái bộ sinh số ngẫu nhiên khi cần.

Với trạng thái gốc s, hành động a và traffic tương lai m, tính trên cùng mốc slot kết thúc

```text
G(a, m) = tổng reward từ s đến mốc slot kết thúc
Δ(a)    = trung bình theo m của [G(a, m) − G(a_heuristic, m)]
```

- **Dùng nhiều traffic tương lai.** Đổi một request có thể làm các quyết định sau đó thay đổi theo. Chênh lệch vài request trong một lần mô phỏng có thể chỉ là nhiễu. Mọi nhánh dùng chung từng traffic m.
- **Tách phần chọn và phần đo.** Chọn nhánh tốt nhất trên một nhóm traffic rồi tính Δ trên nhóm khác. Nếu dùng cùng một nhóm, lợi ích bị thổi phồng do luôn chọn giá trị lớn nhất.
- **Dùng cùng mốc slot** để STOP không làm lệch thời gian giữa các nhánh. Nên mô phỏng ít nhất 20 slot, bằng thời gian giữ tài nguyên dài nhất, hoặc đến hết episode nếu còn ít hơn 20 slot.
- **Đo chi phí trước** trên khoảng 10 trạng thái. Số lần mô phỏng bằng số trạng thái × số nhánh × số traffic.

Traffic tương lai chỉ phục vụ phép đo và tạo nhãn huấn luyện, không đưa vào đầu vào H1.

### 3.3. Cách đọc kết quả

| Kết quả | Bước tiếp theo |
|---|---|
| Có luật mở rộng vượt V2 trên validation | Còn chỗ cải thiện. Cân nhắc dùng luật này làm prior mới |
| Luật mở rộng không vượt, Δ đo lại dương rõ | Còn chỗ cải thiện mà luật đơn giản không biểu diễn được. Tiếp tục mục 4, có thể dùng Δ làm nhãn |
| Cả hai quanh 0 | Chưa thấy lợi ích từ việc đổi H1. Ưu tiên cải thiện L1 |

### 3.4. Kết quả đo luật mở rộng

**Thiết lập.** L1, E1 và embedding hàng đợi lấy từ `best.pt` của v8, episode 96, giữ cố định. Cogent Hard rate 50, đủ 50 slot. Luật được chọn trên trace train rồi xác nhận trên 16 trace validation. Không dùng tập test. Ngoài hai trọng số ở mục 3.1, phép đo thêm số mũ p của thời gian giữ

```text
S_i = C_i × holding_i^(p − 1) × (1 + w_dc × khan_hiếm_i + w_delay × gấp_i)

khan_hiếm_i = 1 − (số DC khả thi / tổng số DC)
gấp_i       = 1 − (delay slack / giới hạn delay), giới hạn trong [0, 1]
```

V2 ứng với p = 1 và hai trọng số bằng 0. STOP luôn so min C_i gốc với ngưỡng τ. Mỗi ô chênh lệch là trung bình theo cặp trace ± sai số chuẩn, đơn vị điểm phần trăm.

**Vòng 1, 12 luật trên 16 trace train** (seed 30.100.300–30.100.315). V2 đạt 51,49%.

| Luật | Chênh lệch với V2 | Trace thắng V2 |
|---|---:|---:|
| **p = 1,5** | **+0,42 ± 0,10** | 14/16 |
| p = 1,25 | +0,35 ± 0,09 | 13/16 |
| w_dc = +0,5 | +0,24 ± 0,11 | 11/16 |
| τ = 0,175 | +0,09 ± 0,11 | 9/16 |
| w_delay = +0,5 | −0,03 ± 0,08 | 5/16 |
| p = 0,75 | −0,50 ± 0,11 | 1/16 |
| τ = 0,25 | −0,52 ± 0,14 | 2/16 |
| w_delay = −0,5 | −0,53 ± 0,16 | 4/16 |
| w_dc = −0,5 | −0,94 ± 0,09 | 0/16 |
| τ = 0,15 | −1,08 ± 0,12 | 0/16 |
| τ = 0,30 | −1,43 ± 0,15 | 0/16 |
| p = 0,5 | −1,83 ± 0,16 | 0/16 |

**Vòng 2, tinh chỉnh trên 32 trace train** (seed 30.100.300–30.100.331, nửa đầu trùng vòng 1), giữ τ = 0,20.

| p | w_dc | Chênh lệch với V2 | Trace thắng V2 | Chênh lệch với luật p = 1,5 |
|---:|---:|---:|---:|---:|
| **1,5** | **0,5** | **+0,47 ± 0,10** | 26/32 | +0,15 ± 0,08 |
| 1,5 | 1 | +0,37 ± 0,09 | 24/32 | +0,05 ± 0,08 |
| 1,5 | 0 | +0,32 ± 0,08 | 25/32 | — |
| 1,75 | 0 | +0,19 ± 0,11 | 21/32 | −0,13 ± 0,09 |
| 2 | 0 | +0,09 ± 0,10 | 16/32 | −0,23 ± 0,10 |
| 2 | 0,5 | +0,01 ± 0,11 | 17/32 | −0,31 ± 0,09 |
| 2,5 | 0 | −0,14 ± 0,12 | 10/32 | −0,46 ± 0,11 |

**Xác nhận trên validation.** V2 đạt 51,60%. Luật p = 1,5 và w_dc = 0,5 được chọn trước bằng trace train, các dòng còn lại chỉ để tham khảo.

| Luật | AR gộp | Chênh lệch với V2 | Trace thắng V2 | Chênh lệch từ slot 20 |
|---|---:|---:|---:|---:|
| **p = 1,5 và w_dc = 0,5** | 51,80% | **+0,20 ± 0,09** | 11/16 | +0,32 ± 0,13 |
| p = 1,5 và w_dc = 1 | 52,01% | +0,41 ± 0,07 | 16/16 | +0,68 ± 0,10 |
| p = 1,5 | 51,87% | +0,27 ± 0,10 | 13/16 | +0,39 ± 0,14 |
| p = 1,25 | 51,77% | +0,17 ± 0,09 | 12/16 | +0,19 ± 0,18 |
| w_dc = +0,5 | 51,81% | +0,21 ± 0,11 | 10/16 | +0,31 ± 0,16 |

**Diễn giải**

- **Còn chỗ cải thiện nhưng nhỏ.** Các luật p = 1,5 đều vượt V2 trên cả train và validation. Ba biến thể w_dc của nó chưa phân biệt được với nhau, vì thứ hạng trên train và validation khác nhau.
- **Giữ luật p = 1,5, w_dc = 0,5** vì đây là luật được chọn trước khi xem validation. Không đổi sang w_dc = 1 chỉ vì điểm validation cao hơn.
- **p khoảng 1,5 là hợp lý.** AR giảm dần khi p tăng lên 1,75, 2 và 2,5.
- **Ngưỡng STOP 0,20 gần tối ưu** trong các mức đã thử. Mức 0,175 chưa khác biệt rõ.
- **H1 đang học ngược hướng.** Trong [phép thử λ](H1_LAMBDA_PILOT.md), residual ưu tiên request giữ tài nguyên lâu, trong khi luật tốt hơn cần tránh chúng. Điều này ủng hộ việc sửa dữ liệu học của H1 trước khi đổi thuật toán.

**Giới hạn.** Phép đo dùng một checkpoint L1, một seed mô hình và một kịch bản. L1 được train cùng thứ tự cũ, nên lợi ích có thể thay đổi khi train lại với luật mới. Các luật này chưa phải giới hạn trên của H1. Muốn ước lượng giới hạn đó cần mục 3.2.

### 3.5. Đưa luật mới vào prior của H1

Prior v8 dùng cùng một score cho thứ tự và STOP. Luật mới xếp thứ tự theo S_i nhưng dừng theo min C, nên không thể chỉ thay C_i bằng S_i. Một cách ghép giữ nguyên cả hai quyết định là

```text
S'_i     = S_i / holding_ref^(p − 1)
prior(i) = α × (τ − [min_j C_j + S'_i − min_j S'_j])
prior(STOP) = 0
```

Các phép min lấy trên request eligible. Request có S nhỏ nhất nhận α × (τ − min C), nên thứ tự theo S và điều kiện dừng min C > τ đều được giữ. Hằng số holding_ref đưa S' về thang gần với C, có thể dùng 10 vì thời gian giữ nằm trong khoảng 1–20 slot. Cần áp dụng lại giới hạn score lớn cho phần trong ngoặc vuông.

Đây là đề xuất chưa được code. Khi triển khai, kiểm tra H1 với residual bằng 0 chọn trùng luật mới trên validation, cập nhật các giới hạn hành vi trong [RESIDUAL_H1.md](RESIDUAL_H1.md) và [h1_metrics.py](../h1_metrics.py), rồi mới train.

## 4. V8.1 — Thử ngắn với L1 cố định

### 4.1. Thiết lập chung

Bắt đầu mọi nhánh từ cùng một checkpoint v8, cùng seed và cùng trace train. Mỗi nhánh chạy khoảng 2.500–3.000 cập nhật rồi đo trên 16 trace validation.

**Chỉ train các lớp cuối của H1**, gồm `fusion`, `value` và `advantage`. Đóng băng L1, E1 và các phần còn lại của H1. Chỉ đóng băng E1 và L1 là chưa đủ, vì L1 còn nhận embedding hàng đợi tạo từ token của các lớp attention trong H1. Với thiết lập này, V2 giống nhau ở mọi nhánh và chênh lệch V3 chỉ đến từ H1.

Đưa lớp cuối của Advantage về 0 trước khi chạy để mọi nhánh cùng xuất phát từ heuristic, đồng thời xóa trạng thái Adam của các lớp được train.

### 4.2. Phạt L2

**Đã có phép thử sàng lọc, giữ λ = 1.** Với 100 cập nhật và đủ 50 slot validation, V3 − V2 là +0,13 ± 0,11 ở λ = 1, +0,03 ± 0,12 ở λ = 0,1 và −0,43 ± 0,14 ở λ = 0,01 (xem [H1_LAMBDA_PILOT.md](H1_LAMBDA_PILOT.md)). Chỉ quét lại λ sau khi đã sửa dữ liệu học ở mục 4.3. Thiết kế ban đầu được giữ dưới đây để tham khảo.

Chỉ đổi λ, giữ nguyên δ = 0,002, α = 0,1, ngưỡng STOP 0,20 và các tham số còn lại.

| Nhánh | λ | Vai trò |
|---|---:|---|
| A1 | 1 | Đối chứng, giống v8 |
| A2 | 0,1 | Giảm vừa |
| A3 | 0,01 | Giảm mạnh |

Không cần chạy lại λ = 0. Phép thử trước cho 99,9% hành động bão hòa và V3 − V2 = −0,11 ± 0,10 điểm (xem [RESIDUAL_H1.md](RESIDUAL_H1.md)). Theo tốc độ đo trước đây, ba nhánh cần khoảng 3 giờ GPU.

### 4.3. Tách nguồn khám phá

Dùng λ = 1, chỉ đổi cách thu dữ liệu. Bốc nguồn cho H1 như hiện tại và **để L1 luôn greedy**. Khi H1 thử request khác heuristic, trace có thể chứa kết quả đặt thật thay vì bị cắt trước bước L1 đầu tiên. Khi train cả hai cấp, bốc nguồn riêng cho L1 và chỉ cho L1 khám phá ở những request mà H1 chọn greedy.

**Lấy replay trải đều cả 50 slot.** Trong phép thử λ, 1.000 mẫu H1 đầu tiên chỉ đến từ slot 0–3, khi mạng còn gần trống. Tách nguồn khám phá mà vẫn thu như vậy thì H1 chưa thấy trạng thái quá tải.

Kiểm tra tỷ lệ trace một quyết định và tỷ lệ bootstrap sang L1 đều giảm. Nếu không giảm, thay đổi chưa có tác dụng như dự kiến. Thay đổi này cần sửa [collector.py](../collector.py) và đặc tả khám phá trong [ARCHITECTURE.md](ARCHITECTURE.md).

### 4.4. Cách đọc kết quả

| Kết quả | Kết luận |
|---|---|
| Residual tăng, V3 − V2 dương trên 2 lần sai số chuẩn | Có bằng chứng ban đầu. Lặp lại với seed khác |
| Residual tăng, V3 − V2 quanh 0 hoặc âm | Đổi nhiều quyết định hơn không giúp tăng AR. L2 không phải nút thắt chính |
| Bão hòa tăng cao trở lại | λ quá nhỏ. Thử mức ở giữa |

Chỉ chạy đủ 200 episode từ đầu cho cấu hình đã vượt đối chứng trong phép thử ngắn. Khi so hai phiên train đầy đủ, dùng V3 − V2 tại cùng checkpoint, vì AR tuyệt đối còn chịu dao động của L1.

## 5. V9 — Học policy độc lập với heuristic

Chỉ thực hiện khi đạt điều kiện ở phần Khuyến nghị. Khởi tạo L1 từ checkpoint v8 có AR V2 validation cao nhất và giữ cố định, không warm-up lại từ đầu.

### 5.1. Kiến trúc

Giữ E1, self-attention giữa các SFC, cross-attention SFC–DC, DP theo tài nguyên và L1 Masked DDQN. Thay đầu Dueling DDQN của H1 bằng Actor và Critic. Actor trả một logit cho mỗi request eligible và một logit STOP. Critic nhận biểu diễn gộp của trạng thái và trả một giá trị vô hướng.

```text
Mạng vật lý → E1 → embedding DC và đồ thị
                         ↓
Request → self-attention → cross-attention SFC–DC → token kết hợp
                                                    ├─ Actor → logits → mask → policy
                                                    └─ Critic → V(s)
Policy → chọn request → L1 greedy → trạng thái H1 tiếp theo
       → STOP → bỏ phần còn lại của slot → trạng thái H1 tiếp theo
```

Với hành động hợp lệ, dùng phân phối

```text
π(a | s) = softmax(fθ(s,a))
```

Trong đó fθ là logit học được. Đặt logit bất hợp lệ bằng âm vô cùng trước softmax. **Không cộng prior vào logits.** Actor đã học heuristic ở bước học bắt chước, nên cộng lại prior sẽ tính heuristic hai lần và làm policy đổi đột ngột khi bắt đầu PPO.

### 5.2. Học bắt chước và giảm dần ràng buộc với heuristic

1. Thu trạng thái H1 từ traffic train bằng Small-first + STOP và L1 cố định, gồm cả trạng thái STOP. Gán nhãn theo Small-first + STOP.
2. Huấn luyện Actor bằng cross-entropy có mask. Token request đã chứa các thành phần để tính score, nên bước này đồng thời kiểm tra H1 có biểu diễn được heuristic hay không.
3. Đo riêng độ chính xác chọn request và STOP, rồi đo AR greedy trên validation. Chỉ chuyển sang PPO khi AR gần bằng V2 trên cùng L1.
4. Khi chạy PPO, cộng `κ(t) × KL(π_heuristic || π)` vào loss Actor và giảm dần κ về 0. Dùng π_heuristic là nhãn một hành động làm mượt nhẹ trên các hành động hợp lệ.

Đường giảm κ và giá trị đầu cần chọn trên trace train theo thang loss PPO. Dành ít nhất 25% ngân sách cuối với κ = 0. Actor không dùng prior khi suy luận ở mọi mốc nên không cần đánh giá thêm chế độ tắt prior.

### 5.3. Huấn luyện PPO trong hệ thống hai cấp

- Mỗi bước H1 kéo dài từ lúc chọn request hoặc STOP đến trạng thái H1 tiếp theo. Cộng reward phát sinh trong khoảng này, giữ gamma 1 và cách tính phần trừ nền qua slot nhất quán với v8. Tính cả slot cuối. STOP chỉ kết thúc slot nếu episode còn tiếp tục.
- Lưu mask, hành động, log-probability cũ, giá trị Critic, reward và trạng thái kết thúc. Chuẩn hóa advantage và theo dõi loss Critic riêng.
- **Tính λ của GAE theo slot, không theo quyết định.** Mỗi slot có khoảng 30 quyết định H1. Nếu nhân λ = 0,99 ở từng quyết định, tầm nhìn chỉ khoảng 100 quyết định, tức 3–4 slot, trong khi request giữ tài nguyên tới 20 slot. Dùng λ = 1 giữa các quyết định trong cùng slot và chỉ nhân λ_slot khi sang slot mới. Thử λ_slot = 0,9 và 0,95, tương ứng tầm nhìn khoảng 10 và 20 slot. Tầm nhìn dài hơn cũng làm tăng phương sai.
- **Kiểm soát việc lấy mẫu nhầm STOP.** Nếu mỗi quyết định có 1% xác suất chọn nhầm STOP, với 30 quyết định sẽ có khoảng 26% số slot bị dừng sớm. Theo dõi tỷ lệ slot có STOP khi lấy mẫu so với khi greedy. Có thể đặt trần xác suất STOP khi min score còn thấp hơn ngưỡng nhiều, dùng cùng quy tắc lúc thu rollout và lúc tính lại log-probability.
- Cố định κ và L1 trong lúc thu rollout và cập nhật PPO trên rollout đó. Dùng PPO clipping và theo dõi KL giữa policy cũ với policy mới trên cùng mask. Giới hạn KL với policy cũ khác với ép Actor phải giống heuristic.
- Bắt đầu bằng L1 greedy cố định để tách chất lượng H1. Vì E1 và embedding hàng đợi có thể thay đổi đầu vào L1, cần cố định cả các thành phần này hoặc dùng bản sao đóng băng khi đo riêng H1.
- Nếu chuyển sang học luân phiên, phải xử lý bootstrap liên cấp. [Learner hiện tại](../learner.py) lấy max Q tại trạng thái H1. Actor PPO không xuất Q. Khi trace L1 kết thúc tại H1, cần dùng giá trị Critic phù hợp với cùng đơn vị return hoặc thiết kế lại target trước khi bật cập nhật L1.
- Không tái sử dụng replay DDQN của H1 làm rollout PPO. Khi thay đổi L1, thu rollout mới. Theo dõi chi phí thời gian và số mẫu thực tế.

**Ngân sách mẫu.** Validation v8 có khoảng 1.480 quyết định H1 mỗi episode, nên 192 episode chỉ cho khoảng 285.000 quyết định. Nếu mỗi rollout gồm 8 episode trọn vẹn, PPO chỉ có 24 lượt thu dữ liệu. Chia rollout thành đoạn 10 slot và dùng Critic ở cuối đoạn sẽ có khoảng 120 lượt. Tuy nhiên, GAE khi đó chỉ nhìn được tối đa 10 slot và phần sau phụ thuộc Critic. Đo thời gian thu rollout với L1 cố định rồi chốt số episode, độ dài đoạn và số epoch PPO trước khi chạy đầy đủ.

PPO cho phép học trực tiếp phân phối hành động và dùng GAE để truyền tín hiệu qua nhiều quyết định. Lợi ích về AR cần được kiểm chứng. PPO có thể cần nhiều tương tác hơn DDQN và không tự giải quyết được reward dài hạn.

### 5.4. Bổ sung nhãn từ mô phỏng nhiều nhánh

Nếu tín hiệu PPO vẫn yếu và mục 3.2 đã cho Δ dương ổn định, dùng Δ làm nhãn phụ cho Actor. Chỉ lấy các cặp hành động có chênh lệch lớn hơn sai số ước lượng. Giữ riêng dữ liệu này với rollout đúng policy của PPO.

## 6. Tiêu chí ra quyết định

| Quan sát | Hướng xử lý |
|---|---|
| V3 vượt V2, AR tuyệt đối ổn định | Kiểm tra tính lặp lại trên nhiều seed |
| V3 gần bằng V2, không bão hòa, residual nhỏ | Dùng luật mới ở mục 3.4 làm prior, rồi sửa dữ liệu học ở mục 4.3 |
| V3 giảm trong khi V2 ổn định | Kiểm tra thứ tự và STOP riêng, đo số request bị bỏ |
| V1 và V2 cùng giảm | Kiểm tra L1, encoder, token hàng đợi và phân phối replay |
| Actor v9 giảm rõ khi κ tiến về 0 | Kiểm tra tín hiệu PPO, Critic và lịch giảm κ |
| Actor v9 với κ = 0 vượt V2 trên cùng L1 | Có bằng chứng ban đầu về khả năng tự học trên tập đã đo |

Đánh giá bằng AR gộp, AR từ slot 20, chênh lệch trung bình và sai số chuẩn theo cặp trace, số trace thắng và độ ổn định giữa các seed mô hình. Báo cáo cả **V3 − V2 tại cùng checkpoint** và **AR tuyệt đối**. Dùng 48,93% của baseline, 49,66% của v7 kết hợp heuristic và 50,87% của nhánh v8 trước khi dừng làm mốc tham khảo trên validation.

Chọn checkpoint v9 theo AR validation của Actor greedy, không cộng prior. Khóa cấu hình và checkpoint trước khi chạy test. Tỷ lệ khác heuristic chỉ là chỉ số chẩn đoán. Một policy thay đổi ít quyết định vẫn có giá trị nếu giúp nhận thêm request một cách ổn định.
