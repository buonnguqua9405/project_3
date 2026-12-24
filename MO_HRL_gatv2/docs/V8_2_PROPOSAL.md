# HRL-GATv2 v8.2 — Đặc tả kết hợp prior mới và tín hiệu học H1

**Trạng thái** — Đã chốt thiết kế cho lượt thử đầu tiên. Code hiện tại vẫn là v8. Chưa có kết quả huấn luyện v8.2.

**Mục tiêu chính** là tăng AR validation và giảm dao động giữa các checkpoint. Để xác định H1 học thêm được gì, so sánh H1 với luật mới trên cùng L1. Áp dụng cách đo trong [H1_LEARNING_SIGNAL.md](H1_LEARNING_SIGNAL.md) để kiểm tra việc tách khám phá có giúp H1 quan sát kết quả thật của request hay không.

Giữ E1 Edge-aware GATv2, H1 Bounded Residual Cross-attention DDQN và L1 Masked DDQN. Train từ đầu với seed 1 trên Cogent Hard rate 50 của [dataset v1](DATASETS.md). Dùng 200 episode, 8 môi trường train, minibatch 64, 8 episode warm-up và 192 episode học chung. Giữ 16 môi trường validation. Lưu vào thư mục mới `runs/v82-g1-s1`.

Ba thay đổi dưới đây được thử cùng nhau. Mục 3 bổ sung cách đo tín hiệu học, mục 7 quy định phép so sánh và mục 8 ghi các quyết định đã chốt.

| Thay đổi | Vấn đề cần sửa | Mức chắc chắn |
|---|---|---|
| 1. Prior mới cho H1 | Small-first chưa phải thứ tự tốt nhất | Luật mới đã vượt V2 trên train và validation với L1 cố định. Chưa thử khi train lại |
| 2. Tách khám phá H1 và L1 | H1 không nhận được kết quả thật khi thử request khác luật | Cơ chế lỗi đã xác nhận. Chưa đo được tác động đến AR |
| 3. Giảm dần learning rate | AR dao động khoảng 2 điểm giữa các checkpoint | Giả thuyết, chưa thử |

**Đối chứng** — Dùng kết quả v8 hiện có, theo nhánh sau resume ở mốc 48. Thử nghiệm v8.1 đóng băng L1 được giữ riêng để chẩn đoán khi cần.

## 1. Căn cứ từ v8

Mọi số liệu dưới đây lấy từ seed mô hình 1, Cogent Hard rate 50, 16 trace validation. **V2** là L1 học được đi cùng luật Small-first + STOP 0,20. **V3** là H1 và L1 học được.

- **L1 tạo ra phần lớn mức tăng.** V3 đạt 51,68% ở episode 96, baseline mạnh nhất đạt 48,93%. Riêng V2 đã đạt 51,60%.
- **H1 chưa có đóng góp rõ.** V3 − V2 trung bình +0,050 điểm qua 9 mốc học chung. Nếu chỉ tính 6 mốc từ episode 96 đến 200, chênh lệch trung bình là +0,080 điểm. Dùng mốc thứ hai khi so sánh với v8.2 trong cùng giai đoạn.
- **AR chưa ổn định.** Từ episode 96 đến 200, V3 nằm trong khoảng 49,48–51,68%, trung bình 50,60%.
- **Còn thứ tự tốt hơn.** Với cùng L1, luật mới hơn V2 +0,47 ± 0,10 điểm trên 32 trace train và +0,20 ± 0,09 trên validation.
- **Đổi λ không giúp H1.** λ = 0,1 ngang λ = 1, λ = 0,01 kém hơn V2.

Chi tiết nằm trong [H1_IMPROVEMENT.md](H1_IMPROVEMENT.md) mục 3.4 và [H1_LAMBDA_PILOT.md](H1_LAMBDA_PILOT.md).

## 2. Thay đổi 1 — Prior mới cho H1

### Luật mới

```text
C_i          = holding_i × Σ_r (nhu cầu của chuỗi i ở tài nguyên r / tổng dung lượng r)
khan_hiếm_i  = 1 − (số DC khả thi của i / tổng số DC)
S_i          = C_i × (holding_i / 10)^0,5 × (1 + 0,5 × khan_hiếm_i)
```

Chọn request có S nhỏ nhất. Dừng slot khi **min C** vượt 0,20, giữ nguyên điều kiện STOP của v8. Luật ưu tiên request nhỏ, giữ tài nguyên ngắn và có nhiều DC khả thi. Hệ số 10 chỉ đưa S về thang gần với C, không làm đổi thứ tự.

### Ghép vào Advantage

```text
ΔS_i        = max(0, S_i − min_j S_j)
u_i         = min_j C_j + ΔS_i
prior(i)    = 0,1 × (0,20 − min(u_i, 0,60))
prior(STOP) = 0
A           = prior + 0,002 × tanh(raw / 0,002)
```

Tính ΔS trước khi cộng min C để request có S nhỏ nhất nhận đúng u = min C trong float32. Khi hòa S, ưu tiên chỉ số eligible nhỏ nhất theo thứ tự ban đầu. STOP nằm cuối và thua khi hòa với request. Với residual bằng 0, min C đúng 0,20 vẫn chọn request. Phép chặn u ở 0,60 có thể tạo hòa ở cuối bảng, nên chỉ yêu cầu khớp lựa chọn đầu tiên. Các giới hạn dưới đây áp dụng cho lựa chọn greedy.

| Trường hợp | Hành vi |
|---|---|
| Residual bằng 0 | H1 chọn trùng luật mới |
| Residual tùy ý | S của request được chọn không vượt S nhỏ nhất quá 0,04 |
| min C dưới 0,16 | H1 không thể STOP |
| min C trên 0,24 | H1 buộc phải STOP |

Trên 200.000 trạng thái ngẫu nhiên, phép thử công thức giữ cả ba giới hạn và khớp luật khi residual bằng 0. Một phép thử riêng dùng 200.000 trạng thái tổng hợp có min C đúng 0,20 (float32, seed 82, 16 request, Value ngẫu nhiên). Thứ tự tính `(min C + S_i) − min S` gây 61.085 lần STOP sai trước dueling và 1.135 lần sau dueling. Tính ΔS trước cho 0 lỗi ở cả hai bước. Đây là phép thử số học tại biên. Tần suất lỗi trên traffic thật chưa được đo.

**Giữ nguyên** α = 0,1, δ = 0,002, giới hạn 0,60 và λ phạt L2 = 1. Tính số DC khả thi từ mask `hosts` sau DP cho VNF đầu tiên. Tính min C và min S trên cùng tập eligible, bỏ qua padding. Nếu không có request eligible, collector xử lý các request bất khả thi và không gọi H1.

Ở hai giá trị float32 liền kề ngưỡng, cộng Value có thể làm các Q khác nhau thành bằng nhau. Dùng Advantage đã cộng prior và residual, sau khi áp mask, để xếp hạng trong v8.2 ở cả collector, validation và bước chọn action online của Double DQN. Cờ greedy cũng dùng cùng quy tắc. Trong dueling, Value và trung bình Advantage là các số chung cho mọi action hợp lệ của một trạng thái. Vẫn lấy Q đầy đủ của action đã chọn để tính target và loss.

### Đo số lựa chọn mà residual có thể thay đổi

Chia holding cho 10 không đổi thứ tự của luật nhưng thay đổi khoảng cách giữa các S. Vì δ cố định, số ứng viên mà H1 có thể đưa lên đầu cũng thay đổi. Ngoài ra, STOP dựa trên min C nên luật mới có thể chọn một request có C riêng lớn hơn 0,20 khi vẫn tồn tại request khác có C ≤ 0,20.

Với P là prior trước khi cộng residual, đặt `P_max = max(0, max_i P_i)`. Số 0 đại diện cho STOP. Một request eligible có thể cạnh tranh vị trí cao nhất nếu `P_i + 2δ ≥ P_max`. Đây là cận trên vì residual thực tế phụ thuộc trọng số chung và cách phá hòa. Không tính STOP vào số request.

- `residual_reachable_count` đếm các request thỏa điều kiện trên, cho phép sai số số thực ở biên.
- `residual_reachable_ratio` chia số này cho tổng request eligible tại quyết định đó.
- Báo cáo tỷ lệ trạng thái có 0, 1 và từ 2 request có thể cạnh tranh. Tách trạng thái bắt buộc STOP khỏi trạng thái H1 có thể đổi thứ tự.
- Đo riêng tỷ lệ chọn trùng min S, tỷ lệ đồng thuận STOP theo min C, tỷ lệ khớp toàn bộ luật mới và độ bão hòa residual. Chỉ kiểm tra các giới hạn trên argmax greedy trước khám phá.
- Với `residual_override_rate`, chỉ xét quyết định greedy chọn request và có `residual_reachable_count ≥ 2`. Mẫu số là số quyết định thỏa cả hai điều kiện. Tử số đếm trong chính tập đó số lần chọn khác argmin S sau phá hòa. Ghi cả hai số đếm và trả `null` khi mẫu số bằng 0. Đo thay đổi STOP riêng.

## 3. Thay đổi 2 — Tách khám phá của H1 và L1

Trong v8, H1 và L1 dùng chung một nguồn hành động cho mỗi request. Khi H1 thử request ngẫu nhiên, L1 cũng đặt ngẫu nhiên. Trong replay của phép thử λ, 95% trace loại này không chứa hành động L1 nào, và 99% lấy target từ Q ước lượng của L1.

Quy tắc mới trong giai đoạn học chung như sau.

1. Tại mỗi quyết định H1, bốc **một lần** với xác suất ε để xác định request này có khám phá hay không.
2. Nếu có, chọn cấp khám phá với tỷ lệ 50/50. **Chỉ một cấp khám phá, cấp còn lại greedy trong cả request.**
3. Khi H1 khám phá, chọn theo luật mới hoặc ngẫu nhiên với tỷ lệ 50/50.
4. Khi L1 khám phá, dùng một nguồn cho cả request, chọn theo Load Balancing hoặc ngẫu nhiên với tỷ lệ 50/50.

| Nguồn trong một request | Xác suất | Đầu giai đoạn học chung | Khi ε đạt 0,05 |
|---|---:|---:|---:|
| Cả hai cấp greedy | 1 − ε | 0,70 | 0,95 |
| H1 khám phá, L1 greedy | ε / 2 | 0,15 | 0,025 |
| H1 greedy, L1 khám phá | ε / 2 | 0,15 | 0,025 |

**Lý do bốc một lần.** Nếu hai cấp bốc độc lập, xác suất dự kiến có ít nhất một cấp khám phá là 1 − (1 − ε)², tức 9,75% khi ε = 0,05. Bốc chung cho xác suất 5% trước khi xét STOP. Một hành động khám phá có thể trùng argmax. Đo tỷ lệ khác argmax và độ dài trace thực tế thay vì suy ra từ ε. Mỗi cấp được phân bổ ε/2, nên theo dõi V2 và VR để phát hiện L1 học kém khi ít khám phá hơn.

Lịch ε giữ như v8, từ 0,30 xuống 0,05 trong 60% giai đoạn học chung. Khi H1 chọn STOP thì không có bước L1, nên một phần lượt khám phá của L1 không được dùng. Ghi riêng tỷ lệ thực tế của từng nguồn trên các request đã chuyển sang L1.

**Warm-up** dùng nguồn chung như v8, 80% luật mới kết hợp Load Balancing và 20% ngẫu nhiên, tắt STOP. Chỉ học L1 ở giai đoạn này. Sau warm-up, giữ quy trình reset Value, đồng bộ target và chuyển sang học chung của v8.

### 3.1. Quy tắc ghi replay và tính target

Lưu nguồn riêng cho H1 và L1. Nguồn quyết định cách bốc hành động. Cờ `was_greedy` vẫn so sánh hành động thực tế với argmax tại thời điểm thu mẫu. Một lần khám phá có thể trùng argmax. Dùng nguồn để điều khiển khám phá và phân nhóm log, dùng cờ để cắt trace liên cấp như v8.

Thêm `request_resolved = false` mặc định trên từng `Event`. Khi môi trường xác nhận kết quả, đánh dấu đúng một lần trên hành động cuối của request trước khi đóng trace, kể cả thất bại có reward 0. Nếu DP hủy giữa chuỗi, đánh dấu tại L1 cuối đã thực thi. Nếu đã chọn H1 nhưng chưa có bước L1, đánh dấu tại H1 đó. Lưu riêng nguyên nhân hủy do DP. Request bị loại trước khi H1 chọn không sinh mẫu. STOP có cờ `is_stop` riêng và không đánh dấu giải quyết request.

Chỉ tính kết quả đầu tiên nếu dấu này nằm trong `trace.events` của request đầu, trước H1 tiếp theo. Bỏ qua sự kiện bootstrap `trace.end` và mọi sự kiện sau điểm cắt. Một thất bại đã quan sát và một trace bị cắt trước kết quả đều có thể cho reward 0.

Giữ reward 1 khi nhận SFC và 0 ở các bước khác, γ = 1, trừ nền 25 mỗi slot, chia 50, horizon H1 tối đa 16 quyết định H1. Giữ buffer H1 50.000 và L1 200.000 mẫu, lấy mẫu đều. Không thay đổi reward hay target trong lượt này để theo dõi riêng chất lượng dữ liệu thu được.

**Giới hạn đã biết của target.** Mỗi slot có khoảng 30 quyết định H1, nên 16 quyết định chỉ bao phủ khoảng nửa slot. Ở cuối phiên v8, trace H1 trung bình vượt 0,38 ranh giới slot, trong khi request giữ tài nguyên tới 20 slot. Tách khám phá giúp H1 thấy kết quả của request vừa chọn, nhưng chi phí giữ tài nguyên lâu vẫn chủ yếu đến từ Q bootstrap. Vì vậy V3 − VR có thể vẫn quanh 0 trong lượt này.

### 3.2. Đo chất lượng tín hiệu học

Tách warm-up khỏi học chung. Trong học chung, lưu nhóm dự kiến tại H1 đầu trace và nguồn thực thi của từng cấp. Các xác suất dưới đây áp dụng trước STOP và trước khi DP có thể hủy request.

| Nhóm | H1 | L1 | Xác suất |
|---|---|---|---:|
| GG | Greedy | Greedy | 1 − ε |
| HG | Luật mới | Greedy | ε/4 |
| RG | Ngẫu nhiên | Greedy | ε/4 |
| GH | Greedy | Load Balancing | ε/4 |
| GR | Greedy | Ngẫu nhiên | ε/4 |

Ghi số lượt bốc trong collector, số lượt thực thi và số mẫu học riêng. Nếu không có bước L1, giữ nhóm dự kiến và ghi nguồn thực thi L1 là `null`. Nếu L1 đã chạy nhưng bị cắt khỏi trace, vẫn ghi nguồn thực thi. Phân nhóm theo nguồn đã bốc, kể cả khi hành động trùng greedy. Báo cáo thêm theo nguồn H1 gộp và tách STOP đầu trace theo nguồn.

Các chỉ số theo nhóm dưới đây dùng mẫu học có H1 đầu tiên chọn request. Báo số mẫu và trả `null` cho tỷ lệ hoặc thống kê khi nhóm rỗng. Tính riêng một bảng tổng hợp gồm cả STOP đầu trace để đối chiếu với v8.

| Chỉ số | Cách tính |
|---|---|
| `no_ll_rate` | Tỷ lệ trace không có bước L1 của request đầu tiên. Tách trường hợp DP hủy trước L1 khỏi trường hợp cắt do khám phá. |
| `bootstrap_low_rate` | Tỷ lệ trace kết thúc bằng bootstrap tại L1. Ghi riêng trường hợp cắt ngay trong request đầu tiên. |
| `actual_outcome_rate` | Tỷ lệ trace chứa sự kiện giải quyết request đầu tiên trước điểm cắt, kể cả thất bại với reward 0. Dùng dấu kết thúc request, không suy từ reward dương. |
| `trace_slots_mean`, `trace_slots_p90` | Trung bình và phân vị 90 của số slot trôi qua tới điểm bootstrap hoặc cuối episode. |
| `trace_full_rate` | Tỷ lệ có `trace.reason == "horizon"`. Nếu bị cắt tại L1 của request thứ 16 thì lý do vẫn là `non_greedy`. Kết thúc episode thuộc `terminal`. |
| `trace_h1_count_mean` | Số sự kiện H1 trung bình trong `trace.events`, kể cả STOP, loại điểm bootstrap. |
| `trace_resolved_request_mean` | Số dấu `request_resolved` trung bình trên toàn trace sau cắt, loại STOP. |
| `trace_cross_slot_rate`, `trace_terminal_rate` | Tỷ lệ trace đi qua ít nhất một ranh giới slot và tỷ lệ kết thúc ở cuối episode. |

Khi H1 khám phá, L1 greedy giúp quan sát kết quả request đầu tiên. Trace vẫn có thể bootstrap tại L1 của request sau. Vì vậy ưu tiên kiểm tra điểm cắt đầu tiên và `actual_outcome_rate`.

Mốc v8 lấy trên toàn bộ mẫu H1 gồm cả STOP trong 200 lần cập nhật cuối (45.161–45.360). Tỷ lệ horizon là 49,32%, non_greedy 50,03% và terminal 0,65%. Trung bình mỗi trace có 11,48 quyết định H1 và đi qua 0,3802 ranh giới slot. So cùng cửa sổ cuối và cùng mẫu số ở v8.2.

Ghi phân phối slot bắt đầu của mẫu H1 được đưa vào replay và mẫu được lấy ra để học theo các khoảng 0–9, 10–19, 20–29, 30–39 và 40–49. Đối chiếu với số quyết định thật của từng khoảng. Replay 1.000 mẫu đầu chỉ chứa slot 0–3 trong phép thử λ. Chưa có bằng chứng buffer đầy đủ của v8 cũng bị lệch như vậy. Chỉ thử phân tầng ở thí nghiệm riêng nếu các slot muộn thiếu đại diện.

## 4. Thay đổi 3 — Giảm dần learning rate

Giữ learning rate gốc trong warm-up và nửa đầu giai đoạn học chung, sau đó giảm tuyến tính đến hết phiên. Với 200 episode và 8 episode warm-up, mốc bắt đầu giảm là 8 + 192 / 2 = 104.

| Episode | Hệ số nhân | Encoder | H1, L1 |
|---|---:|---:|---:|
| 1–104 | 1 | 1e-4 | 3e-4 |
| 105–200 | giảm tuyến tính 1 → 0,1 | 1e-4 → 1e-5 | 3e-4 → 3e-5 |

Đặt learning rate sau khi nạp optimizer và trước mỗi batch. Với lịch chuẩn, batch cuối bắt đầu tại `completed = 192`. Để giảm ngay sau mốc bắt đầu và đạt đúng 0,1 ở batch cuối, dùng số episode dự kiến hoàn thành ở cuối batch để xác định hệ số. Tính các mốc từ `episodes` và `warmup`, không viết cứng, để lượt train thử ngắn cũng chạy qua đoạn giảm.

```python
decay_start = warmup + (episodes - warmup) / 2      # 104 với lịch chuẩn
decay_length = episodes - decay_start               # 96 với lịch chuẩn
progress = min(1.0, max(0.0, (completed + batch_episodes - decay_start) / decay_length))
factor = 1.0 - 0.9 * progress
lr_encoder = 1e-4 * factor
lr_h1 = lr_l1 = 3e-4 * factor
```

Với lịch chuẩn, batch 97–104 dùng hệ số 1, batch 105–112 dùng 0,925 và batch 193–200 dùng 0,1. Tính từ learning rate gốc để tránh nhân lũy tiến. Ghi learning rate thực tế của từng nhóm tham số cùng ε.

**Rủi ro:** Q của v8 vẫn đang giảm ở episode 200. Learning rate thấp có thể làm Q hội tụ chậm hơn. Theo dõi Q và TD error cùng với AR.

## 5. Phạm vi sửa code

| File | Nội dung |
|---|---|
| [features.py](../features.py) | Trả thêm S bên cạnh C |
| [model.py](../model.py) | Prior theo u, phiên bản mới, tham số luật trong checkpoint |
| [collector.py](../collector.py) | Hai nguồn khám phá, heuristic theo luật mới, chế độ đánh giá luật mới |
| [replay.py](../replay.py) | Lưu nguồn từng cấp và dấu kết thúc request để nhận diện cả kết quả thất bại |
| [learner.py](../learner.py) | Tính thống kê trace theo nguồn, phân phối mẫu và learning rate từng nhóm |
| [train.py](../train.py) | Lịch ε và learning rate, log, validation, lưu checkpoint và resume |
| [h1_metrics.py](../h1_metrics.py) | Đo phạm vi lựa chọn, mức trùng theo S, STOP theo C và chênh lệch theo cặp |
| [compare.py](../compare.py) | Đọc đúng luật theo checkpoint, phân nhóm theo `(version, gamma, seed)` để v8 và v8.2 cùng seed không trùng khóa. Ghép cặp giữa phiên bản theo gamma, seed và trace. |
| Test mới `test_v82.py` | Các kiểm tra ở mục 6 |
| [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), [RESIDUAL_H1.md](RESIDUAL_H1.md) | Cập nhật đặc tả sau khi code được duyệt |

**Tương thích.** Ghi `version = 82` trong checkpoint. V7 và v8 vẫn đọc, đánh giá và so sánh được với cách tính cũ. Từ chối resume v8 vào v8.2. Kết quả `runs/v8-g1-s1` giữ nguyên. Tên v9 vẫn dành cho hướng PPO.

Code hiện tại so sánh trực tiếp `version == 8` ở nhiều chỗ, gồm lớp Advantage không bias, prior, đọc tham số từ checkpoint và bật bộ đo H1. Rà lại toàn bộ các chỗ này để v8.2 không mất prior hoặc chỉ số một cách âm thầm. [sweep_h1.py](../sweep_h1.py) vẫn chỉ nhận checkpoint v8.

## 6. Kiểm tra trước khi train dài

1. Toàn bộ test hiện có vẫn đạt.
2. Đánh giá lại `best.pt` của v8 trên validation cho đúng 20.698 request được nhận.
3. Khi residual bằng 0, sai khác với luật mới tối đa 1/1.000 trên dữ liệu thường. Riêng bộ kiểm tra min C đúng 0,20 yêu cầu 0 STOP sai trước và sau dueling. Kiểm tra cả hai giá trị float32 liền kề ngưỡng và trường hợp nhiều request cùng min S.
4. Giới hạn 0,04 và khoảng STOP 0,16–0,24 được giữ với residual ngẫu nhiên.
5. Trong học chung, tối đa một cấp khám phá và nguồn L1 giữ nguyên cả request. Đối chiếu tần suất bốc với năm xác suất mục 3.2 trước STOP, kiểm tra cả trường hợp không thực thi L1. Warm-up dùng nguồn chung 80/20 và tắt STOP.
6. Resume cho cùng learning rate và ε như khi chạy liền mạch.
7. Một lượt train thử ngắn trên GPU chạy qua warm-up, học chung, đoạn giảm learning rate, validation, lưu và resume. Đối chiếu V3 với VR ngay sau warm-up. Kiểm tra trường hợp hòa, hàng đệm, không có request eligible và min C sát 0,20.
8. Kiểm tra trace có STOP, DP hủy, request thất bại với reward 0 và bootstrap ở request sau. Khi H1 khám phá và có bước L1, không được cắt do L1 khám phá trong chính request đó.
9. Kiểm tra tổng số mẫu của năm khoảng slot bằng số mẫu đã ghi nhận. Kiểm tra hệ số learning rate ở batch 97–104, 105–112 và 193–200 với lịch chuẩn, và với một lịch ngắn hơn.
10. Tạo tình huống V2, VR và V3 đạt đỉnh ở các mốc khác nhau. Kiểm tra ba file best, mốc hòa và khả năng resume giữ đúng các cực đại.
11. Checkpoint `version = 82` khi nạp lại cho đúng prior mới, lớp Advantage không bias, tham số luật và bộ đo H1. Checkpoint v7 và v8 cho cùng Q như trước khi sửa code.
12. Resume bị từ chối khi thư mục đầu ra đã có mốc mới hơn checkpoint, và chạy được khi chọn thư mục mới.
13. Resume episode 120 sang thư mục mới khi best V3 ở 96. Dù các mốc sau không cải thiện, best V3 phải giữ đúng trọng số ở 96. Kiểm tra cả V2 và VR, trường hợp chưa validation, hash sai và file best thuộc tương lai.
14. Tạo trace có 16 H1 nhưng bị cắt ở L1 cuối. Đối chiếu riêng số H1, số request đã giải quyết, lý do cắt và hai mẫu số có hoặc không STOP. Thử dấu kết quả đúng ở điểm bootstrap và DP hủy trước bước L1 đầu tiên.
15. Kiểm tra tỷ lệ đổi thứ tự khi có 0, 1 và nhiều ứng viên, khi STOP và khi mẫu số rỗng. Kiểm tra tổng ba tỷ lệ lý do kết thúc bằng 1 trên tập H1 không rỗng.
16. Kiểm tra phép phân rã AR ở mục 7.1, trường hợp thắng 4/6 nhưng trung bình âm, hòa ở một mốc, thiếu mốc và hai phiên bản trùng seed.

## 7. Đánh giá

Validation ở episode 8, mỗi 24 episode và khi kết thúc, trên đủ 50 slot. Mỗi mốc đo ba chế độ với cùng L1.

| Chế độ | Chọn request | STOP | Dùng để |
|---|---|---|---|
| V2 | Small-first theo C | min C > 0,20 | So L1 với v8 |
| **VR** | Luật mới theo S | min C > 0,20 | Đo lợi ích của luật mới |
| V3 | H1 học được | H1 học được | Kết quả của model |

V1 (Small-first không STOP) vẫn dùng được khi đánh giá riêng. Bỏ V1 khỏi validation định kỳ để giữ ba lượt đo mỗi mốc. Báo cáo AR gộp trên đủ 50 slot và AR từ slot 20–49, giữ nguyên trạng thái mạng sau 20 slot đầu.

### 7.1. Tách đóng góp tại cùng checkpoint

| Chênh lệch | Diễn giải |
|---|---|
| VR − V2 | Lợi ích của luật mới với cùng L1 và cùng điều kiện STOP |
| V3 − VR | Lợi ích của phần học thêm ở H1, gồm cả thay đổi thứ tự và STOP |
| V3 − V2 | Mức cải thiện tổng cộng so với luật cũ tại cùng checkpoint |

Mỗi cặp phải khớp seed traffic và số request. Ghi chênh lệch AR gộp theo điểm phần trăm, trung bình chênh lệch từng trace, sai số chuẩn theo cặp và số trace thắng, hòa, thua. Không lấy hiệu giữa hai giá trị tốt nhất từ hai checkpoint khác nhau để kết luận về H1. Đối với V2 và VR, không ghi đè score C bằng S khi tính STOP. Kiểm tra (V3 − V2) = (VR − V2) + (V3 − VR) trước làm tròn cho cùng seed, checkpoint, tập trace và cách tính AR. Tính sai số chuẩn trên chênh lệch từng trace bằng độ lệch chuẩn mẫu chia căn số trace.

### 7.2. Mốc đối chứng và quyết định tiếp tục

| Câu hỏi | Tiêu chí | Mốc v8 |
|---|---|---|
| Model có tốt hơn không? | Trung bình AR gộp V3 tại sáu mốc đạt ít nhất 51,10% | 50,603352% |
| L1 có ổn định hơn không? | Cả khoảng dao động và độ lệch chuẩn mẫu của V2 và VR đều nhỏ hơn mốc V2 v8 | V2 rộng 1,95486 điểm, độ lệch chuẩn 0,766345 điểm |
| Luật mới có giữ lợi ích không? | Trung bình VR − V2 > 0 và dương ít nhất 4/6 mốc | +0,20 ± 0,09 điểm tại episode 96 |
| H1 có vượt luật không? | Trung bình V3 − VR > 0 và dương ít nhất 4/6 mốc | V8 có V3 − V2 trung bình +0,080 điểm với luật đối chứng khác |

Sáu mốc là 96, 120, 144, 168, 192 và 200. Lấy một kết quả mỗi mốc thuộc nhánh train đã tiếp tục sau resume. Các mốc dùng lại cùng trace validation và có chung lịch sử học, nên không coi chúng là sáu phép thử độc lập. Theo dõi thêm mức trung bình V2 và VR để tránh kết luận tốt hơn chỉ vì dao động giảm trong khi AR thấp.

Tính AR gộp từng mốc bằng tổng số nhận chia tổng request của 16 trace. Mỗi mốc có cùng trọng số. So sánh số chưa làm tròn, hòa không tính thắng. Thiếu mốc thì chưa kết luận. Với mỗi chế độ, báo trung bình, khoảng dao động (max − min) và độ lệch chuẩn mẫu giữa sáu AR (chia 5 khi tính phương sai). V8 có V2 trung bình 50,52346%. V3 có khoảng dao động 2,194537 điểm và độ lệch chuẩn 0,816247 điểm. V8 chưa có chuỗi VR tương ứng nên dùng V2 làm tham chiếu cho VR.

Báo riêng checkpoint V3 có AR gộp cao nhất và AR slot 20–49 tại chính checkpoint đó. Mốc v8 ở episode 96 lần lượt là 51,6752% và 50,4885%.

L1 của v8.2 học cùng thứ tự mới, nên V2 có thể thấp đi dù L1 không kém hơn. Khi hai chỉ số trái ngược, ưu tiên VR để đánh giá L1 của v8.2.

Ngưỡng 51,10% là quy ước để quyết định chạy thêm seed, tương ứng mức tăng xấp xỉ 0,5 điểm so với v8. Đánh giá đóng góp của H1 riêng theo V3 − VR.

- Xem xét dừng nếu V3 thấp hơn VR quá 1 điểm ở hai mốc liên tiếp.
- Hai nhánh v8 từ cùng điểm resume lệch 0,64 điểm tại một mốc. Một quan sát chưa đủ ước lượng nhiễu. Lặp cấu hình cuối trên ít nhất ba seed và chạy v8 với cùng các seed để so theo cặp.
- Tập test đã được dùng để báo cáo v8. Không dùng nó để chọn tham số hoặc checkpoint cho v8.2.

### 7.3. Lưu checkpoint

| File | Mục đích |
|---|---|
| `best.pt` | AR gộp V3 cao nhất, dùng để báo cáo mô hình chính |
| `best_v2.pt`, `best_vr.pt` | Cực đại riêng của V2 và VR, phục vụ phân tích với L1 cố định |
| `ep_0008.pt` … `ep_0200.pt` | Trọng số tại cả 10 mốc validation, kèm cấu hình và AR ba chế độ |
| `warmup.pt`, `last.pt` | Mốc kết thúc warm-up trước reset Value và batch hoàn thành gần nhất |
| `resume.pt` | Khi bật `--full`, lưu replay, optimizer, RNG, model online và target, tiến độ, ba cực đại cùng bản sao trọng số tương ứng |

Xét cả episode 8, giữ checkpoint sớm hơn khi hòa. Lưu riêng kết quả từng trace theo mốc và chế độ. Không sao chép replay vào từng file trọng số. Nếu resume từ một mốc cũ hơn mốc đã ghi trong thư mục đầu ra, chương trình **từ chối chạy** và yêu cầu `--out` mới. Áp dụng cả khi phiên trước bị ngắt sau validation nhưng trước khi ghi `resume.pt`.

Mỗi cực đại trong `resume.pt` lưu chế độ, episode, AR, phiên bản, cấu hình, trọng số online và SHA-256 của trọng số theo cùng quy cách tuần tự hóa khi lưu và kiểm tra. Có thể dùng chung một bản trọng số nếu nhiều chế độ cùng đạt đỉnh tại một mốc. Không lồng replay hoặc checkpoint resume khác vào bản sao. Trước validation đầu tiên, cả ba cực đại để trống.

Khi tách nhánh, ghi `parent_run`, `resume_episode` và SHA-256 của file nguồn. Trước khi train tiếp, kiểm tra phiên bản, cấu hình, chế độ, hash và episode của từng cực đại phải ≤ mốc resume. Nếu thiếu bản sao đã ghi nhận hoặc sai hash, dừng trước khi ghi file. Sau khi tất cả hợp lệ, khôi phục từng file best qua file tạm và thay thế nguyên tử trong thư mục đích. Chỉ dùng trọng số trong checkpoint nguồn, bỏ qua các file best mới hơn ở nhánh cha. Khi tổng hợp sáu mốc, dùng lịch sử cha đến hết mốc resume và nhánh con từ mốc kế tiếp.

**Thời gian dự kiến** khoảng 8 giờ mỗi seed trên T550 theo phiên v8, gồm khoảng 6 giờ train và gần 2 giờ validation. Đo lại sau khi bổ sung log.

## 8. Quyết định cho phiên đầu tiên

| Thành phần | Quyết định |
|---|---|
| Prior | Số mũ holding tổng cộng 1,5, hệ số khan hiếm DC 0,5 theo kết quả chọn trên train. Giữ STOP theo min C. |
| Khám phá | Học chung bốc một lần tại H1 với xác suất ε, chia đều cho H1 hoặc L1. Warm-up dùng nguồn chung 80/20, tắt STOP. |
| Learning rate | Giảm tuyến tính từ giữa giai đoạn học chung (episode 104 với lịch chuẩn), kết thúc ở 0,1 lần mức đầu. |
| Replay và target | Giữ như v8, thêm thống kê mục 3 trước khi thay đổi thuật toán. |
| Validation | V2, VR, V3 trên 16 trace cố định. Chọn mô hình theo V3. |
| Sau seed 1 | Nếu V3 trung bình sáu mốc đạt từ 51,10%, chạy thêm seed để so theo cặp với v8. H1 vượt VR khi trung bình V3 − VR dương và thắng ít nhất 4/6 mốc. Nếu chưa đạt, kiểm tra độ dài trace, target dài hạn, phân phối replay và phạm vi lựa chọn. |

Gộp ba thay đổi để tiết kiệm thời gian. So sánh VR với V2 và V3 với VR tách được ảnh hưởng khi ra quyết định trên cùng checkpoint. Để quy thay đổi trong quá trình học của L1 cho riêng prior, khám phá hoặc learning rate, cần chạy đối chứng thay từng yếu tố.

Nếu V3 còn kém VR, dùng [thiết kế chẩn đoán H1](H1_LEARNING_SIGNAL.md) để giữ cố định L1, kiểm tra target dài hạn, nguồn khám phá và phân phối replay. Chỉ thử mô phỏng nhiều nhánh khi còn phương án tốt hơn trong phạm vi lựa chọn nhưng H1 chưa khai thác được.

## 9. Ngoài phạm vi

- PPO và học bắt chước (v9).
- Quét thêm λ, δ, số mũ thời gian giữ hoặc ngưỡng STOP.
- Xử lý NSF. V8 thua small-balance 0,30 điểm ở kịch bản này trên test. Muốn chỉnh cần tạo tập validation NSF riêng.
