# Đánh giá Residual H1 cho HRL-GATv2 v8

**Khuyến nghị** — Giữ E1 và L1 của [kiến trúc v7](ARCHITECTURE.md). Khởi tạo H1 theo Small-first + STOP ở ngưỡng 0,20 rồi học phần điều chỉnh cho từng hành động, **giới hạn cứng trong ±0,002** và kèm phạt L2 hệ số 1 trên đầu ra trước tanh. Không có giới hạn này, H1 rời quy tắc khởi tạo sau khoảng 50–100 lần cập nhật (mục 2.3). Tiêu chí chính là H1 có vượt quy tắc khởi tạo khi cả hai dùng **cùng L1, cùng checkpoint và cùng trace** hay không.

Đây là đặc tả v8. Kết quả đủ 200 episode trong tài liệu thuộc v7, seed mô hình 1, gamma 1, trên 16 trace validation Cogent Hard rate 50 của [dataset v1](DATASETS.md), tổng cộng 40.054 request. Riêng mục 2.3 dùng các phép train ngắn của v8 trên bản sao mã nguồn, tối đa khoảng 480 lần cập nhật. Chưa có kết quả train v8 đầy đủ hoặc đánh giá mô hình trên tập test.

## 1. Vì sao ưu tiên sửa thứ tự chọn request?

### 1.1. Diễn biến trong phiên train v7

Số liệu lấy từ [log train g1-s1](../runs/g1-s1/metrics.jsonl). AR được tính bằng tổng số request được nhận chia tổng số request đến. Cột chênh lệch lấy AR của H1 + L1 trừ AR của Small-first + L1, tính trên số liệu trước khi làm tròn.

| Episode | Small-first + L1, tắt STOP | H1 + L1, STOP học được | Chênh lệch (điểm %) | Request bị bỏ do STOP |
|---:|---:|---:|---:|---:|
| 8 | 47,47% | — | — | — |
| 40 | 47,58% | 41,42% | −6,15 | 9.757 |
| 80 | 44,44% | 42,50% | −1,94 | 4.463 |
| 120 | 47,26% | 42,55% | −4,70 | 1.909 |
| 160 | 43,88% | 40,93% | −2,94 | 14.642 |
| 200 | 48,16% | 42,82% | −5,33 | 6.894 |

H1 thua Small-first ở cả năm lần đánh giá chung. Tại episode 200, H1 + L1 nhận 17.153 request, ít hơn 2.136 request so với Small-first + L1 và thua trên cả 16 trace. Hai chế độ khác nhau ở cả thứ tự và quyền STOP, vì vậy cần tách hai yếu tố này.

### 1.2. Tách ảnh hưởng của thứ tự và STOP

Bảng dưới dùng kết quả đo bổ sung do người thực nghiệm cung cấp trên checkpoint episode 200. Các phép đổi riêng ordering và STOP chưa được chạy lại độc lập trong lần rà soát này.

| Thứ tự | STOP | AR | Chênh lệch so với H1 gốc (điểm %) |
|---|---|---:|---:|
| H1 | H1 | 42,82% | — |
| H1 | Tắt | 43,56% | +0,74 |
| Small-first | Tắt | 48,16% | +5,34 |
| Small-first | H1 | 48,33% | +5,51 |
| Small-first | Ngưỡng 0,20 | **49,66%** | **+6,84** |

- Khi cùng tắt STOP, đổi thứ tự từ H1 sang Small-first tăng **4,60 điểm phần trăm**. H1 chỉ chọn request nhỏ nhất trong khoảng 16% quyết định. Score của request được chọn trung bình gấp khoảng 3 lần score nhỏ nhất.
- Khi giữ Small-first, STOP học được tăng 0,17 điểm phần trăm, còn STOP theo ngưỡng tăng 1,50 điểm. Khi giữ thứ tự H1, tắt STOP tăng 0,74 điểm. Tác động của STOP phụ thuộc vào thứ tự.
- Với cùng Small-first + STOP 0,20, L1 đạt 49,66%, vượt Load Balancing 48,93% khoảng 0,73 điểm và thắng 15/16 trace. Phần cải thiện này cho thấy đóng góp của L1 trong cấu hình đã đo.

Các kết quả ủng hộ việc ưu tiên sửa thứ tự. Chúng chưa cho biết mức cải thiện có lặp lại trên seed khác hoặc topology khác hay không.

## 2. Cơ chế Residual H1

### 2.1. Điểm ưu tiên

Mỗi request được nhận đóng góp một đơn vị reward. Trên mạng quá tải, ưu tiên request nhỏ và có holding ngắn có thể dành tài nguyên cho nhiều request tiếp theo. Hàm `requests` trong [features.py](../features.py) đã tính score cho request i theo công thức

```text
C_i = holding_i × Σ_r (tổng nhu cầu của chuỗi i ở tài nguyên r / tổng dung lượng r)
r ∈ {CPU, RAM, HDD}
```

Score thấp được ưu tiên. Score này chưa mô tả đầy đủ băng thông, phân mảnh tài nguyên, số DC khả thi hay độ chặt của deadline. H1 có thể dùng E1, cross-attention và cận DP để học khi nào nên đổi thứ tự hoặc dừng sớm hơn hay muộn hơn quy tắc gốc.

### 2.2. Ghép điểm ưu tiên vào Dueling DDQN

Giữ encoder, self-attention, cross-attention, token STOP và Value Head hiện tại. Cộng điểm ưu tiên cố định vào đầu ra Advantage trước khi trừ trung bình trên các hành động hợp lệ.

```text
prior(i)    = α × (τ − min(C_i, c_max))
prior(STOP) = 0
residual(a) = δ × tanh(A_θ(s,a) / δ)
A(s,a)      = residual(a) + prior(a)
Q(s,a)      = V(s) + A(s,a) − mean_{b ∈ valid(s)} A(s,b)
```

Chọn α = 0,1, τ = 0,20, c_max = 0,60 và δ = 0,002. Reward và mục tiêu AR giữ nguyên. Trong [model.py](../model.py), thay đổi dự kiến ở lớp `H1` như sau.

```python
# Lớp cuối Advantage H1 v8, giữ nguyên hai lớp trước
self.advantage[-1] = nn.Linear(64, 1, bias=False)
nn.init.zeros_(self.advantage[-1].weight)

# H1.forward, trước khi trả về q, real, score
prior = F.pad(0.1 * (0.20 - score.clamp_max(0.60)), (0, 1))
raw = self.advantage(fused).squeeze(-1)
residual = 0.002 * torch.tanh(raw / 0.002)
q = dueling(value, residual + prior, mask)
```

| Score | Prior |
|---:|---:|
| 0,02 | +0,018 |
| 0,05 | +0,015 |
| 0,10 | +0,010 |
| 0,15 | +0,005 |
| 0,20 | 0 |
| STOP | 0 |
| 0,30 | −0,010 |
| ≥ 0,60 | −0,040 |

**Phạm vi H1 được phép thay đổi.** Các giới hạn sau áp dụng cho hành động greedy trước khi khám phá. Random vẫn được chọn bất kỳ hành động hợp lệ nào. Hai residual chênh nhau tối đa 2δ = 0,004, tương đương 2δ/α = 0,04 về score.

- Request được chọn có score không quá score nhỏ nhất cộng 0,04.
- Nếu score nhỏ nhất dưới 0,16, H1 không thể chọn STOP. Nếu trên 0,24, H1 luôn chọn STOP. Trong khoảng 0,16–0,24, H1 tự quyết định.

Với score không âm, chênh lệch Q giữa hai action hợp lệ tối đa 0,064, tương đương 3,2 request khi S = 50. Giới hạn có thể gây sai số TD ngay cả khi policy tốt. Dùng AR validation để chọn checkpoint.

Tỷ số δ/α quyết định phạm vi này, vì vậy tăng α và giảm δ có tác dụng tương tự lên thứ tự.

Khi residual bằng 0, phần Value và trung bình Advantage giống nhau giữa các hành động. H1 chọn request eligible có score nhỏ nhất nếu score đó không vượt 0,20. Nếu mọi score đều vượt ngưỡng, STOP thắng. Tại đúng 0,20, request đứng trước cột STOP nên được ưu tiên khi hòa. Cần kiểm tra thêm trường hợp gần ngưỡng do sai số số thực.

Trong [learner.py](../learner.py), warm-up chỉ tối ưu L1. L1 dùng token hàng đợi từ H1 nhưng không dùng đầu ra Advantage của H1 để tính loss warm-up. Khi chuyển sang học chung, `start_joint()` chỉ khởi tạo lại các Value Head và đồng bộ target. Nhờ đó, Advantage của H1 vẫn bắt đầu từ quy tắc đã chọn.

Theo phép thử trên bản sao do người thực nghiệm cung cấp, 4.463 quyết định đầu tiên khớp với heuristic, gồm 134 lần STOP. Khi kiểm tra gradient, cần xem trọng số lớp cuối. Sau tanh, bias chung có thể thay đổi chênh lệch giữa các action. Vì vậy v8 bỏ bias lớp cuối H1. Đạo hàm theo raw bằng `1 − tanh²(raw / δ)`. Với |raw| = 0,006 và δ = 0,002, đạo hàm chỉ còn khoảng 0,0099.

### 2.3. Rủi ro và cách theo dõi

**Phần học thêm không giới hạn sẽ lấn át prior.** Phép thử nạp `warmup.pt` của v7, đặt lớp cuối Advantage về 0, gọi `start_joint()` rồi học chung với epsilon 0,30 trên 8 trace train. Buffer bắt đầu rỗng, H1 được cập nhật khi có từ 300 mẫu. Bảng dưới ghi tỷ lệ H1 greedy chọn trùng Small-first + STOP.

| Cập nhật | Không giới hạn | LR của Advantage 1e-5 | Khóa Advantage 300 cập nhật đầu |
|---:|---:|---:|---:|
| 10 | 79% | 93% | 100% |
| 50 | 27% | 96% | 100% |
| 100 | 14% | 88% | 100% |
| 300 | 16% | 62% | 100% |
| 400 | 16% | 48% | 39% |
| 482–485 | 14% | 42% | 16% |

Sau 100 cập nhật, độ lệch chuẩn của phần học thêm khoảng 0,075, gấp 8 lần prior. Một batch 8 episode của v7 có khoảng 1.700 cập nhật, nên prior mất tác dụng ngay trong batch học chung đầu tiên. Giảm learning rate hoặc khóa tạm thời chỉ làm chậm hiện tượng này.

Nguyên nhân khả dĩ là Value Head vừa được khởi tạo lại nên TD error lớn (khoảng 0,12). Loss chỉ đi qua hành động đã chọn, nên một phần sai số chung của trạng thái bị dồn vào Advantage của hành động đó. Nguyên nhân này chưa được kiểm chứng riêng.

**So sánh cách giữ ổn định.** Mỗi biến thể học 200 cập nhật rồi được đo trên 20 slot đầu của 16 trace validation. V2 và V3 được định nghĩa ở mục 4 và dùng cùng trọng số.

| Biến thể | Trùng quy tắc | AR V2 | AR V3 | V3 − V2 (điểm %) | Sai số chuẩn | Số trace V3 thắng |
|---|---:|---:|---:|---:|---:|---:|
| Không giới hạn | 22% | 46,09% | 42,88% | −3,18 | 0,37 | 0/16 |
| Giới hạn δ = 0,005 | 88% | 43,69% | 44,15% | +0,48 | 0,22 | 11/16 |
| **Giới hạn δ = 0,002** | 94% | 48,45% | 49,32% | **+0,87** | 0,22 | 13/16 |
| Phạt L2 trên phần học thêm | 97% | 50,03% | **50,43%** | +0,40 | 0,16 | 11/16 |

- Chọn δ = 0,002 vì chênh lệch V3 − V2 cao nhất trong bốn biến thể và giới hạn được bảo đảm suốt quá trình train.
- Biến thể phạt L2 trong bảng không dùng tanh và cộng `10 × Σ_a A_θ(s,a)²`, lấy trung bình theo batch, vào loss H1. Biến thể này có AR V3 cao nhất, nhưng phần học thêm chỉ khoảng 0,0001 nên H1 gần như giữ nguyên quy tắc.
- V2 khác nhau giữa các biến thể dù cùng quy tắc chọn request. Loss H1 cũng cập nhật encoder dùng chung, nên có thể ảnh hưởng đến L1.
- Đây là một seed, train rất ngắn và chỉ đo 20 slot đầu. Không so trực tiếp các AR này với 48,93% hoặc 49,66% của cả episode. Phép thử chưa cho biết mức cải thiện có duy trì sau 200 episode hay không.

**Chỉ dùng tanh thì residual bão hòa.** Phép thử tiếp theo dùng mã v8 (lớp cuối không bias), nạp `warmup.pt` của v7 và học chung khoảng 887 cập nhật ở rate 50. Các chỉ số bão hòa lấy ở mốc 800 cập nhật, AR đo trên đủ 50 slot của 16 trace validation.

| λ của phạt L2 | Action bão hòa | Đạo hàm qua tanh | AR V2 | AR V3 | V3 − V2 trung bình (điểm %) | Sai số chuẩn | Số trace V3 thắng |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 99,9% | 0,001 | 47,65% | 47,54% | −0,11 | 0,10 | 5/16 |
| **1** | 0% | 0,985 | 46,39% | 46,61% | **+0,23** | 0,10 | 12/16 |

Không có phạt L2, gần như mọi action bão hòa từ khoảng 100 cập nhật. H1 khi đó chủ yếu dịch ngưỡng STOP và hầu như không còn gradient để học thứ tự. v8 dùng cả hai cơ chế

```text
L_H1 = mean SmoothL1(Q, Y) + λ × mean_s Σ_{a ∈ valid(s)} A_θ(s,a)²,   λ = 1
```

Bằng chứng còn hạn chế. Đây là một seed và 887 cập nhật. AR V3 tuyệt đối khi λ = 1 thấp hơn khi λ = 0. Lý do chọn λ = 1 là giữ được khả năng học của H1, chưa phải AR cao hơn.

**V2 giảm khi bắt đầu học chung.** Với trọng số ngay sau warm-up, V2 đạt 49,62%. Sau khoảng 887 cập nhật học chung, V2 còn 46,39–47,65% ở cả hai biến thể. Quy tắc chọn request không đổi nên phần giảm nằm ở L1 hoặc encoder. So V2 ở từng mốc với V2 sau warm-up để biết L1 có hồi phục hay không.

| Chỉ số đề xuất | Cách tính hoặc mục đích |
|---|---|
| `small_first_match_rate` | Trong các lần chọn request, tỷ lệ chọn đúng request có score nhỏ nhất theo quy tắc phá hòa |
| `selected_score_ratio` | Trung bình score đã chọn chia score nhỏ nhất, bỏ qua mẫu có mẫu số bằng 0 |
| `prior_advantage_std` | Độ lệch chuẩn prior trên các action hợp lệ trong từng trạng thái, sau đó lấy trung bình |
| `residual_advantage_std` | Tính tương tự cho phần mạng học để so với prior |
| `raw_advantage_std`, `raw_advantage_abs_mean` | Độ phân tán theo trạng thái và độ lớn trung bình trước tanh |
| `residual_grad_mean`, `stop_saturation` | Trung bình đạo hàm tanh đã tính cả hệ số δ và tỷ lệ STOP bão hòa |
| `residual_saturation` | Tỷ lệ action hợp lệ có trị tuyệt đối residual trên 0,95 δ. Tỷ lệ cao cho thấy tanh bão hòa và gradient gần 0 |
| `stop_agreement_rate` | Tỷ lệ quyết định STOP hoặc tiếp tục trùng quy tắc ngưỡng trên cùng trạng thái |
| `stop_dropped_ratio` | Số request bị bỏ do STOP chia tổng request đến |

**Tương thích checkpoint.** Cộng prior không đổi kích thước tensor nên checkpoint cũ có thể load thành công nhưng sinh hành động khác. Lưu phiên bản v8 và các tham số `prior_alpha`, `prior_threshold`, `prior_clip`, `residual_bound`, `residual_l2`. Tắt cả prior và tanh khi đánh giá v7. Từ chối resume v7 vào v8. Đồng bộ cách tính prior và residual giữa online, target, collector, DDQN và inference qua cùng hàm forward. Cập nhật cả kiểm tra phiên bản trong [compare.py](../compare.py).

**Khả năng chuyển topology.** Ngưỡng 0,20 được chọn trên Cogent Hard. Theo kết quả thăm dò đã cung cấp, STOP này kém hơn tắt STOP trên NSF. Cần khóa quy tắc trước khi chạy test mở rộng và tránh chọn lại ngưỡng bằng kết quả test.

## 3. Lịch khám phá và cấu hình train

Giữ warm-up 8 episode với 80% heuristic và 20% ngẫu nhiên. Trong giai đoạn học chung, đề xuất đổi lịch ở [train.py](../train.py).

```python
progress = max(0, completed - cfg.warmup) / max(1, (cfg.episodes - cfg.warmup) * 0.6)
epsilon = max(0.05, 0.30 - 0.25 * progress)
```

| Episode đã hoàn thành trước batch | Epsilon v7 | Epsilon v8 |
|---:|---:|---:|
| 8 | 1,000 | 0,300 |
| 24 | 0,736 | 0,265 |
| 40 | 0,472 | 0,231 |
| 56 | 0,208 | 0,196 |
| 72 | 0,050 | 0,161 |
| 96 | 0,050 | 0,109 |
| 120 | 0,050 | 0,057 |
| 128 trở đi | 0,050 | 0,050 |

Ở đầu joint training, 70% quyết định dùng greedy, 15% dùng heuristic và 15% ngẫu nhiên. Trước khi trọng số thay đổi, hai nguồn đầu cùng chọn theo prior của H1. Trong [collector.py](../collector.py), nguồn khám phá được chọn một lần cho cả request và L1 dùng lại nguồn đó. Vì thế lịch mới ảnh hưởng đến cả hai cấp. Nguồn ngẫu nhiên của H1 có thể bốc trúng STOP và bỏ phần còn lại của slot. Trong batch học chung đầu tiên của v7, việc này xảy ra 272 lần trên 400 slot. Tiếp tục ghi `stop_random` để theo dõi. Giữ gamma 1 giúp so sánh với v7, nhưng chỉ riêng chênh lệch giữa hai phiên train chưa tách được tác động của prior, giới hạn residual và epsilon.

| Tham số | Đề xuất v8 |
|---|---|
| Encoder và L1 | Giữ Edge-aware GATv2 và Masked DDQN |
| H1 | Cross-attention Dueling DDQN với residual và prior cố định |
| α / ngưỡng STOP / giới hạn score / δ | 0,1 / 0,20 / 0,60 / 0,002 |
| Phạt L2 trên đầu ra trước tanh | 1 |
| Dataset | v1, Cogent Hard, rate 50, 50 slot |
| Seed mô hình / gamma | 1 / 1 |
| Ngân sách | 200 episode, gồm 8 warm-up |
| Train envs / eval envs / minibatch | 8 / 16 / 64 |
| Validation | Sau warm-up, mỗi 24 episode và khi kết thúc |
| Thư mục mới | `runs/v8-g1-s1`, train từ đầu |

## 4. Đánh giá trên cùng checkpoint

Đo ở episode **8, 24, 48, 72, 96, 120, 144, 168, 192 và 200**. Mỗi lần dùng cùng 16 trace validation, L1 greedy, giữ nguyên cách tạo token hàng đợi và chỉ thay cách chọn request cùng STOP.

| Chế độ | Thứ tự | STOP | Mục đích |
|---|---|---|---|
| V1 | Small-first | Tắt | Theo dõi L1 với thứ tự cố định |
| V2 | Small-first | Ngưỡng 0,20 | Đo L1 kết hợp quy tắc khởi tạo đầy đủ |
| V3 | Residual H1 | Học được | Đo hệ thống hoàn chỉnh |

**Đóng góp của H1** được tính bằng `100 × (AR_V3 − AR_V2)` điểm phần trăm khi AR nằm trong khoảng 0–1. Báo cáo thêm AR từ slot 20, số trace thắng, trung bình và sai số chuẩn của chênh lệch theo cặp seed traffic. Chọn checkpoint theo AR validation gộp của V3 và báo cáo V1, V2 tại chính checkpoint đó. Mốc episode 8 cũng được xét khi chọn `best.pt`. Nếu mốc này thắng, kết luận là học chung chưa cải thiện mô hình. Lưu riêng mốc warm-up để kiểm tra khả năng khởi tạo.

### Tiêu chí quyết định

| Thời điểm | Kiểm tra | Hành động nếu kết quả thấp |
|---|---|---|
| Sau warm-up | V3 lệch quy tắc không quá 0,1% quyết định (tối thiểu cho phép 1). Chênh AR trên 0,1 điểm chỉ cảnh báo. Checkpoint được lưu trước khi kiểm tra | Kiểm tra mask, phá hòa, prior, sai số số thực và trọng số Advantage |
| Mọi mốc, chỉ xét argmax greedy trước khám phá | Trị tuyệt đối residual không quá δ, score đã chọn không quá score nhỏ nhất cộng 0,04 (cho phép sai số số thực) | Dừng run và sửa code vì giới hạn không hoạt động |
| Episode 24 | V3 không thấp hơn V2 quá 1 điểm phần trăm, theo dõi `small_first_match_rate` và `residual_saturation` | Đối chiếu độ phân tán residual và prior. Nếu `saturation` trong `updates.jsonl` tăng cao, tăng `--residual-l2` trong run mới |
| Episode 48–72 | V3 không thấp hơn V2 cùng checkpoint quá 1 điểm phần trăm | Nếu chênh lệch kéo dài trong khi V2 ổn định, tăng phạt L2 nếu tanh bão hòa kéo dài, cân nhắc δ = 0,001 nếu cần thu hẹp phạm vi quyết định |
| Episode 96–144 | V3 thu hẹp khoảng cách hoặc vượt V2 | Nếu cả V2 và V3 cùng giảm, kiểm tra L1 và encoder dùng chung |
| Episode 200 và checkpoint được chọn | V3 vượt V2, đồng thời đối chiếu các mốc 48,93% và 49,66% | Nếu V3 chưa vượt V2, chưa có bằng chứng H1 tạo thêm giá trị |

Ví dụ, V2 đạt 49,5% và V3 đạt 46,0% gợi ý cần kiểm tra H1. Nếu V2 đạt 45,0% và V3 đạt 45,2%, cần xem xét phần chung của hai chế độ trước khi chỉnh δ. Nếu V2 đạt 49,5% và V3 đạt 50,1%, phần học thêm đóng góp 0,6 điểm trên lần đo đó.

### Chi phí dự kiến trên NVIDIA T550

Ở v7, một lượt đo Small-first + L1 mất khoảng 224 giây, H1 + L1 mất khoảng 195–206 giây. Lấy trung bình 3,5 phút mỗi chế độ, v7 có 11 lượt đo, khoảng 39 phút. V8 có 30 lượt đo, khoảng 105 phút. Chi phí tăng ước tính **66 phút**, đưa tổng thời gian từ 6 giờ 21 phút lên khoảng **7–8 giờ** nếu tốc độ train tương đương. Thời gian thực tế còn phụ thuộc số lần STOP và số bước placement. Mặc định đo tuần tự để giữ độc lập ba chế độ. Có thể giảm chi phí bằng cách chạy V1, V2 và V3 chung một batch 48 hàng, mỗi hàng dùng một chế độ. Mức tiết kiệm cần được đo khi triển khai.

### Kiểm tra triển khai v8

Phép so V3 với V2 trên đủ 16 trace, dùng trọng số sau warm-up, lệch 1 trong 23.242 quyết định do hai score gần bằng nhau ở float32. AR là 49,63% và 49,62%. Vì vậy bước kiểm tra sau warm-up không đòi khớp tuyệt đối.

Kết quả dưới đây được đo trước khi thêm phạt L2.

Lượt kiểm tra CUDA trong `runs/check-v8` dùng 4 episode, 2 warm-up, 3 slot, rate 5, 2 trace validation tạm. Sau warm-up, V3 khớp V2. Hai mốc V3 hòa nhau nên `best.pt` giữ mốc warm-up. Tại mốc cuối, `residual_saturation` đạt 77,14% trên các action hợp lệ của 24 quyết định H1 và `residual_grad_mean` đạt 0,248. Mẫu nhỏ và tải thấp chỉ dùng để kiểm tra luồng chương trình. Theo dõi lại các chỉ số này ở rate 50, cùng V3 − V2 trước khi cân nhắc thay đổi δ.

## 5. Cách đọc kết quả cuối cùng

1. **48,93%** là AR của baseline Small-first + Load Balancing + STOP trên validation.
2. **49,66%** là AR đã đo của v7 khi dùng Small-first + L1 + STOP 0,20.
3. **V3 so với V2 cùng checkpoint** cho biết H1 học thêm được gì so với quy tắc đã đưa vào mô hình.

Ưu tiên phép so sánh thứ ba khi đánh giá đóng góp của H1. Một seed trên validation chỉ đủ để quyết định bước thử nghiệm tiếp theo. Trước khi kết luận về khả năng tổng quát hóa, cần kiểm tra độ ổn định giữa các seed mô hình, khóa cấu hình và checkpoint rồi mới đánh giá trên các tập test đã đóng băng.
