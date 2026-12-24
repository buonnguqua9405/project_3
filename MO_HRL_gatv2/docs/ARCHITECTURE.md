# HRL-GATv2 v8 — Tối đa hóa tỷ lệ chấp nhận SFC

**Kiến trúc chốt ngày 23/12/2026** gồm E1 mã hóa mạng, H1 chọn request hoặc STOP và L1 chọn cặp DC–path. Cả hai cấp học bằng Dueling Double DQN. Mục 6 ghi kết quả heuristic trên [môi trường Dense](../env/). Xem [hướng dẫn chạy mô hình](README.md). Xem [Residual H1](RESIDUAL_H1.md) để biết kết quả v7 và tiêu chí đánh giá v8.

## 1. Mục tiêu và luồng quyết định

**Mục tiêu duy nhất là tối đa hóa tỷ lệ chấp nhận request (Acceptance Rate, AR).** Mỗi SFC có 1–5 chức năng mạng (VNF) theo thứ tự. Agent cấp cao (HL) chọn request trong slot hiện tại hoặc STOP để kết thúc phục vụ slot đó. Agent cấp thấp (LL) lần lượt chọn trung tâm dữ liệu (DC) và đường đi cho từng VNF, sau đó chọn đường tới đích.

Với episode e, Nₑ là tổng request đến, bao gồm cả request bế tắc ngay sau select. Aₑ là số request commit thành công. ARₑ = Aₑ / Nₑ. Chỉ số chính là **AR gộp = Σ Aₑ / Σ Nₑ**. Mỗi request có trọng số bằng nhau. Episode rỗng đóng góp 0 vào cả tử và mẫu. Nếu toàn bộ tập rỗng, AR không xác định và bỏ lượt chọn checkpoint đó.

Dùng trực tiếp reward vô hướng của GPUEnvironment. Commit nhận 1, abort và mọi bước trung gian nhận 0. Không thưởng theo VNF, không trừ chi phí hoặc delay. SLA và dung lượng vẫn là ràng buộc cứng qua action mask. Với cùng tập traffic, mẫu số độc lập với chính sách nên tối đa tổng reward không chiết khấu tương đương tối đa AR gộp. Không đưa số arrival tương lai vào state.

```mermaid
flowchart TD
    E[GPUEnvironment] --> G[E1 · GATv2 cập nhật node và link]
    Q[Hàng đợi trong slot] --> F[DP cho mọi request đang chờ]
    G --> H[H1 · Self-attention và cross-attention SFC–DC]
    F -->|Mask và slack| H
    F -->|Chắc chắn thất bại| C[Collector xử lý, không ghi replay]
    H -->|SFC| S[Chọn một SFC]
    H -->|STOP| X[Collector hủy phần còn lại của slot]
    X --> E
    C --> E
    S --> D[DP theo tài nguyên hiện tại]
    G --> L[L1 · Dueling DDQN cho DC và path]
    H -->|Ngữ cảnh hàng đợi| L
    D -->|Bế tắc| R
    L --> T[Đặt VNF hoặc đi tới đích]
    T -->|Đã đặt VNF| D
    T -->|Hoàn thành hoặc bế tắc| R[Special · commit 1 hoặc abort 0]
    R --> E
```

Sau mỗi bước LL, tính lại đặc trưng động và embedding E1 từ tài nguyên mới. Giữ request đã chọn cho tới khi có kết quả. HL chỉ được chọn lại sau khi hoàn tất request và tiến qua các slot trống.

## 2. Hợp đồng với môi trường

Nguồn dữ liệu là [gpu_topology.py](../env/gpu_topology.py), [request_gen.py](../env/request_gen.py) và [env_schema.py](../env/env_schema.py). Mỗi batch dùng một topology và B bản sao độc lập. Ký hiệu N là số node, D số DC, E số link vật lý, K số đường tối đa mỗi cặp, W số request tối đa trong một slot của batch, H số hop tối đa sau padding.

| Topology | N | D | E | K | Context | Observation gốc | Action LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cogent Uniform | 104 | 31 | 232 | 5 | 335 | 359 | 161 |
| CONUS Uniform | 75 | 22 | 198 | 5 | 274 | 298 | 116 |
| NSF Rural | 14 | 5 | 42 | 5 | 67 | 91 | 31 |

Mỗi topology có Easy, Normal, Hard trong [env/data](../env/data/). Đọc kích thước từ tensor. Không dùng tên schema để suy ra mức tải vì ba file Cogent dùng chung nhãn schema cũ. Ghi nhận tên file, hash, dải bandwidth và seed khi chạy.

| API | Dữ liệu và quy tắc |
|---|---|
| `high_inputs()` | Trả context [B,3D+E+10], candidate bank [B,W,24] và pending [B,W]. Chỉ lấy quyết định HL trên hàng `ready()`. |
| `select(indices, valid)` | Chọn một request đang pending cho mỗi hàng hợp lệ. Request vẫn pending tới khi kết thúc. |
| `observation()` | Context nối 24 trường local hiện hành. Lấy 24 cột cuối cho LL. |
| `resource_calendar()` | [B,20,3D+E], tỷ lệ khả dụng đã tính các cam kết từ t tới t+19. Chưa trừ tài nguyên tạm, không chứa arrival tương lai. |
| `action_mask()` | Bool [B,A], A = (D+1)K+1. Áp dụng trước cả khám phá và khai thác. |
| `step(actions, mask)` | Trả reward chấp nhận 0/1 và cờ kết thúc **request**. Kết thúc episode lấy từ `env.done` sau khi tiến thời gian. |
| `advance_empty_slots()` | Gọi sau bước xử lý để những hàng hết việc tự chuyển slot và giải phóng tài nguyên đến hạn. |

### Vòng đời một request

1. Khi ready, collector lọc toàn bộ pending bằng DP theo mục 4.1. Lưu snapshot trước select. Chỉ gọi H1 trên hàng có ứng viên sau lọc.
2. Với mã hành động a < DK, lấy d = floor(a/K), k = a mod K. Node đích là `dc_nodes[d]`. Đi theo path k và đặt một VNF. Có thể đặt hai VNF liên tiếp cùng DC nếu mask cho phép.
3. Sau VNF cuối, a thuộc [DK, (D+1)K) chọn đường từ node hiện hành tới destination. **Đến đích chưa commit.**
4. Luôn khởi tạo môi trường với `optional_abort=True`. Chỉ collector phát mã `special = (D+1)K`. Khi complete=True, ưu tiên commit. Khi DP xác nhận bất khả thi, không còn hành động vật lý hoặc đang dọn slot sau STOP, abort ngay. L1 không được chọn special. Vì raw[:,−1] luôn đúng, phải xét complete và raw[:,:−1] riêng.
5. Commit chuyển tài nguyên tạm sang đang sử dụng, lên lịch trả tại t + holding. Abort xóa phần tạm. Cả hai loại request khỏi pending. Không retry. SLA giới hạn tổng độ trễ truyền và xử lý, holding quyết định thời gian chiếm tài nguyên.

Với batch không đồng bộ, chỉ ghi transition của quyết định thật, loại các bước do collector bắt buộc. Hàng inactive dùng chỉ số special làm giá trị đệm. Hàng HL chưa sẵn sàng dùng chỉ số 0 và valid=False. Không gọi argmax trên tập rỗng. Luôn tính lại mask sau thay đổi trạng thái, kể cả khi `debug=False`.

## 3. E1 — GATv2 cập nhật cả node và link

### 3.1. Ánh xạ topology

Đọc `metadata.edges` theo đúng thứ tự của `bandwidth`. Với mỗi link e = (u,v), tạo hai cung u→v và v→u cho truyền thông điệp. Hai cung đọc cùng một hàng tài nguyên e. Kích thước của đồ thị vật lý là `edge_index [2,2E]`, `edge_attr [B,2E,8]`. Khi ghép B đồ thị, cộng b(N+1) vào chỉ số node của hàng b và dùng batch index riêng để pooling.

Loại padding có ID E khỏi mọi phép thống kê. `path_indices[u,v,k,:]` chứa ID link, không phải ID node. Lấy delay của link e từ `path_delay[u,v,k]` với path tồn tại chỉ có một hop e. Đã kiểm tra điều kiện này trên 9 topology đi kèm. Với topology khác, báo lỗi nếu thiếu dữ liệu hoặc bổ sung delay ngay khi build. Cache chỉ số, delay và các trường tĩnh theo hash topology.

Thêm một node ảo riêng mỗi hàng, khởi tạo từ vector học được 64 chiều. Nối hai chiều với mọi node vật lý bằng loại cạnh ảo có embedding riêng 32 chiều. Các cạnh ảo chỉ truyền thông tin, không thuộc E, path, lịch tài nguyên hay action. Hai tầng cho phép thông tin từ một vùng mạng đi qua node ảo đến vùng khác. Không gộp các hàng batch vào cùng node ảo.

### 3.2. Đặc trưng node [B,N,25]

| Cột từ 0 | Nội dung | Cách tính |
|---|---|---|
| 0 | Là DC | 1 cho DC, 0 cho switch |
| 1–3 | Dung lượng CPU, RAM, HDD | Chia max từng loại trong topology |
| 4–6 | Tỷ lệ tài nguyên còn lại | (capacity − live_dc − temp_dc) / capacity |
| 7 | Bậc node | Degree / max degree, trước self-loop |
| 8–9 | Mean và min bandwidth khả dụng | Tính trên link vật lý kề node, dùng tỷ lệ |
| 10 | Mean delay link kề | Chia max delay link |
| 11 | Max utilization link kề | Tính cả phần tạm |
| 12 | Mean processing delay hợp lệ | Chỉ lấy phần tử hữu hạn theo DC, chia max hữu hạn |
| 13–24 | Tỷ lệ CPU, RAM, HDD dự kiến khả dụng | Theo thứ tự t+1, t+5, t+10, t+19, mỗi mốc 3 trường |

Điền 0 cho các trường riêng của DC trên switch, tập rỗng và trường không áp dụng. Dùng mẫu số tối thiểu 1e-8. Kiểm tra hữu hạn trước forward. Không đưa giá trị inf biểu thị host không hợp lệ vào mạng.


### 3.3. Đặc trưng link [B,E,8]

Đặt C = bandwidth, L = live_edge, T = temp_edge, chỉ lấy E cột đầu. Mỗi link có 8 giá trị theo thứ tự sau.

1. C / max(C).
2. (C − L − T) / C.
3. Delay / max delay link.
4. T / C.
5. Tỷ lệ bandwidth dự kiến khả dụng tại t+1.
6. Tỷ lệ bandwidth dự kiến khả dụng tại t+5.
7. Tỷ lệ bandwidth dự kiến khả dụng tại t+10.
8. Tỷ lệ bandwidth dự kiến khả dụng tại t+19.

Lấy các mốc từ `resource_calendar()`, tách 3D cột đầu cho DC và E cột cuối cho link. Lịch chỉ phản ánh cam kết đã có. Trong LL, giữ riêng trạng thái tạm hiện tại. Nếu tính dự báo sau commit ở mốc k, trừ phần tạm và phần tăng thêm của ứng viên đúng một lần khi k < holding. Không dùng arrival tương lai. Các chỉ số k luôn là độ lệch từ slot hiện tại.

### 3.4. Hai tầng truyền thông điệp

Chiếu node 25 → 64 và link 8 → 32. Mỗi tầng dùng 4 head, mỗi head 16 chiều, dropout 0. Cả hai phép cập nhật dùng biểu diễn đầu tầng. Với cung u → v và mỗi head, tính

```text
score_uv = aᵀ LeakyReLU(Wv h_v + Wu h_u + We e_uv)
alpha_uv = softmax theo các u đi vào v của score_uv
m_uv     = Wm concat(h_u, e_uv)
g_v      = concat_heads(sum_u alpha_uv × m_uv)
h'_v     = ELU(LayerNorm(h_v + g_v))
e'_uv    = LayerNorm(e_uv + MLP(concat(h_u+h_v, abs(h_u−h_v), e_uv)))
```

MLP cạnh vật lý có kích thước 160 → 64 → 32, GELU giữa hai lớp. Cập nhật một lần mỗi link vật lý rồi dùng chung kết quả cho cả hai chiều. Cạnh ảo dùng tham số riêng, không qua MLP vật lý. Cần lớp truyền thông điệp tùy chỉnh để edge feature đi vào cả trọng số attention lẫn vector message.

Chiếu node cuối 64 → 32. Ghép mean và max pooling trên N node vật lý thành graph embedding 64. Trả thêm node embedding [B,N,32] và link embedding [B,E,32]. Không lưu embedding qua các bước optimizer.

## 4. H1 — Chọn SFC bằng attention và Dueling Double DQN

### 4.1. Đầu vào và self-attention

**Lọc trước khi chọn.** Tại mỗi lần ready, tính DP mục 5.3 cho mọi request pending, bắt đầu tại source với toàn bộ chuỗi. Lấy slack_i = limit_i − J[1,source_i]. Xét cả đường từ source tới DC đầu và từ DC cuối đến destination. Dùng FP64 cho tổng delay của cận, không dùng mixed precision cho mask. Giữ request khi slack_i ≥ −1e−5 hoặc khi kết quả chưa xác định. Chỉ coi +∞ là bằng chứng bất khả thi khi thực sự không tồn tại chuyển tiếp. Nếu có NaN hoặc lỗi dữ liệu, báo lỗi và không loại dựa trên giá trị đó.

Trong một slot không có release giữa hai request. Commit chỉ làm giảm tài nguyên, abort khôi phục phần tạm. Do đó có thể đánh dấu bất khả thi đến hết slot. Không xóa trực tiếp pending. Với request bị loại, collector gọi select và thủ tục bắt buộc ở mục 5.3, không ghi replay H1 hay L1. Sau mỗi commit phải xét lại phần còn chờ, sau abort có thể dùng lại kết quả nếu tài nguyên và slot không đổi. Xóa cache khi đổi slot. Chia W thành nhóm nhỏ và dùng chung bottleneck từng path theo snapshot để giảm VRAM.

Đặt `eligible = pending & dp_keep`. Chỉ gọi H1 trên hàng ready có eligible.any(). Nếu không có request eligible, collector dọn hàng bằng select và special, gọi advance_empty_slots rồi tìm quyết định thật tiếp theo. Không sinh STOP giả. Hủy sớm cũng áp dụng cho baseline. Đối chiếu bằng mô phỏng tiếp trong unit test mục 8.

**STOP là hành động học của H1.** Request có chỉ số 0…W−1, STOP ở W. Mask H1 là concat(eligible, eligible.any(-1, keepdim=True)) trên hàng ready. Lưu STOP bằng nhãn riêng trong replay, ánh xạ về vị trí cuối theo W của minibatch sau padding. Không truyền W vào select, kể cả ở hàng đệm. Trong v8, prior và residual giới hạn quyết định greedy. Nếu chọn request, score không vượt min eligible + 0,04. Ngưỡng 0,20 cũng dùng cho nhánh khám phá heuristic ở mục 7.2.

Khi STOP được chọn, lưu một quyết định H1 với reward thô 0. Khóa từng hàng bằng slot_id hiện tại. Trong mỗi lượt batch, chọn một pending của hàng bị khóa và lập tức gọi special để abort, không qua L1. Không xóa pending thủ công. Sau khi hết pending, tiến thời gian và bỏ khóa ngay khi slot_id thay đổi hoặc done. Không hủy request ở slot mới và không làm gián đoạn hàng khác. Gộp toàn bộ quá trình vào một transition đến H1 tiếp theo hoặc terminal. Ghi riêng số STOP, số request bị bỏ và số abort do DP.

**Đặc trưng độc lập mã loại.** Giữ nguyên giao diện gốc 24 cột của môi trường. Trên bản sao cho H1 và L1, đặt cột 0–2 bằng 0, dùng ID thật chỉ để gather embedding. Thay 5 mã ở cột 3–7 bằng 5 bộ CPU/RAM/HDD theo thứ tự chuỗi, đệm 0 sau length. Chia từng loại cho capacity trung bình DC tương ứng, mẫu số tối thiểu 1e−8. Bỏ cột 20 vì ba cột 21–23 đã chứa vector nhu cầu VNF kế tiếp. Kết quả 24 − 5 + 15 − 1 = 33 chiều. ID loại chỉ dùng tra demands, processing và host hợp lệ.

| Thành phần mỗi token | Chiều |
|---|---:|
| Candidate bank sau chuyển đổi | 33 |
| Tổng nhu cầu CPU, RAM, HDD của các VNF thật | 3 |
| Ba tổng nhu cầu nhân holding | 3 |
| Bandwidth nhân holding và chiều dài chuỗi | 2 |
| Delay truyền ngắn nhất từ source tới đích | 1 |
| Tỷ lệ DC đủ ba tài nguyên và hỗ trợ VNF đầu | 1 |
| Tổng processing tối thiểu và slack DP theo tài nguyên | 2 |
| Embedding source và destination | 64 |
| **Tổng** | **109** |

Chuẩn hóa tổng nhu cầu theo 5 lần nhu cầu lớn nhất từng loại, bandwidth theo trần kịch bản, holding theo 20, chiều dài theo 5 và delay theo delay_scale. Với tích hai đại lượng, nhân các giá trị đã chuẩn hóa. Tính tỷ lệ DC trên D, chưa xét đường đi. Request không có host đã bị DP loại. Chỉ đưa feature hữu hạn vào mạng.

1. Chiếu từng request eligible bằng Linear 109 → 128, LayerNorm, GELU và Linear 128 → 64. Nối một token STOP học được 64 chiều trước self-attention. Token này nhận ngữ cảnh từ hàng đợi, có gradient riêng và bản sao target.
2. Một block self-attention gồm 4 head, chiều 64, dropout 0, không positional encoding. Sau attention dùng residual và LayerNorm. FFN 64 → 128 → 64 với GELU, tiếp theo là residual và LayerNorm.
3. Dùng phủ định mask H1 độ rộng W+1 làm key_padding_mask. Loại padding khỏi mọi pooling và loss. Bỏ qua hàng hết eligible trước softmax.

### 4.2. Cross-attention giữa SFC và DC

Dùng token SFC sau self-attention làm query. Chiếu embedding của D DC từ 32 lên 64 làm key và value. Dùng 4 head, chiều 16/head. Thêm bias học được từ slack CPU, RAM, HDD của VNF đầu, processing delay và tỷ lệ path từ source tới DC đủ bandwidth. Chuẩn hóa slack theo capacity DC và thời gian theo delay_scale. Chiếu 5 → 4 để tạo một bias mỗi head. Chỉ tính cho request eligible. STOP giữ biểu diễn sau self-attention và bỏ qua cross-attention DC.

Che DC thiếu tài nguyên, không hỗ trợ VNF đầu hoặc không có đường vào đủ bandwidth. Chỉ giữ DC có ít nhất một lựa chọn đầu vượt kiểm tra slack DP cho toàn chuỗi. Nếu cả hàng bị che, đặt ngữ cảnh DC bằng 0, bỏ qua softmax và kiểm tra lại mask bằng độ chính xác đầy đủ. Ghép residual và LayerNorm sau cross-attention. Không dùng vị trí hàng đợi làm đặc trưng token.

### 4.3. Chấm điểm và tạo ngữ cảnh cho L1

Ghép mỗi token 64 chiều (kể cả STOP) với graph embedding 64 và workload 10. Chiếu 138 → 128 với GELU. Value head nhận mean pooling có mask của các vector 128 chiều. Advantage head nhận từng vector. Cả hai head dùng 128 → 64 → 1, GELU ở lớp ẩn.

Trong v8, Advantage H1 dùng lớp cuối không bias, trọng số khởi tạo 0. Đặt A = prior + 0,002 × tanh(raw / 0,002), với prior = 0,1 × (0,20 − min(score, 0,60)) cho request và 0 cho STOP. Loss H1 cộng thêm phạt L2 hệ số 1 trên raw của các action hợp lệ để tanh không bão hòa, xem [RESIDUAL_H1.md](RESIDUAL_H1.md). L1 giữ nguyên.

Với tập hành động hợp lệ M, dùng cùng công thức cho H1 và L1

```text
Q_i = V + A_i − mean(A_j với j thuộc M)
```

Chỉ tính trên hàng có M khác rỗng. Che ứng viên ngoài M sau khi tính trung bình. H1 trả Q [B,W+1] với STOP tham gia cả Value pooling và trung bình advantage. Trong train dùng epsilon-greedy, khám phá theo mục 7.2. Khi đánh giá dùng argmax, phá hòa theo chỉ số nhỏ nhất.

Để tạo ngữ cảnh hàng đợi cho L1, lấy token 64 chiều tại thời điểm H1 chọn request. Loại STOP và request được chọn khỏi **pooling** vì simulator vẫn giữ nó trong pending. Ghép mean và max của các token eligible còn lại, chiếu 128 → 32. Nếu hàng đợi còn lại rỗng, trả vector 0. Token đã qua self-attention nên vẫn mang ngữ cảnh của toàn bộ hàng đợi ban đầu. Giữ ngữ cảnh này trong một request khi thu thập, tái tạo từ snapshot trước select khi học.

## 5. L1 — Chọn DC và đường đi bằng Path-aware Dueling Double DQN

### 5.1. State encoder

| Dữ liệu | Chiều |
|---|---:|
| Graph embedding | 64 |
| Node hiện tại và đích cuối | 64 |
| Local state đã chuyển đổi theo mục 4.1 | 33 |
| Tổng CPU, RAM, HDD và số VNF còn lại sau bước đang xét | 4 |
| Workload, gồm tiến độ slot và thống kê hàng đợi | 10 |
| Ngữ cảnh hàng đợi do H1 tạo | 32 |
| **Tổng** | **207** |

Đổi history gốc 8–12 thành cờ đã đặt từng vị trí trước khi chuyển 24 → 33. Giữ stage, bandwidth, holding, delay và slack.

Lấy workload từ context hiện hành theo đúng định nghĩa của môi trường. Thông tin slot giúp phân biệt trạng thái có tài nguyên giống nhau nhưng số quyết định còn lại khác nhau. Chuẩn hóa suffix như ở H1. Khi định tuyến cuối, bốn trường suffix bằng 0.

### 5.2. Action encoder

| Dữ liệu cho mỗi ứng viên | Chiều |
|---|---:|
| Embedding DC hoặc node đích cuối | 32 |
| Embedding path từ E1 | 32 |
| Thống kê path trước khi chọn | 6 |
| Tỷ lệ CPU, RAM, HDD còn lại ở DC sau placement | 3 |
| Min tỷ lệ bandwidth còn lại, mean và max utilization sau routing | 3 |
| Cận DP và slack sau khi trừ cận, chia delay_scale | 2 |
| Cờ đang định tuyến cuối | 1 |
| Mức đáp ứng bandwidth yêu cầu | 1 |
| **Tổng** | **80** |

Gather link embedding 32 chiều từ E1 theo path_indices, ghép mean và max rồi chiếu 64 → 32. Loại ID đệm E khỏi cả hai phép pooling. Path hợp lệ 0 hop nhận vector 0 sau projection.

Với đường P tới node ứng viên, đặt rₑ = (Cₑ − Lₑ − Tₑ)/Cₑ. Sáu trường theo thứ tự là delay truyền / delay_scale, số hop / H, min rₑ, mean(1−rₑ), max(1−rₑ), và (limit − delay_so_far − delay truyền − processing) / delay_scale. Processing bằng 0 cho đoạn cuối. Với path hợp lệ 0 hop, delay và utilization bằng 0, min rₑ bằng 1. Loại path không tồn tại trước khi tính min, mean hoặc max.

Mức đáp ứng bandwidth bằng log1p(min(100, bottleneck_BW / max(request_BW, 1e−6))). Dùng log1p(100) cho path 0 hop. Đặc trưng này phụ thuộc request nên tính ở L1. Đối với giả lập sau hành động, trừ nhu cầu mới trên nền live + temp, giữ nguyên simulator. Đoạn cuối không đặt VNF, ba trường DC bằng 0.

### 5.3. DP theo tài nguyên

Tính trước khi H1 chọn và tính lại sau **mỗi lần đặt VNF** cho suffix từ node hiện tại. Dùng capacity − live − temp cho DC và bandwidth − live − temp cho link, loại đúng padding. Có thể tái dùng bảng H1 cho bước đầu nếu snapshot không đổi. Với DC u và VNF f, chỉ giữ host có processing hữu hạn và đủ cả ba tài nguyên. Với mỗi cặp node cần xét, lọc toàn bộ K path theo path_exists và bandwidth còn lại trên từng link. Dùng cùng dung sai 1e−5 như môi trường. Đặt d_s bằng delay nhỏ nhất trong số đường còn lại, hoặc +∞ nếu không có. Đường hợp lệ 0 hop có delay 0.

```text
J[L+1,v] = d_s(v, destination)
J[j,v]   = min trên host u hợp lệ của
           d_s(v,dc_nodes[u]) + processing[f_j,u] + J[j+1,dc_nodes[u]]
```

Tính ngược từ j = L về 1 với chuỗi dài L, bỏ padding. Sau khi đặt VNF thứ j = stage + 1 ở v, cận LB là J[j+1,v]. Sau VNF cuối vẫn phải tính đường tới đích. Khi xét chính đoạn cuối, LB và processing_action bằng 0.

```text
slack = limit − delay_so_far − delay_path_đang_xét − processing_action − LB
raw   = env.action_mask()
base  = raw[:, :-1]
keep  = base AND (slack >= −1e-5)
```

Chưa có release hoặc arrival trong lúc triển khai một SFC. Tài nguyên chỉ giảm, nên một host hay link thiếu tài nguyên từ đầu không thể khả thi về sau. DP bỏ qua tranh chấp giữa các bước tương lai, vì vậy vượt qua cận chưa bảo đảm thành công. Tính mask trước khi thay cận vô hạn bằng giá trị hữu hạn cho MLP. Chi phí bảng sau khi lọc path là O(LD²), bộ nhớ O(LD). Lọc path cần xét thêm K đường và tối đa H hop mỗi cặp.

- Nếu keep còn ứng viên, dùng keep cho trung bình advantage, chọn hành động và bootstrap.
- Nếu keep rỗng trên hàng active và chưa complete, collector gọi special ngay với raw, kể cả khi base còn ứng viên. Không gọi Q hoặc ghi bước hủy vào replay. Raw dùng dung sai SLA 1e−6, cận DP dùng 1e−5. Sau abort phải còn nguyên live và xóa toàn bộ temp.
- Nếu bế tắc sau quyết định học, gán reward thô 0 cho quyết định cuối, nối tới H1 thật tiếp theo. Nếu DP loại trước khi H1 chọn, không tạo transition. Không bootstrap vào mask rỗng.
- DP nới lỏng tranh chấp giữa nhiều VNF trên cùng DC hoặc link. Có thể kiểm tra thêm vài ứng viên điểm cao bằng tìm kiếm trên bản sao live + temp. Chỉ loại khi đã duyệt hết các phần tiếp nối hợp lệ và chứng minh không có cách hoàn thành. Hết ngân sách tìm kiếm là chưa biết. Kiểm tra này chưa bật trong giao thức đo.

### 5.4. Tương tác state–action

Mỗi nhánh dùng Linear tới 128, LayerNorm, GELU rồi Linear tới 64. Broadcast h_s lên các ứng viên cùng hàng.

```text
x_sa = concat(h_s, h_a, h_s ⊙ h_a, abs(h_s − h_a))       # 256
h_sa = MLP(x_sa, 256 → 128 → 64)                         # GELU sau mỗi lớp
V    = MLP(h_s, 64 → 64 → 1)                             # GELU ở lớp ẩn
A_i  = MLP(h_sa_i, 64 → 64 → 1)
Q_i  = V + A_i − mean(A_j với j thuộc M)
```

L1 trả Q [B,(D+1)K]. M là mask cuối ở mục 5.3. Value lấy trực tiếp từ h_s. Advantage dùng GELU ở lớp ẩn. Giữ cùng quy tắc khám phá với H1.

## 6. Baseline và phân tích thực nghiệm

Mục 6.1–6.5 lưu số liệu lịch sử trước v8 để đối chiếu. Chỉ dùng giao thức mục 6.6 cho so sánh mới.

### 6.1. Điều kiện đo và cách tái lập

Đo trên CPU với [Cogent Dense Hard](../env/data/cogent_dense_hard.pt), 104 node, 31 DC, 232 link vật lý và tối đa 5 path mỗi cặp. Dùng [request_gen.py](../env/request_gen.py) sinh **riêng từng seed** 42, 43, 44 với envs=1, slots=50, rate=50, holding_max=20. Có lần lượt 2.446, 2.527 và 2.515 request. Pad theo W lớn nhất, giữ nguyên valid mask rồi dùng cùng ba trace cho từng tổ hợp. Bật debug, arrival_rate=50 và optional_abort=False. Các heuristic chỉ dùng mask gốc. DP được kiểm tra riêng, không can thiệp hành động.

- **FIFO** chọn chỉ số pending nhỏ nhất trong slot.
- **Small-first** chọn i có điểm nhỏ nhất. Điểm bằng holding_i nhân tổng trên ba tài nguyên của tỷ số nhu cầu toàn chuỗi i chia tổng dung lượng mạng tương ứng. Không tính bandwidth vào điểm này.
- **Min Delay** tối thiểu hóa tổng delay truyền và processing của riêng bước hiện tại. Đoạn cuối chỉ tính truyền.
- **Load Balancing** tối thiểu hóa mức sử dụng cao nhất sau hành động trên các link thuộc path và ba tài nguyên của DC ứng viên. Tính cả live và temp. Path 0 hop có tải link bằng 0. Đoạn cuối có tải DC bằng 0.

Phá hòa bằng chỉ số nhỏ nhất. Mọi tổ hợp đều kết thúc đủ số request và vượt qua kiểm tra tài nguyên của môi trường. Seed ở đây là seed traffic, chưa có bước học trọng số.

### 6.2. AR trên cùng traffic

| Thứ tự | Placement và routing | Seed 42 | Seed 43 | Seed 44 | Nhận / tổng | AR gộp |
|---|---|---:|---:|---:|---:|---:|
| FIFO | Min Delay | 32,95% | 31,90% | 31,81% | 2.412 / 7.488 | 32,21% |
| FIFO | Load Balancing | 35,49% | 33,56% | 34,71% | 2.589 / 7.488 | 34,58% |
| Small-first | Min Delay | **39,53%** | **39,14%** | **38,69%** | **2.929 / 7.488** | **39,12%** |
| Small-first | Load Balancing | 39,00% | 37,67% | 38,45% | 2.873 / 7.488 | 38,37% |

**Small-first + Min Delay dẫn đầu trên cả ba seed.** Với cùng Min Delay, đổi thứ tự phục vụ giúp nhận thêm 517 request. Tính từ số đếm gốc, mức tăng là 6,90 điểm phần trăm, tương đương 21,43% so với FIFO. Đây là cơ sở chọn Small-first làm chính sách điều phối khi khởi động L1 và đưa nhu cầu toàn chuỗi nhân holding vào H1.

**Hiệu quả của LL phụ thuộc vào thứ tự phục vụ.** Với FIFO, cân bằng tải nhận thêm 177 request so với Min Delay. Với Small-first, cân bằng tải nhận ít hơn 56 request. Kết quả gợi ý cần đánh giá hai cấp cùng nhau. Ba trace chưa đủ để kết luận chiến lược nào tốt nhất trên topology hoặc mức tải khác.

39,12% là mốc thăm dò trên đúng ba trace trên. Khi đánh giá mô hình, chạy lại cả bốn baseline trên cùng tập test độc lập với mô hình. Không lấy số này làm ngưỡng đảm bảo hoặc kết quả của mạng học sâu.

### 6.3. Áp lực tài nguyên và số bước thực tế

Tải danh nghĩa của tài nguyên r bằng tổng nhu cầu r của mọi request nhân holding tương ứng, chia cho 50 lần tổng capacity r. Tính toàn bộ holding kể cả phần kéo dài qua cuối episode.

| Seed | CPU | RAM | HDD |
|---|---:|---:|---:|
| 42 | 245,47% | 237,74% | 224,78% |
| 43 | 266,46% | 254,60% | 238,78% |
| 44 | 261,76% | 252,07% | 239,17% |

Tải yêu cầu vượt gấp đôi dung lượng danh nghĩa ở cả ba loại tài nguyên. Đây là mức nhu cầu nếu phục vụ toàn bộ, không phải mức sử dụng đã commit hay cận trên AR. Chưa xét nút thắt link, SLA và phân mảnh theo DC. Vì vậy cần theo dõi lịch giải phóng và holding khi đánh giá chi phí cơ hội của một placement.

| Tổ hợp | Số lần step / episode | Quyết định LL / episode |
|---|---:|---:|
| FIFO + Min Delay | 8.894 | 6.398 |
| FIFO + Load Balancing | 9.127 | 6.631 |
| Small-first + Min Delay | 9.547 | 7.051 |
| Small-first + Load Balancing | 9.295 | 6.799 |

Số trung bình làm tròn trên ba trace. Mỗi request có một special bắt buộc, không tính là quyết định LL. Nhiều request kết thúc sớm. Với 8 hàng có hành vi tương tự, một batch sinh khoảng 51–56 nghìn quyết định LL. Đây là căn cứ tăng replay và lưu snapshot dùng chung thay vì nhân bản toàn bộ ứng viên.

### 6.4. Kiểm tra cận DP trên trạng thái đã quan sát

Lấy request thứ 1, 21, 41… theo thứ tự xử lý trong mỗi episode, trước lần đặt VNF đầu. So sánh cận chỉ xét delay và host tĩnh với cận có thêm tài nguyên còn lại trên đúng trạng thái đó. Đánh dấu bất khả thi nếu cận vượt SLA hơn 1e−5 trong phép đo này. Mục 5.3 dùng cùng dung sai 1e−5 cho cận DP và giữ 1e−6 riêng cho kiểm tra SLA của simulator.

| Nguồn trạng thái | Lượt kiểm tra | Cận tĩnh loại | Cận tài nguyên loại | Được nhận | Qua cận nhưng thất bại |
|---|---:|---:|---:|---:|---:|
| FIFO + Min Delay | 376 | 0 | 144 | 127 | 105 |
| FIFO + Load Balancing | 376 | 0 | 98 | 136 | 142 |
| Small-first + Min Delay | 376 | 0 | 111 | 148 | 117 |
| Small-first + Load Balancing | 376 | 0 | 81 | 129 | 166 |
| **Tổng** | **1.504** | **0** | **434** | **540** | **530** |

Cận tài nguyên nhận diện 434/1.504 lượt bất khả thi (28,86%), tương ứng 434/964 lượt heuristic thất bại (45,02%). Không quan sát thấy trường hợp cận loại một request mà heuristic đã nhận. 530 lượt vẫn thất bại dù qua cận. Nguyên nhân có thể gồm tranh chấp tài nguyên giữa các bước hoặc lựa chọn đường đi của heuristic. Phép đo chưa tách hai nguyên nhân này.

Các lượt kiểm tra dùng lại traffic ở bốn chính sách nên có tương quan. Thử nghiệm chỉ đo khả năng phát hiện bế tắc tại đầu request. Chưa đo mức tăng AR hoặc tốc độ khi bật DP. Khi optional_abort=False, simulator vẫn bắt buộc tiếp tục nếu raw còn lựa chọn, kể cả khi DP dự báo không thể hoàn thành.

### 6.5. Thử ngưỡng từ chối trước placement

Chạy [check_admission.py](../check_admission.py) trên CPU, giữ Small-first + Min Delay và mask vật lý gốc, không thêm DP. Bật optional_abort cho tất cả nhóm. Nhóm đối chứng dùng ngưỡng vô hạn nên không chủ động bỏ request. Nếu có lựa chọn vật lý ban đầu và điểm Small-first lớn hơn ngưỡng, collector thực thi special trước VNF đầu. Nếu đã hoàn thành, special vẫn commit.

| Ngưỡng | Nhận seed 42 / 43 / 44 | Từ chối chủ động | AR gộp trên 7.488 request |
|---|---|---:|---:|
| ∞ | 967 / 989 / 973 | 0 | 39,1159% |
| 0,10 | 858 / 850 / 873 | 4.087 | 34,4685% |
| 0,20 | 999 / 1.008 / 1.007 | 2.036 | **40,2511%** |
| 0,30 | 1.002 / 1.002 / 996 | 882 | 40,0641% |

Chốt 0,20 trên nhóm thăm dò rồi kiểm tra riêng trên seed 101–106. Số request nhận thêm lần lượt là 8, 32, 24, 27, 14 và 28. Tổng tăng từ 5.916 lên 6.049 trên 15.193 request, AR từ **38,9390% lên 39,8144%** (+0,8754 điểm phần trăm). Ngưỡng 0,10 cho thấy từ chối quá nhiều có thể làm giảm AR. Đây là cơ sở dùng 0,20 làm gợi ý. Các số liệu này chưa đánh giá STOP học được.

Tái lập riêng thí nghiệm ngưỡng lịch sử từ thư mục dự án.

```powershell
python check_admission.py
python check_admission.py --confirm
```

### 6.6. Baseline v8 với DP và hủy ngay

Chạy `python baselines.py` và `python test_baselines.py -v` trong thư mục dự án. [Baseline](../baselines.py) sử dụng cùng ba trace ở mục 6.1, luôn bật optional_abort, áp dụng DP trước bước đầu và sau mỗi placement, hủy ngay nếu không còn hành động qua cận. Các thứ tự FIFO và Small-first cố định trong slot nên có thể xét DP lần lượt theo ưu tiên đến khi gặp ứng viên eligible đầu tiên. Việc này giữ nguyên lựa chọn của heuristic và tránh tính DP cho các ứng viên chưa cần đến. H1 học vẫn cần xét toàn bộ hàng đợi vì logits phụ thuộc ngữ cảnh.

| Thứ tự và LL | Nhận seed 42 / 43 / 44 | Tổng nhận / 7.488 | AR gộp |
|---|---|---:|---:|
| FIFO + Min Delay | 796 / 802 / 806 | 2.404 | 32,1047% |
| FIFO + Load Balancing | 911 / 892 / 896 | 2.699 | 36,0443% |
| Small-first + Min Delay | 1.034 / 1.076 / 1.045 | 3.155 | 42,1341% |
| Small-first + Load Balancing | 1.155 / 1.149 / 1.141 | 3.445 | 46,0069% |
| Small-first + Min Delay + STOP heuristic | 1.080 / 1.108 / 1.062 | 3.250 | 43,4028% |
| **Small-first + Load Balancing + STOP heuristic** | **1.222 / 1.251 / 1.205** | **3.678** | **49,1186%** |

**Small-first + Load Balancing + STOP là baseline chính cần vượt**, dẫn đầu cả ba trace. Khi không dùng STOP, Load Balancing nhận thêm 290 request so với Min Delay với cùng thứ tự Small-first. Thứ hạng này khác kết quả khi dùng mask gốc ở mục 6.2. Hủy sớm chỉ rút ngắn nhánh chắc chắn thất bại, còn mask DP có thể thay đổi đường đi của những request khác. Không quy toàn bộ chênh lệch AR cho thao tác hủy.

STOP heuristic giúp Min Delay nhận thêm 95 request (1,27 điểm phần trăm) và giúp Load Balancing nhận thêm 233 request (3,11 điểm phần trăm). Cả hai biến thể STOP đúng 50 lần mỗi seed. Đây là quyết định theo ngưỡng trong thử nghiệm, chưa phải kết quả của token STOP học được. Ngưỡng 0,20 được chọn trên chính ba trace này, nên cần đo lại mốc 49,12% trên test độc lập. Dùng Small-first + Load Balancing làm nguồn hướng dẫn theo mục 7.2 và cả sáu dòng làm đối chứng.

[Kiểm thử](../test_baselines.py) gồm chạy ngắn Cogent với bản sao tiếp tục từng bước theo mask gốc và duyệt hết nhánh trên NSF thu nhỏ còn hai path, hai VNF, bốn giới hạn delay. Phép thử thứ nhất chỉ kiểm tra một đường tiếp nối mỗi lần hủy. Phép thử thứ hai kiểm tra mọi đường tiếp nối trong các ca nhỏ đã chọn.

## 7. Huấn luyện và replay

### 7.1. Transition theo hai cấp

Dùng một dòng sự kiện theo thứ tự quyết định thật riêng từng hàng, hai buffer chỉ mục theo cấp. Mỗi sự kiện lưu state trước hành động, cấp, action, slot, reward thô, mask, nguồn hành động và cờ was_greedy. Khi thu thập, so hành động đã lấy với argmax online có mask, phá hòa bằng chỉ số nhỏ nhất. Hành động lấy từ heuristic hoặc random vẫn là greedy nếu trùng argmax. Lưu cả phiên bản trọng số. Special, padding, dọn DP và từng bước dọn STOP không phải sự kiện.

Gán reward môi trường đúng một lần cho sự kiện cuối gây ra kết quả, thường là đường cuối L1. H1 chọn SFC có reward chuyển sang L1 bằng 0 và học kết quả qua trace. Nếu request kết thúc trước quyết định L1 đầu tiên thì gán trực tiếp cho H1. STOP mang 0. Nối tiếp tới quyết định thật sau mọi bước dọn. Khi đo AR luôn lấy accepted và requests từ môi trường.


**Mục tiêu chính** dùng gamma_slot = 1. Đối chứng thời gian dùng 0,95 theo slot trên cùng seed, lịch học và ngân sách. Với hai quyết định thật cách nhau Δ slot, d = gamma_slot^Δ, kể cả khi advance_empty_slots bỏ qua nhiều slot. Trong cùng slot d = 1. Chỉ hết episode mới ngắt bootstrap. Không cắt trace vì đổi slot. Gán reward commit cho slot phát sinh trước khi tiến thời gian. Nhánh 0,95 ưu tiên nhận sớm, nên vẫn chọn checkpoint và báo cáo bằng AR gộp. Đây là so sánh cần chạy khi có trainer, chưa có kết quả đo.

**Mức nền theo slot.** Chốt c = 25 request/slot theo xấp xỉ 3.678/(3 × 50) = 24,52 của baseline chính ở mục 6.6, cố định suốt lần chạy. Hai cấp, online và target cùng dùng S = 50. Gọi tᵢ là slot của quyết định i, t_next là slot của quyết định thật kế tiếp. Ở terminal đặt t_next = T = 50 kể cả khi bước cuối ở slot 49. Đặt Δᵢ = t_next − tᵢ. Với γ = gamma_slot, dᵢ = γ^Δᵢ, b(Δ) = Δ nếu γ = 1, hoặc (1 − γ^Δ)/(1 − γ) nếu γ = 0,95. Phần nền nằm trên bước qua thời gian, không lặp ở cả hai cấp cho cùng một lần chuyển slot.

Với γ = 1, tổng trừ từ slot t tới hết episode là c(T−t)/S, cố định với mọi chính sách từ trạng thái đó. Trừ cả slot cuối và các slot trống, kể cả sau STOP. Nếu đầu episode có slot trống, phần trước quyết định đầu là hằng số chỉ cần tính khi báo cáo return toàn episode. Với γ = 0,95, tổng hình học b giữ đúng chiết khấu của từng slot bị bỏ qua. Mức nền giảm độ lớn Q, không loại nhiễu traffic. Q đã chuẩn hóa và trừ nền, không chia lại bootstrap. Với γ = 1, quy đổi sang số request kỳ vọng bằng S × Q + c(T−t).

- **H1** bắt đầu tại request hoặc STOP đã chọn. Đi qua các sự kiện L1 của từng request, tối đa 16 quyết định H1, tính cả quyết định đầu. Khi đủ 16, hoàn tất request cuối nếu trace chưa bị cắt rồi bootstrap tại H1 kế tiếp.
- **L1** bắt đầu tại hành động placement hoặc routing đang học, tối đa hết request hiện hành (≤6 lựa chọn). Bootstrap về H1 thật kế tiếp nếu chưa terminal.
- **Cắt liên cấp.** Luôn nhận hành động đầu của mẫu. Trước mỗi hành động tiếp theo của cả hai cấp, nếu was_greedy=False, dừng trước sự kiện đó, không lấy reward từ nó hoặc sau nó. Ví dụ H1 chọn request, L1 bước đầu greedy, bước hai khám phá khác argmax rồi thất bại. Target H1 bootstrap tại state L1 trước bước hai. Mẫu bắt đầu ngay tại bước hai vẫn học hậu quả của hành động đó. Không tính lại argmax dọc trace. Cờ lịch sử có thể cũ so với policy hiện tại nên đây là hiệu chỉnh xấp xỉ.

Sau cắt, D₀ = 1, Dᵢ₊₁ = Dᵢ × dᵢ. Với n sự kiện thực được lấy, G = Σᵢ Dᵢ × (rᵢ − c × b(Δᵢ)) / S. Phần thời gian từ sự kiện cuối tới điểm bootstrap thuộc G. Tại terminal vẫn trừ nền đến T. Chỉ tính argmax online tại đúng điểm bootstrap, dùng head k của sự kiện kế tiếp và mask đã lưu, kể cả khi đó là L1 giữa request. j là cấp của mẫu đầu.

```text
Y = G                                              nếu hết episode
a* = argmax Q_online_k(s_next, a) trên mask_next   nếu còn quyết định
Y = G + D_n × Q_target_k(s_next, a*)               nếu còn quyết định
L_j = mean SmoothL1(Q_online_j(s, action), stop_gradient(Y))
L = L_H1 + L_L1
```

Tính target không gradient. Dùng một lần backward trên loss chung, không cập nhật trùng tham số dùng chung. Khởi tạo target bằng online rồi sau mỗi optimizer step cập nhật tất cả module target theo θ_target ← 0,995 θ_target + 0,005 θ_online. Theo dõi riêng Q, advantage, TD error và gradient norm mỗi cấp.

Log riêng mỗi cấp sau khi dựng target, gồm mean, p50, p90 của n thực, tỷ lệ n = 1, tỷ lệ đi qua slot, số slot phủ và tỷ lệ cắt do ngoài greedy, đủ n hoặc terminal. So sánh gamma 1 với 0,95 theo cặp seed bằng AR, chênh lệch AR, TD error, trace và số update thực tế. Không suy ra tầm học từ số lần update nhân hệ số Polyak. Tách thêm số quyết định H1, số sự kiện L1, tỷ lệ H1 bootstrap vào L1 và tuổi cờ greedy theo số cập nhật.

### 7.2. Lịch chạy

| Tham số | Giá trị khởi điểm |
|---|---|
| Train | Cogent Dense Hard, 50 slot, Poisson rate 50, holding 1–20 |
| Khởi tạo | Ít nhất 3 seed độc lập cho mô hình, sinh traffic train mới từng batch |
| Ngân sách mỗi seed | 200 episode, B = 8, giảm B nếu thiếu VRAM |
| Replay CPU | H1 50.000, L1 200.000 transition, lấy mẫu đều |
| Minibatch | 64 mỗi cấp, giảm còn 32 nếu cần |
| Adam | E1 1e−4, các module còn lại 3e−4, clip global norm 1 |
| Tần suất | Mỗi 4 bước batch sau khi đủ 1.000 mẫu cho từng buffer đang học |
| Khám phá | Epsilon giảm tuyến tính 0,30 → 0,05 trong 60% giai đoạn học chung. Bốc một nguồn cho toàn bộ request theo quy tắc dưới đây. |
| Validation | Đo V1, V2, V3 cuối warm-up, mỗi 24 episode và cuối train, cùng traffic cố định |

1. **Khởi động 8 episode** trên traffic train riêng. Với mỗi request, bốc đúng một nguồn, 80% Small-first + Load Balancing và 20% lấy mẫu đều trên các lựa chọn thật. Không STOP khi nạp dữ liệu để thu đủ ví dụ L1. Giữ cùng nguồn cho mọi bước đặt và định tuyến, dùng mask DP. Mỗi quyết định L1 nhận target Monte Carlo là kết quả cuối thực của request chia S. Không cắt trace, không bootstrap, không trừ nền thời gian ở giai đoạn này. Không tối ưu Q của H1. Lưu cờ greedy lúc thu thập để dùng riêng sau khi chuyển giai đoạn.
2. **Huấn luyện chung 192 episode.** Khởi tạo lại Value head hai cấp, xóa trạng thái Adam của chúng, giữ encoder và Advantage rồi đồng bộ target. Giữ sự kiện nạp trước nhưng dựng lại target theo mục 7.1. Mỗi lần H1 ra quyết định, bốc một nguồn cho cả request với xác suất 1−epsilon dùng greedy, epsilon/2 dùng heuristic và epsilon/2 dùng random. Không bốc lại nguồn ở L1. Heuristic chọn Small-first rồi Load Balancing trong mask DP, riêng Cogent Hard rate 50, 50 slot gợi ý STOP nếu **mọi** request eligible đều có điểm > 0,20. Random chọn đều trong mask H1 gồm STOP và đều trong mask L1 nếu có request. Greedy chỉ có thể đổi quyết định STOP so với ngưỡng trong khoảng score nhỏ nhất 0,16–0,24. Khi đánh giá chỉ dùng greedy. Log tỷ lệ nguồn, tỷ lệ STOP theo từng nguồn và số request bị bỏ theo slot. Nếu nhánh random dừng slot quá sớm, giảm riêng xác suất chọn STOP của nhánh này và ghi lại thay đổi.
3. **Đánh giá** checkpoint theo mục 8. Ghi lại các thay đổi batch size hoặc lịch học. Các giá trị trên chưa được benchmark về tốc độ hoặc RAM/VRAM.

### 7.3. Bộ nhớ và tính nhất quán

Lưu topology và traffic bất biến theo ID. Chia sẻ snapshot live, lịch release và pending trước select giữa các bước của một request. Lưu riêng current, stage, delay, lịch sử placement, temp hoặc chuỗi hành động để khôi phục temp, mask, action, reward, liên kết tới trạng thái sau và cờ kết thúc. Quản lý tuổi thọ snapshot tới khi mọi transition tham chiếu đã bị loại. Không nối trace qua ranh giới hàng hoặc episode. Lưu thêm seed traffic, slot trước/sau, was_greedy của từng cấp, phiên bản trọng số, nguồn hành động, mask eligible và keep, slack DP và liên kết giữa quyết định thật. Tái lập đúng snapshot có temp theo từng bước. Không đưa bước tự xử lý vào chuỗi quyết định.

Tái tạo feature và embedding trên minibatch, gồm ngữ cảnh hàng đợi từ snapshot trước select. Dùng bộ tham số tương ứng cho online và target. Chỉ riêng 200.000 bảng action 160 × 80 float32 đã tốn khoảng 9,54 GiB trước next state, chưa kể dữ liệu còn lại. Không lưu bảng này trong replay. Đo bộ nhớ và thời gian dựng lại trước khi chạy dài.

## 8. Đánh giá và nghiệm thu

Dùng [dataset v1](DATASETS.md). Train sinh online theo seed `30_000_000 + 100_000 * model_seed + i`. Đọc sáu baseline đã đo trên 16 trace validation cố định từ manifest và lưu cùng checkpoint. Sau khi khóa mô hình, đo AR toàn episode và AR từ slot 20 trên 30 trace test chính và 20 trace cho mỗi bộ mở rộng.

Đánh giá riêng L1 bằng Small-first trên tập eligible, không STOP, giữ token hàng đợi và chọn DC–path bằng Q greedy. Lưu `warmup.pt` trước reset Value. Ghi V1, V2 (Small-first + STOP 0,20) và V3 (H1 + L1), so sánh trên cùng từng trace. Chọn `best.pt` theo V3 kể cả sau warm-up.

1. Tách seed train, validation và test. Dùng cùng traffic cố định giữa các lần validation, epsilon = 0 và phá hòa theo chỉ số hợp lệ nhỏ nhất. Chọn checkpoint có AR gộp validation cao nhất. Nếu bằng nhau, giữ checkpoint sớm hơn. Khóa checkpoint trước test.
2. Báo cáo AR gộp theo từng kịch bản kèm tổng accepted, tổng requests và độ lệch chuẩn AR giữa các episode có request. Ví dụ hai episode đạt 9/10 và 50/100 cho AR gộp 59/110 ≈ 53,64%.
3. Chỉ ghi cost/accepted, delay/accepted, số abort, thời gian chạy và VRAM để chẩn đoán. Khi accepted = 0, ghi N/A cho chỉ số chia theo accepted. Các chỉ số phụ không tham gia reward hay chọn checkpoint.
4. Đánh giá chuyển topology trên CONUS và NSF bằng cùng trọng số. Các topology có phân bố DC khác nhau, cần ghi rõ điều này khi diễn giải kết quả. Không so sánh trực tiếp số liệu Dense với kết quả môi trường cũ trong paper.

Dành riêng toàn bộ trace thăm dò và kiểm tra ngưỡng ở mục 6. Tách seed khởi tạo mạng khỏi seed sinh traffic. Báo cáo AR gộp của từng lần train, trung bình và độ lệch chuẩn giữa các seed mô hình, cùng chênh lệch điểm phần trăm với từng baseline trên **cùng tập test**. Lưu checkpoint gồm phiên bản v8, hash topology, online, target, optimizer, bộ đếm, epsilon, cấu hình và RNG. Muốn resume chính xác cần lưu replay và trạng thái collector.

### Kiểm thử trước khi train dài

- Ép collector dùng Small-first + Load Balancing có và không STOP. Đối chiếu reward từng request, số STOP, chi phí, delay và tài nguyên cuối với baseline độc lập.
- Quét độc lập chuỗi sự kiện gốc để xác định điểm cắt trace. Tính lại return từng slot, gồm slot trống, và so cả hệ số bootstrap với replay cho hai gamma.

- Đối chiếu shape 25, 8, 33, 109, 138, 207, 80 và 256. Không có NaN khi hàng đợi còn một request, DC bị che hết hoặc path 0 hop. Đổi thứ tự batch và padding không đổi Q của ứng viên thật. Hoán vị đồng thời ID VNF và bảng demands/processing phải giữ nguyên feature, mask và Q.
- Node ảo không đi vào action, path và pooling. Hai chiều dùng chung trạng thái link. Kiểm tra lịch tại t+1, t+5, t+10, t+19, kể cả release khi vòng lịch đổi chu kỳ.
- Đối chiếu DP với liệt kê đầy đủ trên đồ thị nhỏ trước select và sau từng VNF, bao gồm trường hợp sát dung sai, path 0 hop, nhiều VNF dùng chung DC. Không loại nhánh có thể commit. Khi cả slot bị loại, kiểm tra pending hết, resolved đúng, không ghi replay giả và không gọi argmax rỗng.
- Kiểm tra tổng reward môi trường bằng accepted, resolved bằng arrivals và live + temp không vượt capacity. STOP ở hàng này không làm dừng hàng khác hoặc slot sau. Chỉ ghi một transition STOP. Đổi W khi pad phải giữ đúng vị trí STOP. So feature dựng từ replay với snapshot gốc.
- Trace H1 cắt trước L1 ngoài greedy phải cho cùng target dù phần sau thành công hay thất bại. Warm-up vẫn học kết quả thật cho mọi bước. Kiểm tra reset Value và không có gradient vào target.
- Kiểm thử mức nền với reward 1 ở slot 47 và 49, terminal T=50. Với c=25, S=50, γ=1 cho (2−75)/50 = −1,46. Với γ=0,95 cho (1+0,95²−25×(1+0,95+0,95²))/50 = −1,3882. STOP ở slot 49 rồi terminal phải cho −0,5.
- Chạy thử một batch, lưu và nạp checkpoint, đối chiếu Q ở chế độ eval. Các kiểm thử mô hình này là tiêu chí nghiệm thu khi triển khai.
