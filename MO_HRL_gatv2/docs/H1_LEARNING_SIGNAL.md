# Cải thiện tín hiệu học cho H1

**Vai trò** — Tài liệu chẩn đoán cho [đặc tả v8.2](V8_2_PROPOSAL.md). V8.2 học chung hai cấp từ đầu và đo tín hiệu học ngay trong train. Thiết kế v8.1 ở mục 6 chỉ dùng để cô lập nguyên nhân khi cần.

**Câu hỏi nghiên cứu** — Khi giữ cố định L1, liệu H1 có thể vượt Small-first + STOP nếu được học từ kết quả phục vụ thực tế và quan sát tác động của quyết định qua nhiều slot hơn?

## 1. Những hạn chế của tín hiệu học hiện tại

H1 chọn request tiếp theo hoặc quyết định dừng phục vụ trong slot. L1 chọn DC và đường đi cho từng bước của SFC. Để tối đa hóa tỷ lệ chấp nhận (AR), H1 cần học cả khả năng phục vụ request hiện tại và ảnh hưởng của lựa chọn đó đến những request đến sau.

| Hạn chế | Ảnh hưởng có thể xảy ra |
|---|---|
| H1 và L1 dùng chung nguồn khám phá | Khi H1 thử một request khác, L1 cũng có thể đặt VNF ngẫu nhiên. H1 khó đánh giá điều gì sẽ xảy ra nếu L1 phục vụ request đó bằng policy greedy. |
| Trace bị cắt sớm | H1 phụ thuộc nhiều vào giá trị ước lượng ở trạng thái kế tiếp để học chi phí chiếm tài nguyên dài hạn. |
| Replay của phép thử λ chỉ gồm slot 0–3 | Thiếu trạng thái mạng sau nhiều đợt cấp phát và giải phóng tài nguyên. |
| Reward dương chỉ xuất hiện khi SFC được nhận | Hai request đều thành công có cùng reward tức thời dù ảnh hưởng đến khả năng phục vụ về sau rất khác nhau. |

Trong [phép thử λ](H1_LAMBDA_PILOT.md), 95% trace bắt đầu bằng lựa chọn request ngẫu nhiên không chứa hành động L1. Phân bố slot 0–3 thuộc bộ replay 1.000 mẫu của phép thử này. Chưa thể suy rộng kết quả đó cho toàn bộ replay của phiên train v8 kéo dài 200 episode.

## 2. Ví dụ về việc gán kết quả dài hạn cho quyết định H1

Giả sử hai request cùng đủ điều kiện tại một trạng thái mạng. Các số dưới đây chỉ dùng để minh họa.

| Thuộc tính | Request A | Request B |
|---|---:|---:|
| CPU yêu cầu | 30 | 10 |
| Holding (slot) | 15 | 3 |
| Số DC khả thi | 8 | 2 |
| Reward nếu nhận thành công | +1 | +1 |
| Tổng số request được nhận trong 10 slot nếu chọn trước | 180 | 195 |

Trong ví dụ này, chọn B trước giúp nhận thêm 15 request. B có ít DC khả thi hơn và trả tài nguyên sớm hơn. Nếu chọn A trước, L1 có thể sử dụng một DC mà B cần.

DDQN có thể học sự khác biệt qua tổng reward quan sát được và giá trị ước lượng cho phần tương lai (bootstrap). Khi trace kết thúc sớm, độ chính xác của phần ước lượng này trở nên đặc biệt quan trọng. Mốc 10 slot ở đây chỉ để minh họa, trong khi holding tối đa của môi trường là 20 slot.

## 3. Thứ tự ưu tiên cải tiến

V8.2 áp dụng ngay việc tách nguồn khám phá và ghi số liệu về replay, điểm cắt trace cùng kết quả thật của request. Các bước thay đổi cách lấy mẫu hoặc target dưới đây là thí nghiệm tiếp theo, tùy kết quả đo. Trong phiên train chính, L1 vẫn được khám phá khi H1 dùng nguồn greedy.

| Ưu tiên | Thay đổi | Cách kiểm tra |
|---:|---|---|
| 1 | Tách khám phá H1 và L1 | Cho H1 khám phá, giữ L1 greedy. Đo tỷ lệ trace bị cắt trước bước L1 đầu tiên và tỷ lệ bootstrap sang L1. |
| 2 | Phân bố replay trên cả 50 slot | Giữ ngân sách 1.000 mẫu, lấy 200 mẫu từ mỗi khoảng 10 slot. So sánh với replay đầu episode. |
| 3 | Cải thiện target dài hạn của H1 | Đo số quyết định H1 và số slot thực tế mỗi trace bao phủ trước khi tăng độ dài trace. |
| 4 | Mô phỏng các lựa chọn thay thế (counterfactual rollout) | So sánh kết quả của nhiều hành động từ cùng trạng thái theo mục 4. |
| 5 | Cân nhắc bổ sung tín hiệu dựa trên hàm thế (potential-based reward shaping) | Chỉ thử khi đã xác định cách xử lý trạng thái kết thúc và kiểm tra tính nhất quán với mục tiêu AR. |
| 6 | Cân nhắc chuyển từ DDQN sang PPO | Thực hiện nếu còn dư địa cải thiện và các thay đổi trước chưa giúp H1 khai thác được. |

Nên thay đổi từng yếu tố trước khi kết hợp chúng. Với hai ưu tiên đầu, có thể so bốn cấu hình tạo từ hai cách khám phá (chung hoặc chỉ H1) và hai cách lấy replay (đầu episode hoặc đủ 50 slot). Giữ cùng checkpoint, seed traffic, số mẫu và ngân sách cập nhật.

## 4. Học từ các lựa chọn thay thế

Tại một trạng thái H1, tạo các bản sao độc lập của môi trường. Mỗi nhánh thử một hành động đầu tiên khác nhau. Sau đó, tất cả dùng cùng policy H1 tiếp diễn, cùng L1 greedy và cùng chuỗi request tương lai.

```text
                      Cùng trạng thái mạng
                     /          |          \
                 Chọn A       Chọn B       Chọn C
                    |            |            |
                L1 greedy    L1 greedy    L1 greedy
                    |            |            |
                 20 slot      20 slot      20 slot
                    |            |            |
Số request nhận    380          395          386
Lợi thế             −7           +8           −1
```

Ví dụ minh họa có trung bình 387 request được nhận. Với $K$ hành động ứng viên và $G(s,a_i)$ là tổng reward của nhánh $i$ đến cùng một mốc slot, lợi thế tương đối được tính bằng

$$
A^{CF}(s,a_i) = G(s,a_i) - \frac{1}{K}\sum_{j=1}^{K}G(s,a_j).
$$

Trong ví dụ, chọn B đạt cao hơn trung bình 8 request và cao hơn A 15 request. Có thể dùng lợi thế này làm nhãn phụ để học xếp hạng hành động. Để đo mức cải thiện so với heuristic, cần so trực tiếp với nhánh Small-first + STOP.

**Cách giới hạn chi phí và tránh thiên lệch**

- Chọn một phần trạng thái train. Thử các ứng viên khác nhau như request nhỏ nhất, ít DC khả thi nhất, có delay slack nhỏ nhất, lựa chọn của H1 và STOP. Loại ứng viên trùng và giữ mask hợp lệ.
- So sánh trên cùng khoảng thời gian, kể cả khi một nhánh chọn STOP. Bắt đầu với 20 slot hoặc đến hết episode nếu thời gian còn lại ngắn hơn. Ảnh hưởng gián tiếp vẫn có thể kéo dài quá 20 slot.
- Dùng nhiều chuỗi traffic tương lai. Tách nhóm dùng để chọn hành động tốt nhất khỏi nhóm dùng để ước lượng lợi ích của lựa chọn đó.
- Chỉ dùng traffic tương lai để mô phỏng và tạo nhãn trong train. Không đưa thông tin tương lai vào đầu vào H1.

## 5. Có nên thay đổi reward môi trường?

**Giữ reward hiện tại trong thử nghiệm đầu tiên.** Mỗi SFC được nhận đóng góp đúng một đơn vị vào tổng số request được phục vụ.

$$
r_t =
\begin{cases}
1 & \text{khi SFC được nhận},\\
0 & \text{ở bước trung gian, khi thất bại hoặc bị từ chối}.
\end{cases}
$$

Trừ trực tiếp chi phí tài nguyên theo dạng $1-\alpha CPU-\beta BW-\eta Holding$ có thể khiến agent từ chối một request dù việc nhận nó làm tăng AR. Với cùng chuỗi traffic và $\gamma=1$, tối đa tổng reward gốc tương ứng với tối đa số request được nhận.

Ưu tiên cải thiện cách dựng target và cách truyền thông tin về kết quả tương lai cho H1. Giữ nguyên cơ chế chuẩn hóa và trừ nền theo slot của v8 khi so sánh các nhánh. Nếu thử nhãn phụ ở mục 4, theo dõi loss phụ riêng và tiếp tục chọn checkpoint bằng AR.

## 6. Phân biệt phiên train chính và thử nghiệm chẩn đoán

### 6.1. Phiên train chính v8.2

Dùng [đặc tả v8.2](V8_2_PROPOSAL.md) làm chuẩn triển khai. Đổi luật ưu tiên sang S, tách nguồn khám phá và giảm learning rate sau episode 104. Giữ nguyên reward và cách dựng target. Đối chiếu ba chế độ trên cùng checkpoint.

Trong học chung, bốc một lần tại H1. GG có xác suất 1 − ε, còn HG, RG, GH và GR mỗi nhóm ε/4 theo [mục 3.2](V8_2_PROPOSAL.md#32-đo-chất-lượng-tín-hiệu-học). Warm-up dùng nguồn chung 80/20 và tắt STOP. Phân biệt nguồn dự kiến, nguồn thực thi và cờ trùng argmax dùng để cắt trace.

Đo kết quả request đầu bằng dấu `request_resolved` còn lại sau cắt, kể cả thất bại có reward 0. Tách STOP đầu trace khỏi thống kê theo nhóm. Khi so với v8, tính `trace_full_rate` trên toàn bộ mẫu H1 gồm STOP, chỉ đếm lý do `horizon` ở tử số. Đo `residual_override_rate` trên các quyết định greedy chọn request có ít nhất hai ứng viên cạnh tranh, ghi cả mẫu số.

| Quan sát | Kiểm tra tiếp theo |
|---|---|
| VR vượt V2 nhưng V3 không vượt VR | Luật mới có ích. Kiểm tra số ứng viên H1 có thể chọn và tỷ lệ quan sát kết quả thật trước khi đổi thuật toán. |
| V3 ít khác VR, nhiều trạng thái chỉ có một lựa chọn cạnh tranh | Đo dư địa cải thiện trong và ngoài giới hạn residual. |
| H1 khám phá nhưng ít trace chứa kết quả request đầu | Tách STOP, hủy do DP, cắt trước L1 và bootstrap trong request sau. Kiểm tra nguồn hành động từng cấp. |
| Slot muộn có ít mẫu | So tỷ lệ mẫu trong replay và minibatch với tỷ lệ quyết định phát sinh thật. Thử phân tầng nếu thiếu đại diện. |
| V2, VR và V3 cùng giảm | Kiểm tra E1, L1 và token hàng đợi. Dùng L1 cố định để cô lập H1. |

V2 dùng luật cũ với STOP, VR dùng luật mới với STOP và V3 dùng H1 greedy. Ưu tiên V3 − VR để đo giá trị của H1 so với luật khởi tạo. Đánh giá AR trên đủ 50 slot và riêng slot 20–49. Mốc và định nghĩa chi tiết nằm ở mục 3 và 7 của đặc tả chính.

Trên sáu mốc 96, 120, 144, 168, 192 và 200, H1 vượt luật khi chênh lệch AR gộp V3 − VR trung bình dương và dương ở ít nhất 4/6 mốc. Hòa không tính thắng. Ngưỡng V3 trung bình 51,10% quyết định chạy thêm seed. Báo cả khoảng dao động và độ lệch chuẩn mẫu của từng chế độ. Chọn checkpoint chính theo AR gộp V3 cao nhất, kể cả episode 8.

### 6.2. Đối chứng v8.1 khi cần cô lập H1

Bảng sau dành cho thử nghiệm riêng trên v8, dùng prior Small-first gốc. Khi áp dụng cùng thiết kế với checkpoint v8.2, giữ prior S của checkpoint và thay đối chứng V2 bằng VR.

| Thành phần | Thiết kế |
|---|---|
| Checkpoint khởi tạo | V8 episode 96, `runs/v8-g1-s1/best.pt` |
| Encoder E1 và L1 | Đóng băng, L1 luôn greedy |
| H1 | Bounded Residual DDQN, chỉ cập nhật `fusion`, `value` và `advantage` |
| Token hàng đợi | Đóng băng các lớp tạo token và embedding hàng đợi để giữ nguyên đầu vào L1 tại cùng trạng thái |
| Hệ số phạt L2 λ | 1,0 |
| Giới hạn residual δ | 0,002 |
| Hệ số chiết khấu γ | 1,0 |
| Replay | Lấy mẫu trải đều 50 slot sau khi thu đủ episode |
| Khám phá | Chỉ H1 khám phá trong nhánh đề xuất |
| Reward | Giữ nguyên reward môi trường |
| Target | Đo độ dài trace thực tế, sau đó thử target dài hạn và nhãn phụ từ mô phỏng riêng từng bước |

**Đánh giá trên cùng 16 trace validation, đủ 50 slot.** Kiểm tra luật đối chứng cho kết quả bất biến giữa các nhánh khi L1 và phần tạo token được đóng băng. Báo cáo AR gộp, AR từ slot 20, chênh lệch theo cặp với luật tương ứng, sai số chuẩn và số trace thắng. Theo dõi thời gian mô phỏng, tỷ lệ bootstrap sang L1 và mức bão hòa residual.

Nếu V3 vượt luật đối chứng ổn định, lặp lại với seed mô hình khác. Nếu V3 chưa cải thiện, kiểm tra dư địa thay đổi thứ tự và STOP trong và ngoài giới hạn residual trước khi chuyển sang PPO. Xem [kế hoạch cải thiện H1](H1_IMPROVEMENT.md) để đối chiếu các hướng tiếp theo.
