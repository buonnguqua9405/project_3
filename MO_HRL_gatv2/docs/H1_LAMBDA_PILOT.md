# Ảnh hưởng của hệ số phạt L2 đến H1 khi cố định L1

**Kết luận** — Trên đủ 50 slot của 16 trace validation, λ = 1 và λ = 0,1 cho AR ngang quy tắc Small-first + STOP (chênh lệch +0,13 ± 0,11 và +0,03 ± 0,12 điểm phần trăm). λ = 0,01 kém hơn quy tắc 0,43 ± 0,14 điểm. Thứ hạng ở 5 slot đầu không đại diện cho cả episode. Giữ λ = 1, dừng quét λ và đo chỗ cải thiện của thứ tự request trước khi train thêm H1.

Đây là phép thử sàng lọc cho [kế hoạch cải thiện H1](H1_IMPROVEMENT.md). Số liệu 5 slot đầu lấy từ [results.json](../runs/h1-lambda-pilot/results.json), do [sweep_h1.py](../sweep_h1.py) tạo. Số liệu 50 slot lấy từ phép đo bổ sung mô tả ở mục 2.2. Không sử dụng tập test.

## 1. Câu hỏi và thiết kế thử nghiệm

Trong [Residual H1 v8](RESIDUAL_H1.md), λ là hệ số phạt L2 trên đầu ra Advantage trước tanh. Giảm λ cho phép mạng điều chỉnh mạnh hơn quanh quy tắc khởi tạo. Thử nghiệm kiểm tra liệu những thay đổi đó có giúp nhận thêm request khi giữ nguyên L1 hay không.

| Thành phần | Thiết lập |
|---|---|
| Trọng số ban đầu | [V8, episode 96](../runs/v8-g1-s1/best.pt), seed mô hình 1, γ = 1 |
| Phần được học | Chỉ `H1.fusion`, `H1.value` và `H1.advantage` |
| Phần cố định | E1, L1 và phần còn lại của H1, gồm attention và embedding hàng đợi |
| Khởi tạo mỗi nhánh | Đưa lớp cuối Advantage về 0, đồng bộ target với online và tạo Adam mới, learning rate 0,0003 |
| Prior và residual | α = 0,1, ngưỡng STOP 0,20, giới hạn score 0,60 và δ = 0,002 |
| Dữ liệu train | 8 môi trường, seed 30.100.200–30.100.207, ε = 0,30 khi thu mẫu |
| Replay | Thu một lần 1.000 mẫu H1, dùng chung cho ba nhánh. Cùng thứ tự lấy minibatch với seed 17 |
| Ngân sách | 100 lần cập nhật mỗi nhánh, minibatch 64 |
| Validation | Cogent Hard rate 50, 16 trace cố định. Phép đo gốc dùng slot 0–4 với 3.990 request, phép đo bổ sung dùng đủ 50 slot với 40.054 request |

**V2** chọn Small-first và STOP khi score nhỏ nhất vượt 0,20. **V3** dùng H1 greedy sau khi học. Cả hai dùng cùng L1 greedy. Script kiểm tra các trọng số đóng băng sau từng nhánh. Vì đã đặt lại lớp cuối Advantage, nhánh λ = 1 là đối chứng được huấn luyện lại trong phép thử này, khác với policy v8 nguyên bản tại episode 96.

## 2. Kết quả chấp nhận request

### 2.1. Năm slot đầu

| Chính sách | Số nhận | AR gộp | Số nhận so với V2 | Δ AR gộp (điểm %) | Thắng / hòa / thua V2 |
|---|---:|---:|---:|---:|---:|
| V2 | **2.751** | **68,95%** | — | — | — |
| V3, λ = 1 | 2.724 | 68,27% | −27 | −0,68 | 0 / 4 / 12 |
| V3, λ = 0,1 | 2.670 | 66,92% | −81 | −2,03 | 0 / 0 / 16 |
| V3, λ = 0,01 | 2.579 | 64,64% | −172 | −4,31 | 0 / 0 / 16 |

So với λ = 1, nhánh λ = 0,1 nhận ít hơn 54 request và nhánh λ = 0,01 nhận ít hơn 145 request. Không nhánh nào thắng V2 trên một trace. Nhánh λ = 1 hòa V2 trên 4 trace.

**Chênh lệch theo cặp trace trong 5 slot đầu**

| λ | Trung bình V3 − V2 (điểm %) | Sai số chuẩn (điểm %) |
|---:|---:|---:|
| 1 | −0,670 | 0,150 |
| 0,1 | −2,038 | 0,239 |
| 0,01 | −4,321 | 0,348 |

AR gộp tính trên tổng số request. Trung bình theo cặp cho mỗi trace trọng số bằng nhau, nên hai cách tính có thể lệch nhẹ. Sai số chuẩn chỉ phản ánh biến động giữa 16 trace với một seed mô hình.

### 2.2. Đủ 50 slot

Phép đo bổ sung dựng lại ba nhánh với cùng seed, replay và thứ tự minibatch. Loss từng update lệch dưới 10⁻⁸ so với log gốc, và số request nhận ở slot 0–4 khớp chính xác ở cả bốn chính sách. Vì vậy hai phép đo dùng cùng các policy, chỉ khác độ dài đánh giá.

| Chính sách | Số nhận | AR gộp | V3 − V2 theo cặp (điểm %) | Trace thắng V2 |
|---|---:|---:|---:|---:|
| V2 | 20.668 | 51,60% | — | — |
| V3, λ = 1 | 20.721 | 51,73% | +0,13 ± 0,11 | 10/16 |
| V3, λ = 0,1 | 20.679 | 51,63% | +0,03 ± 0,12 | 8/16 |
| V3, λ = 0,01 | 20.495 | 51,17% | **−0,43 ± 0,14** | 4/16 |
| H1 gốc của v8, episode 96 | 20.698 | 51,68% | +0,07 ± 0,12 | 9/16 |

Phần kém ở đầu episode được bù một phần hoặc toàn bộ ngay sau đó. Bảng dưới ghi V3 − V2 theo cặp trong từng khoảng slot.

| Khoảng slot | λ = 1 | λ = 0,1 | λ = 0,01 |
|---|---:|---:|---:|
| 0–4 | −0,67 ± 0,15 | −2,04 ± 0,24 | −4,32 ± 0,35 |
| 5–9 | +0,80 ± 0,41 | +1,04 ± 0,68 | +2,65 ± 0,50 |
| 10–19 | +0,12 ± 0,32 | +0,32 ± 0,44 | −0,99 ± 0,41 |
| 20–49 | +0,16 ± 0,17 | +0,10 ± 0,14 | −0,11 ± 0,23 |

Nhận ít request hơn lúc mạng còn trống để lại tài nguyên cho các slot sau. Đánh giá thứ tự request vì vậy cần đủ 50 slot. λ = 1 và λ = 0,1 chưa phân biệt được với nhau và với V2.

## 3. H1 thay đổi hành vi như thế nào?

| Chỉ số | λ = 1 | λ = 0,1 | λ = 0,01 |
|---|---:|---:|---:|
| Quyết định trùng Small-first + STOP | 94,63% | 82,00% | 70,18% |
| Chọn đúng request nhỏ nhất khi tiếp tục | 95,05% | 83,29% | 71,88% |
| Quyết định dừng hoặc tiếp tục trùng ngưỡng | 99,45% | 98,25% | 97,56% |
| Độ lệch chuẩn residual | 0,000093 | 0,000475 | 0,001070 |
| Tỷ lệ action có độ lớn residual trên 95% giới hạn | 0% | 0% | 1,44% |
| Đạo hàm trung bình qua tanh | 0,9972 | 0,9379 | 0,6777 |

Khi giảm λ, thay đổi lớn nhất nằm ở **thứ tự chọn request**. Mức trùng Small-first giảm hơn 23 điểm phần trăm, trong khi mức đồng thuận về STOP vẫn trên 97%. Các tỷ lệ trong bảng được đo quanh 5 slot đầu. Ở λ = 0,1, khoảng 18% quyết định khác quy tắc trong khi AR cả episode gần như không đổi. Có thể đổi thứ tự giữa các request có score gần nhau không mang lại lợi ích, điều này cần phép đo riêng ở mục 5.

**Hướng của phần học thêm.** Trên 256 trạng thái trong replay, tương quan trong từng trạng thái giữa residual và log thời gian giữ tài nguyên là +0,43 ở λ = 1, +0,58 ở λ = 0,1 và +0,66 ở λ = 0,01. H1 có xu hướng ưu tiên request giữ tài nguyên lâu, ngược với thành phần holding trong Small-first. Một cách giải thích là trace học quá ngắn để phản ánh chi phí giữ tài nguyên qua nhiều slot, nhưng điều này chưa được kiểm chứng.

AR ở mục 2.1 chỉ tính slot 0–4. Các chỉ số hành vi trong `rollout_h1` được [bộ đo H1](../h1_metrics.py) tích lũy đến khi cả 16 môi trường đều hoàn thành 5 slot. Các môi trường chạy nhanh hơn có thể đóng góp thêm quyết định ở slot kế tiếp.

## 4. Giới hạn và cách diễn giải

- **Replay chỉ chứa trạng thái đầu episode.** 1.000 mẫu H1 gồm 295, 315, 275 và 115 quyết định ở slot 0, 1, 2 và 3. H1 chưa học từ trạng thái mạng đã quá tải.
- Mỗi nhánh chỉ có 100 cập nhật với một seed mô hình. Sai số chuẩn chỉ phản ánh biến động giữa 16 trace.
- Ba nhánh học từ cùng replay cố định, không thu thêm trạng thái theo policy mới. Kết quả chưa cho biết λ nào tốt nhất khi học online trong 2.500–3.000 update hoặc 200 episode.
- **Khám phá chung làm mất tín hiệu của H1.** H1 và L1 dùng chung nguồn khám phá. Trong replay này, 95% trace bắt đầu bằng lựa chọn request ngẫu nhiên không chứa hành động L1 nào, và 99% lấy target từ giá trị ước lượng của L1. Với nguồn heuristic, hai tỷ lệ là 77% và 92%. Với nguồn greedy, mọi trace đều chứa hành động L1 và 42% lấy target từ L1. Cơ chế này đã được xác nhận, nhưng chưa đo được sửa nó có làm tăng AR hay không.

## 5. Thử nghiệm tiếp theo

1. **Giữ λ = 1 và dừng quét λ.** Loại λ = 0,01. Chưa có bằng chứng λ = 0,1 tốt hơn.
2. **Đo chỗ cải thiện của thứ tự và STOP** theo [mục 3 của kế hoạch H1](H1_IMPROVEMENT.md#3-đo-chỗ-cải-thiện-trước-khi-đổi-thuật-toán). Thử 12 luật mở rộng với L1 cố định, chọn trên trace train và xác nhận trên validation.
3. **Nếu còn chỗ cải thiện, sửa dữ liệu học của H1.** Để L1 luôn greedy khi H1 khám phá, và lấy replay trải đều cả 50 slot. Chỉ tách nguồn khám phá là chưa đủ, vì 1.000 mẫu đầu vẫn chỉ đến từ slot 0–3. Ghi tỷ lệ trace H1 chỉ dài một quyết định và tỷ lệ bootstrap sang L1 để kiểm tra thay đổi có tác dụng.
4. **Nếu không còn chỗ cải thiện,** giữ quy tắc cố định cho H1 và ưu tiên giảm dao động của L1 giữa các checkpoint, sau đó chạy thêm seed.

Mọi so sánh AR tiếp theo dùng đủ 50 slot, báo cáo thêm AR từ slot 20, V3 − V2 theo cặp và số trace thắng.

## 6. Tái hiện phép thử ngắn

Chạy từ thư mục `MO_HRL_gatv2` trong PowerShell. Dùng thư mục đầu ra mới để giữ nguyên kết quả gốc. Kiểm tra mã SHA-256 của checkpoint và file validation trong báo cáo gốc nếu các file đã được thay thế.

```powershell
$py = '..\hrl-vgae-remaster\.venv\Scripts\python.exe'
& $py -B sweep_h1.py --checkpoint runs/v8-g1-s1/best.pt --device cuda --samples 1000 --updates 100 --prefix 5 --out runs/h1-lambda-repeat
```

Đổi `--prefix 50` để tái hiện số liệu ở mục 2.2 với cùng thiết kế replay cố định. Script chưa có dòng H1 gốc của v8 và phép tính tương quan ở mục 3. Script hiện chưa triển khai nhánh tách nguồn khám phá ở mục 5.
