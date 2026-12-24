# HRL-GATv2 v8

Mô hình học thứ tự nhận SFC và chọn DC cùng đường đi để tối đa tỷ lệ chấp nhận (AR). Xem [đặc tả v8](ARCHITECTURE.md) và [môi trường Dense](ENVIRONMENT.md). Dữ liệu train được sinh từ topology có sẵn theo seed. Không cần pretrain.

## Chạy trong workspace Windows

Mở PowerShell tại thư mục gốc workspace. Dùng Python 3.11 trong venv hiện có.

```powershell
Set-Location D:\project3_final\MO_HRL_gatv2
$py = '..\hrl-vgae-remaster\.venv\Scripts\python.exe'
& $py -B -m unittest -v test_v8 test_datasets test_model test_baselines
```

Nếu dùng máy khác, cài PyTorch phù hợp thiết bị và các thư viện trong [env/requirements.txt](../env/requirements.txt). GATv2 được viết bằng PyTorch thuần. Dùng tên thư mục đầu ra mới cho mỗi lượt chạy.

### Kiểm tra nhanh toàn bộ quy trình

```powershell
& $py -B train.py --device cuda --episodes 4 --warmup 2 --envs 2 --slots 2 --rate 3 --batch 3 --min-replay 3 --validation 2 --debug --full --out runs/check
```

Lệnh này kiểm tra collector, hai giai đoạn học, validation và ghi checkpoint ở tải thấp. Không dùng AR của lượt này để so sánh với Cogent Hard 50 slot.

### Train chính thức

[H1 v8](RESIDUAL_H1.md) học phần điều chỉnh bị giới hạn bằng tanh. Các mặc định là `--prior-alpha 0.1 --prior-threshold 0.20 --prior-clip 0.60 --residual-bound 0.002 --residual-l2 1`. Phạt L2 giữ tanh không bão hòa. Sau warm-up, epsilon giảm từ 0,30 xuống 0,05 trong 60% giai đoạn học chung. Train từ đầu vào thư mục mới. Chỉ resume từ v8. Lệnh evaluate và compare vẫn đọc được v7, tự tắt prior và tanh cho v7.

```powershell
& $py -B train.py --topology cogent_dense_hard --device cuda --seed 1 --gamma 1 --out runs/v8-g1-s1 --full
```

Mặc định có 8 episode khởi động và 192 episode học chung. Mỗi batch gồm 8 môi trường, mỗi episode có 50 slot với rate 50. Hai buffer CPU chứa tối đa 50.000 và 200.000 trace. Minibatch 64 mỗi cấp. Nếu GPU thiếu bộ nhớ, thử `--batch 32 --envs 4`. Thay đổi batch môi trường cũng thay đổi số lần cập nhật theo episode. Giữ cùng cấu hình giữa các lần so sánh.

- `metrics.jsonl` ghi cấu hình, hash topology, traffic seed, AR, thời gian, thống kê STOP, DP và dung lượng tensor CUDA đỉnh của batch.
- `updates.jsonl` ghi loss, Q, sai số TD, gradient và thống kê trace theo lần cập nhật. Phần `high` có thêm `saturation` (tỷ lệ action bão hòa) và `raw_l2`. `loss` chỉ gồm loss TD, chưa cộng phạt L2.
- `last.pt` lưu trạng thái sau batch gần nhất. `best.pt` lưu lần có AR validation gộp cao nhất, ưu tiên lần sớm hơn nếu hòa. Validation mặc định ngay sau warm-up, mỗi 24 episode và cuối train.
- `--full` ghi thêm `resume.pt` chứa cả replay tại ranh giới batch. File này có thể lớn nhiều GB. Đảm bảo đủ RAM, dung lượng cho cả file cũ và file tạm. Chỉ dùng resume từ nguồn tự tạo đáng tin cậy vì file có đối tượng Python.

Nếu gián đoạn, chạy lại với cùng cấu hình và thêm `--resume`. Ví dụ với lệnh train chính thức ở trên

```powershell
& $py -B train.py --topology cogent_dense_hard --device cuda --seed 1 --gamma 1 --out runs/v8-g1-s1 --full --resume runs/v8-g1-s1/resume.pt
```

Batch đang chạy dở sẽ được chạy lại. Kiểm tra số step khi đọc log nối tiếp. Phép cộng song song trên CUDA có thể gây sai khác nhỏ giữa các lượt chạy.

### Đo L1 riêng và đọc log validation

Train chuẩn dùng 16 trace đóng băng trong [datasets/v1/val_cogent_hard_r50.pt](../datasets/v1/val_cogent_hard_r50.pt). Sáu baseline được tính trước trên đúng các file đã lưu. Train đọc kết quả từ manifest và ghi bản sao vào `validation_baselines.json`. Lệnh kiểm tra ngắn với slot hoặc rate khác mặc định dùng dữ liệu tạm, tách khỏi v1.

Ngay sau warm-up, chương trình lưu `warmup.pt` trước khi reset Value head và xét luôn mốc này khi chọn best. Mỗi lần validation đo tuần tự ba chế độ trên cùng traffic. Trong `metrics.jsonl`, đọc các dòng sau.

| Phase | Cách đọc |
|---|---|
| `validation_l1` | Chọn Small-first trong tập eligible, tắt STOP, L1 dùng argmax Q. So `delta_pp.small-balance` để xem L1 so với Load Balancing khi cùng thứ tự. |
| `validation_l1_stop` | V2 dùng Small-first + STOP nếu score nhỏ nhất vượt ngưỡng, L1 greedy. |
| `validation` | V3 dùng H1 và L1 cùng greedy, cho phép STOP. Chỉ AR gộp ở phase này được xét cho `best.pt`. |

`delta_pp` bằng AR của chế độ đang đo trừ AR từng baseline, tính theo điểm phần trăm. `joint_minus_l1_pp` bằng AR học chung trừ AR khi cố định Small-first trên chính checkpoint đó. Đọc `v3_minus_v2` để xem chênh lệch gộp, số trace thắng, trung bình và sai số chuẩn theo cặp. `h1` ghi mức trùng quy tắc, độ bão hòa và đạo hàm trung bình. `events.stop_random` trong phase joint đếm STOP do khám phá.

Để đánh giá riêng L1 trên checkpoint bất kỳ, dùng cùng seed và cấu hình traffic khi so sánh. Ví dụ dưới đây dùng hai seed validation đầu tiên của cấu hình train chuẩn.

```powershell
& $py -B train.py --evaluate runs/v8-g1-s1/warmup.pt --eval-order small-first --dataset val_cogent_hard_r50 --test-seeds 10000000 10000001
& $py -B train.py --evaluate runs/v8-g1-s1/best.pt --eval-order small-first --dataset val_cogent_hard_r50 --test-seeds 10000000 10000001
& $py -B train.py --evaluate runs/v8-g1-s1/best.pt --eval-order small-first-stop --dataset val_cogent_hard_r50 --test-seeds 10000000 10000001
& $py -B train.py --evaluate runs/v8-g1-s1/best.pt --eval-order learned --dataset val_cogent_hard_r50 --test-seeds 10000000 10000001
```

### Dữ liệu và quy tắc đánh giá

Xem [bảng các tập, kết quả kiểm tra và cách xây dựng](DATASETS.md) cùng [manifest](../datasets/v1/manifest.json). Mỗi episode train sinh mới trên CPU với seed `30_000_000 + 100_000 * model_seed + i`, i bắt đầu từ 0. Đổi ngân sách episode giữ nguyên seed từng episode. Không lưu file traffic train. Khởi động run mới khi chuyển từ checkpoint dùng lịch seed cũ.

```powershell
& $py -B build_dataset.py --verify
& $py -B baselines.py --dataset val_cogent_hard_r50
& $py -B train.py --evaluate runs/v8-g1-s1/best.pt --dataset val_cogent_hard_r50
```

`train.py --evaluate` và `compare.py` mặc định dùng validation. Để chạy test sau khi chốt mô hình, chỉ rõ `--dataset test_cogent_hard_r50` hoặc đường dẫn file .pt có manifest đi cùng. Khi train chỉ chấp nhận file validation. Khi đánh giá, `--test-seeds` chỉ chọn một tập con seed đã có trong file. `ar_from_20` dùng slot 20–49 tính từ 0, giữ nguyên các tài nguyên đã commit trong 20 slot đầu.

Mặc định `--envs 8` cho train và `--eval-envs 16` cho validation và đánh giá độc lập. Mỗi chế độ chạy cả 16 trace validation trong một nhóm. Nếu thiếu VRAM, giảm `--eval-envs 8` để chia thành hai nhóm. Trong `compare.py`, tên cũ `--envs` vẫn dùng được.

### So sánh hai gamma và sáu baseline

Đây là sáu lượt train dài. Không cần chạy lại nếu đã có checkpoint phù hợp.

```powershell
$models = @()
foreach ($seed in 1,2,3) {
    foreach ($gamma in '1','0.95') {
        $dir = "runs/v8-g$gamma-s$seed"
        if (-not (Test-Path "$dir/best.pt")) {
            & $py -B train.py --seed $seed --gamma $gamma --device cuda --out $dir
            if ($LASTEXITCODE -ne 0) { throw "Train failed $dir" }
        }
        $models += "$dir/best.pt"
    }
}
# Sau khi chốt tất cả checkpoint, chạy một lượt trên mỗi tập test
foreach ($file in (Get-ChildItem datasets/v1/test_*.pt)) {
    & $py -B compare.py @models --dataset $file.FullName --out "runs/report-$($file.BaseName).json"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed $file" }
}
```

Chỉ tái sử dụng checkpoint của các lượt đã hoàn thành. `compare.py` dùng kết quả sáu baseline lưu theo trace. Báo cáo có AR gộp, AR từ slot 20, chênh lệch điểm phần trăm với baseline, chênh lệch trung bình và sai số chuẩn theo cặp trace, thống kê theo seed mô hình và gamma. Mỗi báo cáo yêu cầu tên file đầu ra mới. Không chọn lại checkpoint hoặc tinh chỉnh dựa trên kết quả test.

## Cấu trúc

| File | Chức năng |
|---|---|
| [features.py](../features.py) | Lịch tài nguyên, DP theo tài nguyên, feature đồ thị và ứng viên |
| [h1_metrics.py](../h1_metrics.py) | Thống kê H1 greedy và so sánh theo cặp V3 với V2 |
| [model.py](../model.py) | E1, H1, STOP, pooling hàng đợi, L1 và hai head Dueling |
| [collector.py](../collector.py) | Vòng đời từng hàng, hủy sớm, khóa STOP theo slot, chọn nguồn khám phá |
| [replay.py](../replay.py) | Snapshot CPU dùng chung, cắt trace liên cấp, return theo slot |
| [learner.py](../learner.py) | MC, Double DQN, reset Value, cập nhật Polyak |
| [train.py](../train.py) | Train, validation, checkpoint, resume, evaluate |
| [compare.py](../compare.py) | So sánh các checkpoint với [baselines.py](../baselines.py) |
