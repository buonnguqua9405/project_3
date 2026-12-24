# Dataset v1 cho HRL-GATv2

Mỗi trace là một episode 50 slot. Train chỉ dùng Cogent Hard rate 50, mặc định 200 episode cho mỗi seed mô hình. Episode thứ i, tính từ 0, sinh traffic trên CPU với seed `30_000_000 + 100_000 * model_seed + i`. Log lưu seed. Đổi số episode không đổi đoạn đầu của chuỗi seed.

## Các tập cố định

[Manifest](../datasets/v1/manifest.json) lưu thông số, phiên bản PyTorch, SHA-256 của topology, file và từng trace, cùng kết quả từng baseline theo seed. Giữ các file .pt và manifest trong cùng thư mục. Bộ mở rộng đánh số 1–5 theo thứ tự trong bảng. Seed 42–44 và 101–106 chỉ dành cho thăm dò trước đây.

| Tập | Seed | Trace | Request | Trung bình/slot | Phương sai | Khả thi khi trống |
|---|---|---:|---:|---:|---:|---:|
| [val_cogent_hard_r50](../datasets/v1/val_cogent_hard_r50.pt) | 10000000–10000015 | 16 | 40054 | 50.07 | 52.17 | 99.68% |
| [test_cogent_hard_r50](../datasets/v1/test_cogent_hard_r50.pt) | 20000000–20000029 | 30 | 74947 | 49.96 | 50.37 | 99.73% |
| [test_cogent_hard_r30](../datasets/v1/test_cogent_hard_r30.pt) | 21001000–21001019 | 20 | 30027 | 30.03 | 30.34 | 99.73% |
| [test_cogent_hard_r70](../datasets/v1/test_cogent_hard_r70.pt) | 21002000–21002019 | 20 | 69410 | 69.41 | 67.07 | 99.71% |
| [test_cogent_normal_r50](../datasets/v1/test_cogent_normal_r50.pt) | 21003000–21003019 | 20 | 50206 | 50.21 | 48.65 | 99.35% |
| [test_conus_hard_r50](../datasets/v1/test_conus_hard_r50.pt) | 21004000–21004019 | 20 | 49890 | 49.89 | 52.03 | 99.16% |
| [test_nsf_hard_r50](../datasets/v1/test_nsf_hard_r50.pt) | 21005000–21005019 | 20 | 50001 | 50.00 | 48.99 | 87.45% |

Khi tạo, chương trình đối chiếu số request từng slot với mẫu Poisson theo seed, kiểm tra nguồn khác đích, SLA dương, chuỗi 1–5 VNF và holding 1–20 slot. Mỗi trace chỉ lưu request thật theo thứ tự slot cùng số lượng từng slot. Loader thêm padding khi ghép batch. Hash nội dung bỏ qua seed và phần đuôi VNF ngoài chiều dài thật.

Cột cuối đo tỷ lệ request có ít nhất một cách đặt trọn chuỗi trên mạng trống với các path ứng viên của môi trường. Tìm kiếm thử các nhánh còn khả thi theo cận DP, có tính tài nguyên tạm của các bước trước trong chuỗi.

## AR của sáu baseline

Mỗi ô ghi **AR toàn episode / AR từ slot 20**, đơn vị %. Cả hai số dùng tổng số nhận chia tổng số đến trong khoảng tương ứng. Khoảng sau gồm slot 20–49, giữ nguyên tài nguyên đang sử dụng từ 20 slot đầu.

| Tập | fifo-delay | fifo-balance | small-delay | small-balance | small-delay-stop | small-balance-stop |
|---|---:|---:|---:|---:|---:|---:|
| val_cogent_hard_r50 | 32.36 / 30.72 | 36.05 / 33.71 | 42.64 / 42.27 | 45.45 / 44.58 | 43.33 / 42.51 | 48.93 / 47.86 |
| test_cogent_hard_r50 | 32.29 / 30.45 | 36.00 / 33.63 | 42.97 / 42.27 | 45.65 / 44.28 | 43.41 / 42.33 | 48.94 / 47.52 |
| test_cogent_hard_r30 | 46.91 / 45.02 | 53.14 / 50.28 | 53.82 / 52.83 | 59.37 / 57.73 | 52.86 / 51.89 | 60.97 / 59.93 |
| test_cogent_hard_r70 | 24.77 / 23.16 | 27.52 / 25.52 | 36.94 / 36.65 | 38.69 / 37.91 | 37.76 / 36.85 | 41.73 / 40.47 |
| test_cogent_normal_r50 | 67.23 / 64.39 | 72.97 / 69.82 | 75.79 / 74.59 | 79.32 / 77.72 | 75.97 / 74.66 | 79.62 / 77.98 |
| test_conus_hard_r50 | 34.54 / 32.59 | 38.59 / 35.88 | 44.79 / 44.27 | 47.76 / 46.42 | 45.10 / 44.22 | 50.29 / 48.88 |
| test_nsf_hard_r50 | 19.11 / 19.18 | 23.70 / 23.52 | 26.58 / 26.66 | 30.23 / 30.39 | 26.35 / 26.29 | 29.75 / 29.66 |

Chọn checkpoint và chỉnh tham số chỉ trên validation. Khóa cấu hình và checkpoint trước khi chạy test một lần. Dùng cùng file cho mọi phương pháp và ghép theo seed khi tính chênh lệch AR từng trace. Xem [lệnh train và so sánh](README.md).

## Kiểm tra và tạo lại

Từ thư mục MO_HRL_gatv2, dùng PowerShell để xác minh file và đọc kết quả validation. Các lệnh này không cần trình biên dịch.

```powershell
$py = '..\hrl-vgae-remaster\.venv\Scripts\python.exe'
& $py -B build_dataset.py --verify
& $py -B baselines.py --dataset val_cogent_hard_r50
```

Thêm `--recompute` vào lệnh baselines để chạy lại bằng simulator PyTorch. Khi tạo bộ mới, chương trình dùng C++ để tăng tốc kiểm tra khả thi và chạy sáu baseline. Trong Developer PowerShell x64 của Visual Studio, biên dịch từ mã nguồn tại đây và ghi vào thư mục mới.

```powershell
New-Item -ItemType Directory -Force runs/kernel | Out-Null
cl /nologo /O2 /fp:precise /EHsc /LD /Fo:runs\kernel\baseline.obj baseline_kernel.cpp /link /OUT:runs\kernel\baseline.dll /IMPLIB:runs\kernel\baseline.lib
& $py -B build_dataset.py --kernel runs/kernel/baseline.dll --directory runs/rebuild-v1
```

Để tái lập kết quả v1, dùng các file đã đóng băng. Thay đổi phiên bản PyTorch có thể làm thay đổi traffic sinh từ cùng seed.
