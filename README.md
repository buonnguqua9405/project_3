# HRL-GATv2 · Kho lưu v7 và v8

Hai phiên train trên Cogent Dense Hard, rate 50, seed 1, γ = 1. AR dưới đây gộp 16 trace validation, đủ 50 slot. Cả hai phiên hoàn thành 200 episode.

| Phiên bản | Checkpoint tốt nhất | Episode | AR validation |
|---|---|---:|---:|
| v7 | [g1-s1/best.pt](MO_HRL_gatv2/runs/g1-s1/best.pt) | 200 | 42,82% |
| v8 | [v8-g1-s1/best.pt](MO_HRL_gatv2/runs/v8-g1-s1/best.pt) | 96 | 51,68% |

Mã nguồn là bản v8 trước khi triển khai v8.2. Bản này đọc được trọng số v7 để đánh giá. Kho lưu chưa có mã huấn luyện v7 nguyên gốc. [Đề xuất v8.2](MO_HRL_gatv2/docs/V8_2_PROPOSAL.md) là tài liệu thiết kế.

## Đánh giá lại

Dùng Python 3.11. [requirements.txt](requirements.txt) ghi các phiên bản thư viện chính trong môi trường lưu trữ. Cài PyTorch phù hợp thiết bị và xem [hướng dẫn](MO_HRL_gatv2/docs/README.md). Có thể đánh giá trực tiếp bằng các file .pt trong Git.

```powershell
Set-Location MO_HRL_gatv2
python -B train.py --evaluate runs/g1-s1/best.pt --dataset val_cogent_hard_r50
python -B train.py --evaluate runs/v8-g1-s1/best.pt --dataset val_cogent_hard_r50
```

## Dữ liệu và kết quả

- [Dataset v1](MO_HRL_gatv2/datasets/v1) lưu các trace validation và test cố định. Train sinh traffic theo seed.
- Mỗi phiên có warmup.pt ở episode 8, best.pt, last.pt ở episode 200, log và kết quả baseline. [backup-ep48](MO_HRL_gatv2/runs/v8-g1-s1/backup-ep48) thuộc nhánh đầu đạt 50,87%. Khi tổng hợp nhánh tiếp tục, dùng bản ghi episode 48 sau cùng đạt 50,23%.
- [Sáu báo cáo test](MO_HRL_gatv2/runs) và [biểu đồ](MO_HRL_gatv2/result/v8_test_figures.pdf) dùng v8 episode 96. [Thử nghiệm λ](MO_HRL_gatv2/runs/h1-lambda-pilot) lưu kết quả và log.
