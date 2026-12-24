# Môi trường SFC và bộ sinh request cho Cogent / CONUS / NSF

Trong dữ liệu gốc, CONUS, NSF và Cogent là đồ thị vật lý. `rural` là cách đặt DC ở nhóm node có bậc thấp trên **đồ thị gốc**, trước khi thêm cạnh. Preset `nsf` dùng đồ thị NSF với DC kiểu rural. Gói cũng có preset `conus_rural`.

| Preset | Đồ thị | Phân bố DC | Node | DC | Số cạnh vô hướng | Diameter sau khi tăng cạnh |
|---|---|---|---:|---:|---:|---:|
| `cogent` | Cogent | uniform | 104 | 31 | 116 → 232 | 6 |
| `conus` | CONUS | uniform | 75 | 22 | 99 → 198 | 5 |
| `nsf` | NSF | rural | 14 | 5 | 21 → 42 | 3 |
| `conus_rural` | CONUS | rural | 75 | 23 | 99 → 198 | 5 |

Mỗi preset có sẵn ba mức `easy`, `normal` và `hard` (seed topology 0). Cách dựng theo dense Cogent: giữ các cạnh gốc, lấy mẫu thêm đúng bằng số cạnh gốc từ các cặp chưa nối, tăng 2× CPU/RAM/HDD tại DC, tính lại tối đa 5 ứng viên đường đi mỗi cặp node và hiệu chuẩn lại SLA trên đồ thị đã tăng cạnh. Gói dùng đúng ba file topology dense Cogent đã có của project trước. Các metadata `.json` ghi mapping node/DC và danh sách cạnh.

## Sinh request

```bash
pip install -r requirements.txt
python request_gen.py --topology data/conus_dense_hard.pt --envs 4 --slots 50 --rate 50 --seed 42 --out traffic/conus_hard_seed42.pt
```

Dùng `--device cuda` để sinh trực tiếp trên GPU. File xuất dùng tensor CPU để mở được ở máy khác. `arrival_rate` trong file là giá trị rate dùng khi sinh. Code dùng Poisson theo slot, source và destination là hai switch khác nhau, chuỗi có 1–5 VNF, holding time mặc định 1–20 slot, SLA dựa trên hiệu chuẩn độc lập. `hard` có bandwidth 1–20, `easy` và `normal` dùng khoảng 0–10 (chặn dưới bằng một số dương nhỏ).

## Dùng môi trường

```python
from gpu_topology import load
from request_gen import generate_traffic
from gpu_env import GPUEnvironment

device = 'cpu'  # hoặc 'cuda'
topology = load('data/nsf_dense_hard.pt', device)
traffic = generate_traffic(topology, envs=4, slots=50, rate=50, seed=42)
env = GPUEnvironment(topology, traffic, arrival_rate=50)
ready = env.ready()
```

Môi trường nhận các tensor batch. Gọi `env.select(request_ids, ready)` để chọn request đang chờ, `env.action_mask()` để lấy các action đặt VNF/định tuyến khả thi và `env.step(actions, mask)` để áp dụng action. `env.advance_empty_slots()` chuyển sang slot có request tiếp theo và cập nhật tài nguyên hết holding time. Cài đặt mặc định trả reward 1 khi commit request đã đặt xong và 0 khi dead-end. `env.metrics()` trả acceptance rate, cost, delay và holding time theo env.

## Dựng lại topology

```bash
python gpu_topology.py --preset cogent --scheme hard --seed 0
python gpu_topology.py --preset conus --scheme hard --seed 0
python gpu_topology.py --preset nsf --scheme hard --seed 0
```

`--preset conus_rural` đặt DC kiểu rural trên CONUS. Với cùng preset và seed, có thể tái sử dụng đường đi đã tính khi đổi mức tải qua `--path-cache data/conus_dense_hard.pt`. Mỗi lần build ghi file tensor `.pt` và metadata `.json`.

`gpu_env.py` và `request_gen.py` tách riêng khỏi model. Gói chỉ cung cấp môi trường, topology và bộ sinh traffic.
