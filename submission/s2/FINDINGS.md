# FINDINGS · Section 2

Máy chạy S2: 4 CPU core, Python 3.13.16, `n_workers = 4` (số core `check local` gợi ý, ghi trong `predictions.yaml` trước khi đo).
Dự đoán được commit trước matrix (commit `S2: predictions ...`); file **không bị sửa** sau đó.

## 1. Dự đoán so với số đo (speed-up so với tuần tự, n = 4)

| workload | cách chạy | dự đoán | đo được | lệch | | vì sao |
|---|---|---:|---:|---:|---|---|
| w1_route_cost | threads | 0.95× | 0.97× | +2% | đúng (±25%) | W1 là Python thuần nên giữ GIL suốt lúc tính: chỉ một thread chạy tại một thời điểm, các thread còn lại chỉ thêm chi phí chuyển ngữ cảnh. |
| w1_route_cost | processes | 2.20× | 1.65× | -25% | lệch | Mỗi process có GIL riêng nên chạy song song thật; phần thiếu so với n× là chi phí spawn (khởi động Python mới, import lại code) và pickle tác vụ, cộng 16 tác vụ chia cho n worker không đều hẳn. |
| w1_route_cost | async | 1.00× | 0.94× | -6% | đúng (±25%) | Việc CPU nằm trong coroutine chặn event loop nên các coroutine không chạy chồng lên nhau: giống tuần tự. |
| w2_checksum | threads | 3.40× | 2.13× | -37% | lệch | hashlib nhả GIL khi băm khối lớn nên threads chạy song song thật; mức đạt được còn phụ thuộc số core và băng thông bộ nhớ. |
| w2_checksum | processes | 2.00× | 2.05× | +2% | đúng (±25%) | Song song thật, nhưng phải trả chi phí spawn + import + pickle; W2 mỗi tác vụ chỉ ~0.1 s nên chi phí cố định chiếm tỷ lệ lớn. |
| w2_checksum | async | 1.00× | 1.03× | +3% | đúng (±25%) | Giống W1: tính toán chạy ngay trong event loop nên không chồng lên nhau. |
| w3_remote_call | threads | 3.80× | 3.92× | +3% | đúng (±25%) | Thời gian chờ socket nhả GIL nên n thread chờ chồng lên nhau, gần n×. |
| w3_remote_call | processes | 3.00× | 3.46× | +15% | đúng (±25%) | Chờ IO chồng lên nhau tốt, nhưng chi phí spawn cố định so với tổng ~6 s làm thấp hơn threads. |
| w3_remote_call | async | 3.90× | 3.91× | +0% | đúng (±25%) | Semaphore(n) cho n cuộc gọi chờ cùng lúc trong một thread: gần n× và không tốn spawn, thường là cách rẻ nhất cho IO. |

Thời gian tuần tự đã đo: W1 3.26 s (16 tác vụ), W2 7.31 s (16 tác vụ), W3 5.83 s (96 cuộc gọi).
Hai ô lệch: **w1 processes** (đoán 2.20×, đo 1.65×: chi phí spawn + import cố định ~1 s so với tổng tuần tự 3.26 s ăn mất phần lớn lợi ích, và máy Kaggle có thể chỉ có 2 core vật lý) và **w2 threads** (đoán 3.40×, đo 2.13×: sha256 trên 160 MB × 16 bị giới hạn bởi core vật lý/băng thông bộ nhớ chứ không còn bởi GIL; mình chưa kiểm chứng riêng số core vật lý). Ô nào ghi *lệch* là ô mình đoán sai; lý do nằm ở cột cuối (chi phí spawn cố định, số core thực, băng thông bộ nhớ). Dự đoán sai không bị trừ điểm.

## 2. Spawn và các lỗi của code gốc

- `python run.py s2 spawn` với code gốc lỗi: `concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while the future was running or pending.`. Nguyên nhân: với `spawn`, process con **import lại** file; file gốc tạo pool ngay khi import nên mỗi con lại tạo pool. Sửa: đưa phần tạo pool vào `if __name__ == "__main__":` (giữ nguyên start method `spawn`).
- Matrix code gốc: 4/12 ô lỗi (w1/processes, w2/processes, w3/processes, w3/async). `run_processes` gửi một `lambda` sang process con; `lambda` không có tên import được nên pickle không gửi được. Sửa: hàm `_call` ở mức module, dùng `mp.get_context("spawn")`. `run_async` viết bằng `asyncio.Semaphore(n)` + `gather` (giữ đúng thứ tự). Sau sửa: 12/12 ô chạy.

## 3. Đường cong scaling và định luật Amdahl (W1, processes)

| n | thời gian (s) | S(n) | hiệu suất S/n | Amdahl với s = 0.489 |
|---:|---:|---:|---:|---:|
| 1 | 3.43 | 1.00× | 100% | 1.00× |
| 2 | 2.10 | 1.63× | 81% | 1.34× |
| 4 | 1.92 | 1.78× | 45% | 1.62× |
| 8 | 2.13 | 1.61× | 20% | 1.81× |

Fit `S(n) = 1 / (s + (1−s)/n)` bằng bình phương tối thiểu: **s ≈ 0.489** (dùng cả 4 điểm); chỉ dùng n ≤ 4 (số core thật) cho s ≈ 0.385.
Ý nghĩa: khoảng 49% thời gian là phần **không song song hóa được** (khởi động pool, spawn + import lại, pickle, chia 16 tác vụ không đều), nên dù thêm bao nhiêu process
speed-up tối đa chỉ ~2.0×. Với n = 8 lớn hơn số core (4) các process tranh nhau core nên đường cong dẹt đi.

## 4. Chia dữ liệu (shard)

| | trùng | mất | xử lý đúng một lần | lệch tải (max/trung bình) |
|---|---:|---:|---:|---:|
| code gốc | 278 | 3664 | 2058 | 1.36× |
| sau sửa | 0 | 0 | 6000 | 1.02× |

Hai lỗi riêng biệt: (1) `hash(str)` bị **salt riêng cho từng process** nên các worker không thống nhất kiện nào thuộc shard nào → có kiện bị trùng, có kiện không ai lấy.
Sửa bằng hash ổn định (sha1 của chuỗi). (2) khóa chia là **mã kho** nên kho HCM (~45% số kiện) dồn vào một worker. Sửa bằng cách băm cả mã kiện (duy nhất, phân tán đều).

## 5. Autoscaler: policy A (`cpu`, kiểu HPA) và policy B (`queue`)

Mô phỏng cố định `sim.py`, cùng trace, cùng T_cold cho hai policy. T_cold của mình = **0.3 s** (từ `results/s1.json`), seed trace = 1919.
Kết quả chính (`results/s2/autoscale_*_sim.json`): policy `cpu` p95 chờ **160.0 s**, 244 worker-giây, chi phí 31215;
policy `queue` p95 chờ **1.0 s**, 325 worker-giây, chi phí 325.
(Chi phí = worker-giây + 0.2 × số giây khách chờ quá SLO 2 s.)

| seed | T_cold | cpu p95 (s) | cpu worker-s | cpu chi phí | queue p95 (s) | queue worker-s | queue chi phí | cpu/queue |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1919 | 0.3 | 160.0 | 244 | 31215 | 1.0 | 325 | 325 | ×96.0 |
| 11 | 10 | 170.0 | 254 | 33202 | 3.0 | 560 | 598 | ×55.5 |
| 11 | 40 | 170.0 | 254 | 33202 | 19.0 | 1045 | 6143 | ×5.4 |
| 12 | 10 | 177.0 | 261 | 36411 | 2.0 | 540 | 545 | ×66.8 |
| 12 | 40 | 177.0 | 261 | 36411 | 23.0 | 1095 | 6883 | ×5.3 |
| 13 | 10 | 122.0 | 206 | 19537 | 3.0 | 490 | 547 | ×35.7 |
| 13 | 40 | 122.0 | 206 | 19537 | 19.0 | 1030 | 4466 | ×4.4 |

- policy `cpu`, cụm thật 60 s: p95 chờ 29.1 s, worker-giây 60, tác vụ chưa phục vụ khi hết giờ 694/1152.
- policy `queue`, cụm thật 60 s: p95 chờ 4.7 s, worker-giây 165, tác vụ chưa phục vụ khi hết giờ 0/1152.

**Vì sao policy CPU không phản ứng:** một worker IO-bound dù bận 100% chỉ dùng khoảng 15% CPU, nên số đo CPU không bao giờ tới ngưỡng 60% trong khi hàng đợi dài ra. Hàng đợi mới là tín hiệu đúng.
**Cách `policy_queue` hoạt động** (`lab/s2/policy.py`): ước lượng tốc độ đến λ = (tác vụ vừa phục vụ) + (thay đổi hàng đợi)/(giây giữa hai lần quyết định), làm mượt (EMA), cộng xu hướng
nhìn trước `min(T_cold, 20 s)` vì worker đặt hôm nay chỉ có ích sau T_cold; số worker mong muốn = ⌈λ/(8·0.85) + hàng đợi/(8·5 s)⌉, tính **tổng** (worker đang khởi động được đếm đúng một lần).
Scale-up ngay; scale-down chỉ sau khi khuyến nghị thấp hơn liên tục trong 0.75·T_cold, vì thả worker rồi gọi lại sẽ trả thêm một cold start. Không có hằng số nào gắn với một seed cụ thể.
**Đánh đổi:** policy `queue` dùng 1.3× số worker-giây của policy `cpu` (trả tiền cả worker đang khởi động và giữ worker thêm một lúc), nhưng p95 chờ giảm từ 160.0 s xuống 1.0 s và chi phí tổng (đã tính phạt chờ quá SLO) giảm 96.0×. T_cold càng dài thì phải nhìn trước càng xa, nên lợi thế của việc scale theo hàng đợi càng rõ.
