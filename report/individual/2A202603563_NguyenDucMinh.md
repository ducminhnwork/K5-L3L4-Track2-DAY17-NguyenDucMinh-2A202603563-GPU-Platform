# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Đức Minh
- MSSV: 2A202603563
- Lớp: L3-Track2
- Email: 26ai.minhnd3@vinuni.edu.vn
- Link repo bài nộp: https://github.com/ducminhnwork/K5-L3L4-Track2-DAY17-NguyenDucMinh-2A202603563-GPU-Platform
- Ngày học Day17 theo lịch lớp: (xem LMS)
- Môi trường S1 và laptop S2: S1 chạy trên **Kaggle** (Tesla T4, compute capability sm_75, torch 2.11.0+cu130, CUDA 13.0).
  S2 và S3 chạy trên **cùng phiên Kaggle** (4 CPU core, Python 3.13.16) vì máy cá nhân dùng Python 3.9 (< 3.11 yêu cầu).
- Nguồn S1: **số đo GPU thật của mình** (không dùng fixture). `results/env.json` ghi dấu vân tay máy.

## 2. Tóm tắt cách làm

S1: đo baseline và profile trước (chờ dữ liệu 6.9 ms, tính 17.4 ms mỗi step), rồi bật từng thay đổi một, mỗi thay đổi một tag và một commit. Lượt được export: `cudnn-benchmark`.
S2: viết dự đoán 9 ô trước khi đo; chạy code gốc để lấy lỗi, sửa `demo_spawn`, `executors`, `shard`, viết `policy_queue`, đo lại matrix, scaling, shard, hai policy.
S3: thiết kế ứng dụng phân loại ảnh kiện hàng (dùng đúng model ở ①), sizing ba tầng bằng số đo của S1/S2.
Checkpoint hoàn thành: CP1–CP5. Giới hạn bằng chứng: S2 đo trên máy Kaggle (không phải laptop), số core và nhiễu của máy dùng chung ảnh hưởng speed-up; ngưỡng GPU của bộ chấm là tạm thời.

## 3. Kết quả và bằng chứng

### S1: GPU
[STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [s1.json](../../results/s1.json). Tag: baseline, gpu-prep, no-item-sync, channels-last, amp-fp16, infer-batch256, pin-memory, cudnn-benchmark, compile; export `cudnn-benchmark`.
So với baseline: train ×1.81, inference ×18.69; cold start 0.2 s → 0.3 s. Raw: `results/s1/bench_*.json`, `results/s1/profile_baseline_summary.json`.
Thay đổi không giúp ích và lượt bị loại được giải thích bằng số của chính mình trong OPTIMISE.

### S2: cụm worker
[predictions.yaml](../../submission/s2/predictions.yaml) (commit `S2: predictions ...` có trước mọi phép đo S2), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json).
Bằng chứng lỗi trước khi sửa: `submission/s2/evidence/`. Kết quả sau sửa: `results/s2/matrix.json`, `scale_w1_processes.json`, `shard.json`, `autoscale_cpu_sim.json`, `autoscale_queue_sim.json`.

### S3: thiết kế scale
[design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md), manifest trong [manifests/](../../submission/s3/manifests/). Ứng dụng: phân loại ảnh kiện hàng LogiX-VN ở 100× tải; tám câu hỏi được trả lời theo thứ tự trong DESIGN.md.

## 4. Quyết định kỹ thuật

- **Tiền xử lý lên GPU và dữ liệu `uint8`** là quyết định lớn nhất ở S1 vì profile cho thấy GPU đứng chờ CPU. Con số mình bảo vệ được: baseline chờ dữ liệu 6.9 ms/step (đo bằng `s1 profile`, trung vị của 35 step, đơn vị ms).
- **Scale theo hàng đợi thay vì CPU** (S2): trên cùng trace và T_cold = 0.3 s, p95 chờ 160.0 s (cpu) so với 1.0 s (queue). T_cold lấy từ `results/s1.json`; nếu T_cold tăng, phần nhìn trước và headroom `λ·T_cold` phải tăng theo.
- **Thiết kế ③:** λ peak = 1,600 req/s là giả định; replica GPU = ⌈λ/(X·ρ)⌉ với X = 30,886 img/s từ S1.

## 5. Khó khăn và cách xử lý

- Máy cá nhân dùng Python 3.9 trong khi lab cần ≥ 3.11 và S1 cần GPU: toàn bộ chạy trên Kaggle (GPU + Python 3.11+), kết quả đưa về repo bằng patch git để giữ lịch sử commit theo mốc.
- `run_processes` gốc gửi `lambda` qua pickle và `demo_spawn` gốc tạo pool lúc import: cả hai lỗi dưới `spawn`; sửa như trong FINDINGS mục 2. Lỗi gốc lưu ở `submission/s2/evidence/`.
- `shard` gốc: `hash()` khác nhau giữa các process và khóa theo kho gây lệch tải; xem FINDINGS mục 4.

## 6. Tự đánh giá

CP1–CP5 đã làm. `python run.py grade` (ước tính phần script, **không phải điểm chính thức**; ngưỡng GPU chưa hiệu chuẩn): **67/67**.

| mục | điểm |
|---|---:|
| s1.baseline valid on a GPU | 3/3 |
| s1.≥3 optimised runs, predictions unchanged | 6/6 |
| s1.infer speed-up 19.01× (floor 3.0× for Tesla T4) | 8/8 |
| s1.train speed-up 1.85×, loss not worse | 4/4 |
| s1.timings internally consistent | 2/2 |
| s1.results/s1.json exported from a real run | 2/2 |
| s2.predictions saved before measuring | 3/3 |
| s2.matrix: 12/12 cells ran | 6/6 |
| s2.demo_spawn runs under spawn | 3/3 |
| s2.shard: every parcel exactly once | 4/4 |
| s2.shard: imbalance 1.02× (≤ 1.25) | 3/3 |
| s2.queue policy cost vs reference on public seeds (×0.67, ×0.67, ×0.45, ×0.72, ×0.70, ×0.68; ≤ ×1.25 = full) | 8/8 |
| s2.w1 scaling curve measured (efficiency shape checked by TA) | 3/3 |
| s3.consistency checks 22/22 | 12/12 |

33 điểm do TA chấm (STACK/OPTIMISE, FINDINGS, DESIGN) và vấn đáp 2 phút chưa có. Công cụ AI: Claude (Anthropic) hỗ trợ viết code, notebook và bản nháp tài liệu; toàn bộ số đo do mình chạy trên Kaggle, và mình đã đọc lại, kiểm các con số trước khi nộp.

## 7. Tài liệu tham khảo

Repo đề bài (VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform) và các tài liệu trong `docs/`; CIFAR-10 (Krizhevsky 2009) qua torchvision; tài liệu PyTorch (AMP, channels_last, torch.compile); Kubernetes/KEDA cho manifest. Không dùng nguồn khác.
