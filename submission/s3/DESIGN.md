# Thiết kế scale · phân loại ảnh kiện hàng LogiX-VN (100×)

Mọi con số bên dưới khớp `design.yaml`; số lấy từ S1/S2 ghi rõ nguồn. Phần "giả định" là **giả định**, không phải số đo.

## 1. Ứng dụng và tải

Mỗi kiện đi qua băng chuyền, camera chụp một ảnh → **gateway** (nhận ảnh, gọi model, trả làn gạt) → **gpu-classifier** (ResNet-18 ở ①, fp16, batch 256) →
**route-cost** (tính chi phí tuyến cho nhãn đó, Python thuần như W1) → lệnh gạt xuống PLC.

- λ peak = **1,600 req/s** (giả định: hiện 1 trạm ≈ 4 ảnh/s trung bình; 100× ≈ 400/s; cao điểm cuối ngày gấp 4×). Ngoài cao điểm ≈ 200 req/s.
- SLO: **p95 ≤ 300 ms** từ lúc nhận ảnh đến lúc có lệnh gạt: kiện trôi ~1 m/s và cơ cấu gạt cách camera ~0.5 m.
- Nếu giả định sai (ví dụ tải thật chỉ bằng nửa): số replica của cả ba tầng giảm gần một nửa, chi phí giảm theo; thiết kế vẫn đúng vì mọi con số tính từ λ bằng công thức bên dưới.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

| tầng | loại | bằng chứng |
|---|---|---|
| gpu-classifier | GPU-bound | ① baseline mỗi step chờ dữ liệu 6.9 ms (CPU tiền xử lý) rồi chuyển + tính 17.4 ms; sau khi bỏ nút thắt dữ liệu và sync, inference tăng ×18.7 so với baseline (1,652 → 30,886 img/s). Sau khi chuyển tiền xử lý lên GPU (fp16 + channels_last, batch 256): **30,886 img/s**, p95 7.3 ms/batch (`results/s1.json`). 1 T4 ở peak (≈ $0.53/giờ) so với 27 pod CPU của route-cost (≈ $4.59/giờ). |
| route-cost | **CPU-bound** | ② W1 (Python thuần) chạy 4.9 tác vụ/s/process; 4 process đạt S(4) = 1.78× (Amdahl s ≈ 0.49, xem FINDINGS). Một pod 4 vCPU ≈ **8.8 req/s** → đây là tầng cần nhiều pod nhất nếu không cache. |
| gateway | IO-bound | ② W3 (chờ 60 ms): async với n = 4 cho 16.1 cuộc gọi/s mỗi "ô"; một pod giữ 64 ô đồng thời → **1,030 req/s**. |

Bài học từ số đo: tầng đắt không phải GPU mà là logic Python thuần (route-cost); đường scaling W1 ở ② cho thấy phải thêm **process** (mỗi process một GIL), thêm thread không giúp. Vì vậy ý tưởng tiết kiệm chính là giảm số tác vụ Python phải tính (cache) thay vì thêm GPU.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W` (Little), λ = 1,600:

| tầng | share | X (req/s) | ρ | replicas peak | W (s) | L = λ·share·W |
|---|---:|---:|---:|---:|---:|---:|
| gateway | 1.0 | 1,030.1 | 0.6 | **3** | 0.07 | 112.0 |
| gpu-classifier | 1.0 | 30,885.7 | 0.7 | **1** | 0.0273 (p95 batch 7.3 ms + chờ gom batch 20 ms) | 43.68 |
| route-cost | 0.1 (cache hit 90%) | 8.76 | 0.7 | **27** | 0.2035 | 32.56 |

- **Headroom cold start:** một pod GPU mới cần cold start đo ở ① = 0.3 s (+ ~25 s kéo image, giả định). Trong T_cold = 0.3 s có thêm `λ·T_cold` = **482** ảnh đến; vì vậy không thể đợi
  tải lên rồi mới thêm pod: phải giữ replica tối thiểu = 2 (cũng để chịu hỏng một pod) và scale theo lịch trước 16h45.
- **Tín hiệu scale: hàng đợi, không phải CPU.** ② cho thấy policy CPU (kiểu HPA) có p95 chờ **160.0 s** còn policy hàng đợi chỉ **1.0 s** trên cùng trace và cùng T_cold:
  IO/GPU-bound làm CPU của pod thấp dù hàng đợi đang dài, nên scale theo CPU luôn phản ứng muộn.
- Không có LLM nên không cần tính VRAM weights + KV cache; ResNet-18 fp16 chỉ ~25 MB trọng số, VRAM không phải ràng buộc.

## 4. Kiến trúc

```mermaid
flowchart LR
  cam[Camera × nhiều trạm] --> gw[gateway<br/>Deployment · IO-bound<br/>scale: concurrency]
  gw -->|ảnh uint8| q[(hàng đợi + gom batch 256)]
  q --> gpu[gpu-classifier<br/>Deployment · 1×T4 / pod<br/>scale: queue_depth + lịch 16h45]
  gpu --> rc[route-cost<br/>Deployment · CPU-bound<br/>4 process/pod · cache (kho, tuyến)]
  rc --> plc[PLC gạt kiện]
  gpu -. shadow 5% .-> chk[so sánh dự đoán fp32]
```

Gateway là Deployment (không serverless) vì cold start serverless cộng thêm vào SLO 300 ms; model chạy fp16 trong Deployment dùng `readinessProbe` chỉ đạt sau khi nạp xong và chạy thử một batch.
Không dùng CPU làm tín hiệu scale cho hai tầng sau vì lý do ở mục 3. Hàng đợi nằm giữa gateway và GPU để gom batch (throughput) và hấp thụ cú tăng tải trong lúc pod mới khởi động.

## 5. GPU

- **Loại: T4, 1 GPU/pod, dedicated** (giả định máy chạy production giống T4 ở ①; nếu đổi GPU phải đo lại X). p95 ở ① là 7 ms/batch (fp16 + channels_last) nằm trong SLO 300 ms (kể cả 20 ms gom batch: 27 ms), nên T4 (rẻ, có tensor core fp16) đủ.
- **Vì sao dedicated, không time-slicing/MPS/MIG:** T4 **không hỗ trợ MIG** (chỉ A30/A100/H100); time-slicing không cô lập nên độ trễ p95 của bạn bị nhiễu bởi tải của team khác; MPS có chia được nhưng một pod
  fp16 ở batch 256 chạy ở ρ = 0.7 đã dùng GPU khá đầy. Với 2 pod, dedicated đơn giản nhất.
- **Dùng chung nhiều team:** nếu cụm GPU có team khác, đặt quota bằng Kueue (ClusterQueue có hạn mức 4 GPU cho tầng này, cho vay phần dư lúc ngoài cao điểm). Phần này là thiết kế, chưa triển khai trong manifest.

## 6. Manifest

Trong `manifests/`: `gpu-classifier.yaml` (Deployment + Service + PodDisruptionBudget, `nvidia.com/gpu: 1`, startup/readiness/liveness probe, trải đều theo zone),
`gpu-classifier-scaler.yaml` (KEDA: hàng đợi + lịch), `route-cost.yaml` (Deployment 4 process/pod + KEDA). `readinessProbe` của tầng GPU chỉ đạt khi model đã nạp và chạy thử một batch;
`startupProbe` cho phép ~150 s nạp (cold start đo ở ① là 0 s). Image là giá trị giữ chỗ.

## 7. Khi nó hỏng

1. **17h giờ cao điểm: tải tăng 4× trong vài phút, nhanh hơn cold start 0 s (+25 s kéo image) của pod GPU mới.** Phát hiện: độ dốc rps của gateway + độ sâu hàng đợi trước tầng GPU vượt λ·T_cold. Phản ứng: scale theo lịch lên trước 16h45 và giữ headroom ≈ 482 ảnh trong hàng đợi; policy theo hàng đợi (không theo CPU) cho phần còn lại.
2. **node T4 spot bị thu hồi hoặc GPU lỗi (Xid) giữa lúc đang chạy một batch.** Phát hiện: pod chuyển NotReady, DCGM báo Xid, số batch lỗi tăng. Phản ứng: yêu cầu có parcel_id nên thử lại an toàn (idempotent); PodDisruptionBudget + tối thiểu 2 replica ở 2 vùng; tầng gateway tự thử lại sang replica khác.
3. **bản model mới (fp16/compile) làm dự đoán lệch so với bản fp32 tham chiếu.** Phát hiện: chạy bóng (shadow) 5% lưu lượng, đo tỉ lệ dự đoán khớp; ngưỡng 98% như chốt chặn ở ①. Phản ứng: canary dừng ở 5% và tự rollback khi khớp < 98%.
4. **camera đổi cấu hình hoặc bẩn ống kính: ảnh tối hoặc sai kích thước, model tự tin sai.** Phát hiện: tỉ lệ ảnh có độ tin cậy < 0.5 và tỉ lệ ảnh sai kích thước theo từng camera. Phản ứng: đẩy kiện của camera đó sang làn kiểm tra thủ công, báo kỹ thuật viên; không gạt tự động.
5. **cache chi phí tuyến bị cũ sau khi đổi tuyến giữa ngày.** Phát hiện: so mẫu 1% chi phí tính lại với giá trị trong cache; tăng đột biến sai lệch. Phản ứng: TTL ngắn (5 phút) và xoá cache theo sự kiện đổi tuyến.

## 8. Chi phí và một phương án rẻ hơn

Giá giả định (cần kiểm tra lại lúc mua): T4 on-demand **$0.526/giờ** (tham khảo g4dn.xlarge), pod CPU 4 vCPU **$0.17/giờ**.

- GPU-giờ/ngày: **tối thiểu 48** (2 pod × 24 h), **peak 48** (1 pod × 24 h), ngày điển hình ≈ 48 (cao điểm 4 h).
- Ngày điển hình ≈ 37.4 triệu request, chi phí ≈ **$66/ngày** → **≈ $0.0018 / 1,000 request** (gồm cả GPU và CPU).
- **Phương án rẻ hơn A: cache chi phí tuyến theo (kho, tuyến).** Với cache hit 90%, tầng route-cost cần **27** pod thay vì **261** pod (không cache) ở peak; tiết kiệm khoảng **$258/ngày**.
  Giá phải trả: dữ liệu cũ khi đổi tuyến (xem failure mode 5) và thêm một thành phần phải vận hành. Điểm hòa vốn: cache đáng làm khi chi phí vận hành cache (máy chủ cache + công vận hành) nhỏ hơn **$258/ngày**; nếu hit-rate thật chỉ còn 50% thì số pod tiết kiệm giảm đáng kể và phải tính lại.
- **Phương án rẻ hơn B: T4 spot** (~$0.184/giờ, giả định giảm ~65%): GPU chiếm ≈ $25/ngày on-demand, spot còn ≈ $9/ngày. Giá phải trả: bị thu hồi bất ngờ
  (failure mode 2), nên vẫn giữ 2 replica on-demand làm nền và chỉ chạy phần peak trên spot.
