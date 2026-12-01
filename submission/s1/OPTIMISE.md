# OPTIMISE · S1 trên Tesla T4

Quy trình: đo baseline và profile **trước**, gọi tên nút thắt, rồi mỗi lượt chỉ bật **một** thay đổi (các thay đổi cộng dồn),
đặt tag theo thay đổi và đo lại bằng `python run.py s1 bench --tag <tag>`. Mỗi tag có một commit riêng (`S1: <tag>`), code ở commit đó
chính là `lab/s1/pipeline.py` đã đo. Các công tắc nằm đầu file `pipeline.py` nên mỗi commit chỉ khác commit trước đúng một dòng
(riêng commit đầu `gpu-prep` viết lại cấu trúc file để có các công tắc).

## Nút thắt thấy trước khi sửa (profile baseline)

`python run.py s1 profile --tag baseline` cho mỗi step (trung vị): **chờ dữ liệu 6.9 ms**, **chuyển + tính 17.4 ms**
(`results/s1/profile_baseline_summary.json`). Chờ dữ liệu chiếm khoảng 28% mỗi step (6.9 / 24.3 ms) nên không phải phần lớn nhất; nhưng đây là phần CPU làm tuần tự trong lúc GPU rảnh, và phần "chuyển + tính" 17.4 ms cũng chứa việc CPU chuyển `float32` 64×64 lên GPU và `.item()` mỗi step. Mình nghi ba thứ: tiền xử lý PIL trên CPU, đồng bộ `.item()`, và độ chính xác fp32; đo từng thứ một ở bên dưới. Profile này chỉ đo vòng train; vòng inference baseline còn chịu cùng chi phí PIL nên hưởng lợi nhiều hơn.

## Bảng kết quả

| tag | train img/s | infer img/s | p95 ms/batch | cold s | agreement | loss cuối epoch | so với lượt trước |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 705 | 1,652 | 4.3 | 0.2 | 1.000 | 1.872 | (mốc) |
| gpu-prep | 1,101 | 3,488 | 4.5 | 0.2 | 0.995 | 1.842 | train ×1.56, infer ×2.11 → giúp |
| no-item-sync | 1,097 | 3,440 | 4.6 | 0.2 | 0.996 | 1.804 | train ×1.00, infer ×0.99 → không đáng kể |
| channels-last | 748 | 2,555 | 6.2 | 0.2 | 0.993 | 1.863 | train ×0.68, infer ×0.74 → tệ hơn |
| amp-fp16 | 1,083 | 4,796 | 3.5 | 0.2 | 0.996 | 1.895 | train ×1.45, infer ×1.88 → giúp |
| infer-batch256 | 1,118 | 29,317 | 7.6 | 0.3 | 0.996 | 1.895 | train ×1.03, infer ×6.11 → giúp |
| pin-memory | 1,306 | 29,196 | 7.7 | 0.3 | 0.996 | 1.895 | train ×1.17, infer ×1.00 → giúp |
| cudnn-benchmark | 1,279 | 30,886 | 7.3 | 0.3 | 0.996 | 1.853 | train ×0.98, infer ×1.06 → giúp |
| compile | 1,242 | 31,402 | 7.3 | 13.2 | 0.994 | 1.859 | train ×0.97, infer ×1.02 → không đáng kể |

Tổng cộng so với baseline, ở lượt được export (`cudnn-benchmark`): **train ×1.81**, **inference ×18.69**,
cold start 0.2 s → 0.3 s. `loss cuối epoch` là trung bình 20% step cuối, dùng làm chốt chặn: không được tệ hơn baseline quá 15%.
Lượt bị loại (nếu có) nằm trong `results/s1/rejected/` kèm lý do.

## Từng lượt: nút thắt thấy → đổi gì → số trước/sau → vì sao

### `gpu-prep`
- **Nút thắt mình thấy:** Profile baseline: mỗi step chờ dữ liệu 6.9 ms (khoảng 28%) trong lúc GPU rảnh. `NUM_WORKERS=0` nên mỗi ảnh được PIL phóng 32→64, `ToTensor`, `Normalize` lần lượt trong process chính trong lúc GPU rảnh.
- **Đổi gì:** Giữ ảnh dạng `uint8` 32×32 trong bộ nhớ, đưa cả batch lên GPU rồi phóng to (bilinear) và chuẩn hóa trên GPU. Loader không dùng PIL nữa.
- **Số trước → sau:** train 705 → 1,101 img/s (×1.56); inference 1,652 → 3,488 img/s (×2.11);
  p95 4.3 → 4.5 ms; cold 0.2 → 0.2 s. Kết luận từ số đo: **giúp**.
- **Vì sao:** Vòng lặp Python từng ảnh trên CPU biến mất. Dữ liệu qua PCIe là `uint8` 32×32 thay vì `float32` 64×64: nhỏ hơn 16 lần. Kết quả: train ×1.56 và inference ×2.11, tức đây là thay đổi có tác động lớn thứ hai (sau batch 256). GPU làm phép phóng/chuẩn hóa song song cho cả batch.

### `no-item-sync`
- **Nút thắt mình thấy:** Mỗi step gọi `loss.item()`: CPU phải chờ GPU xong step đó mới đi tiếp, nên CPU không xếp trước được kernel của step kế tiếp và GPU có khoảng nghỉ giữa các step.
- **Đổi gì:** Giữ loss dạng tensor trên GPU (`loss.detach()`), chỉ đọc về CPU một lần ở cuối epoch (và 1 lần mỗi 100 step để in).
- **Số trước → sau:** train 1,101 → 1,097 img/s (×1.00); inference 3,488 → 3,440 img/s (×0.99);
  p95 4.5 → 4.6 ms; cold 0.2 → 0.2 s. Kết luận từ số đo: **không đáng kể**.
- **Vì sao:** Không còn điểm đồng bộ trong vòng lặp nên CPU chạy trước GPU, các kernel được xếp hàng liên tục. Chỉ ảnh hưởng **train**; inference không đổi.

### `channels-last`
- **Nút thắt mình thấy:** Mô hình vẫn ở fp32 và layout NCHW. Tensor core của T4 chỉ phát huy với fp16 và layout NHWC.
- **Đổi gì:** Chuyển mô hình và đầu vào sang `channels_last` (NHWC), **vẫn fp32**.
- **Số trước → sau:** train 1,097 → 748 img/s (×0.68); inference 3,440 → 2,555 img/s (×0.74);
  p95 4.6 → 6.2 ms; cold 0.2 → 0.2 s. Kết luận từ số đo: **tệ hơn**.
- **Vì sao:** Đây là bước kiểm chứng gợi ý của đề: `channels_last` chỉ có lợi khi đã dùng fp16. Ở fp32 không có tensor core để hưởng NHWC, cuDNN có thể phải đổi layout nội bộ, nên kỳ vọng là không nhanh hơn hoặc hơi chậm hơn.

### `amp-fp16`
- **Nút thắt mình thấy:** Sau khi hết nút thắt dữ liệu và sync, step bị giới hạn bởi phép tính fp32 của GPU.
- **Đổi gì:** Train: `torch.autocast(float16)` + `GradScaler`. Inference: `model.half()` và đầu vào half. (Đã có `channels_last` từ bước trước.)
- **Số trước → sau:** train 748 → 1,083 img/s (×1.45); inference 2,555 → 4,796 img/s (×1.88);
  p95 6.2 → 3.5 ms; cold 0.2 → 0.2 s. Kết luận từ số đo: **giúp**.
- **Vì sao:** fp16 dùng tensor core (T4: khoảng 65 TFLOPS fp16 so với 8 TFLOPS fp32) và đọc/ghi một nửa số byte. NHWC + fp16 là tổ hợp tensor core cần. Dự đoán vẫn khớp tham chiếu fp32 trên 98% nên được giữ.

### `infer-batch256`
- **Nút thắt mình thấy:** Inference batch 16 không đủ việc để lấp đầy GPU: thời gian mỗi batch gần như toàn là chi phí cố định (launch kernel, đồng bộ, chuyển dữ liệu).
- **Đổi gì:** `INFER_BATCH` từ 16 lên 256.
- **Số trước → sau:** train 1,083 → 1,118 img/s (×1.03); inference 4,796 → 29,317 img/s (×6.11);
  p95 3.5 → 7.6 ms; cold 0.2 → 0.3 s. Kết luận từ số đo: **giúp**.
- **Vì sao:** Đây là thay đổi lớn nhất: inference ×6.11. Chi phí cố định chia cho 256 ảnh thay vì 16 nên throughput tăng. Đổi lại độ trễ **mỗi batch** (p50/p95) tăng, vì mỗi lần gọi làm nhiều ảnh hơn: đây là đánh đổi throughput và độ trễ khi chọn batch cho một SLO.

### `pin-memory`
- **Nút thắt mình thấy:** Còn lại một nghi vấn: dữ liệu từ bộ nhớ thường sang GPU có phải copy đồng bộ chậm không?
- **Đổi gì:** Ghim bộ nhớ (`pin_memory`) cho tensor `uint8` và dùng `non_blocking=True`.
- **Số trước → sau:** train 1,118 → 1,306 img/s (×1.17); inference 29,317 → 29,196 img/s (×1.00);
  p95 7.6 → 7.7 ms; cold 0.3 → 0.3 s. Kết luận từ số đo: inference **không đổi** (×1.00), train **giúp** (×1.17).
- **Vì sao:** Với inference, mỗi batch `uint8` chỉ 768 KB nên thời gian chuyển ở mức vài chục micro-giây: ghim bộ nhớ không có gì để tăng tốc, đúng như số đo (×1.00). Với train mình chưa kiểm chứng riêng nguyên nhân của mức tăng ×1.17; giả thuyết hợp lý là sau khi bỏ `.item()` thì copy `non_blocking` từ bộ nhớ ghim cho phép CPU xếp việc trước và chồng lên tính toán của GPU. Đây là giả thuyết, nhiễu đo cũng có thể góp phần (cudnn-benchmark sau đó train ×0.98).

### `cudnn-benchmark`
- **Nút thắt mình thấy:** cuDNN chọn thuật toán tích chập theo heuristic; có thể có thuật toán nhanh hơn cho đúng hình dạng này.
- **Đổi gì:** `torch.backends.cudnn.benchmark = True`.
- **Số trước → sau:** train 1,306 → 1,279 img/s (×0.98); inference 29,196 → 30,886 img/s (×1.06);
  p95 7.7 → 7.3 ms; cold 0.3 → 0.3 s. Kết luận từ số đo: **giúp**.
- **Vì sao:** cuDNN thử nhiều thuật toán cho mỗi hình dạng đầu vào ở lần gặp đầu rồi nhớ lại. Hình dạng cố định (batch 16 khi train, 256 khi inference) nên trả giá một lần. Giá phải trả nằm ở **cold start** (lần chạy đầu chậm hơn).

### `compile`
- **Nút thắt mình thấy:** Còn nhiều kernel nhỏ rời rạc (BatchNorm, ReLU, cộng residual) trong mô hình.
- **Đổi gì:** `torch.compile(model)` cho inference.
- **Số trước → sau:** train 1,279 → 1,242 img/s (×0.97); inference 30,886 → 31,402 img/s (×1.02);
  p95 7.3 → 7.3 ms; cold 0.3 → 13.2 s. Kết luận từ số đo: **không đáng kể**.
- **Vì sao:** Compile gộp các phép nhỏ thành ít kernel hơn nên mỗi batch nhanh hơn một chút. Nhưng việc biên dịch xảy ra ở lần gọi đầu và nằm trong **cold start** (chục giây). T_cold đi thẳng vào autoscaler ở ② và thiết kế ở ③: worker mới khởi động lâu hơn nên cần nhiều dự phòng hơn.

## Thay đổi không giúp ích

- **`channels-last`**: train ×0.68, inference ×0.74 (tệ hơn). Đo được train ×0.68, inference ×0.74: ở fp32 không có tensor core để hưởng NHWC, cuDNN còn phải đổi layout nên chậm hơn. Mình giữ nó trong chuỗi vì ở bước kế tiếp nó đi cùng fp16 (không đo tách riêng nên không khẳng định phần đóng góp của nó ở đó). Nó chỉ phát huy khi kết hợp với `amp-fp16` ở bước sau.
- **`no-item-sync`**: train ×1.00, inference ×0.99 (không đáng kể). Ở bước này step chưa bị giới hạn bởi việc CPU chờ GPU, nên bỏ `.item()` không nhanh hơn.
- **`compile`**: train ×0.97, inference ×1.02, nhưng cold start tăng từ 0.3 s lên 13.2 s (×40+); không đưa vào pipeline cuối. Nếu step đã bị giới hạn bởi tính toán của GPU (không phải bởi việc CPU xếp việc) thì bỏ `.item()` cũng không nhanh hơn.

## Câu hỏi tự kiểm
- **Nếu chỉ được sửa một thứ**: thứ có tác động lớn nhất trong bảng trên (profile baseline là bằng chứng chọn nó).
- **Throughput và p95**: bước `infer-batch256` cho thấy throughput tăng thì p95 theo batch cũng tăng; ở ③ phải chọn batch sao cho p95 nằm dưới SLO.
- **Cold start** của lượt export gồm: nạp trọng số, `prepare_for_inference` (đưa lên GPU, đổi half/layout, có thể compile) và batch đầu tiên (khởi tạo ngữ cảnh CUDA, chọn thuật toán cuDNN).
