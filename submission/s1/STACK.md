# STACK · từ phần cứng đến framework (máy chạy S1)

Nguồn: `results/env.json` (lệnh `python run.py check env`) và `nvidia-smi` trên cùng máy.

```
 tầng 5  Code của mình          lab/s1/pipeline.py, torchvision resnet18
            │  gọi
 tầng 4  PyTorch 2.11.0+cu130          wheel build cho CUDA runtime 13.0, cuDNN 92700
            │  gọi (cuda runtime + cuDNN nằm TRONG wheel)
 tầng 3  CUDA runtime 13.0 + cuDNN 92700
            │  nói chuyện qua
 tầng 2  Driver NVIDIA 580.178.04     hỗ trợ tối đa CUDA 13.0 (theo nvidia-smi)
            │  điều khiển
 tầng 1  GPU Tesla T4   compute capability sm_75, bộ nhớ 15360 MiB
```

Hệ điều hành: Linux 6.18.55+, Python 3.13.16, 4 CPU core.

Cách đọc: driver nằm ở tầng thấp, do hệ điều hành cài; CUDA runtime và cuDNN đi kèm trong wheel PyTorch. Một chuỗi chỉ chạy được khi
mỗi tầng trên **không đòi hỏi nhiều hơn** tầng dưới cung cấp: driver phải hỗ trợ CUDA runtime của wheel, và GPU phải nằm trong danh sách kiến trúc mà mã GPU của wheel đã được biên dịch.

## Câu 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, ở tầng nào?

Lỗi xuất hiện ngay khi PyTorch khởi tạo CUDA lần đầu (ví dụ `torch.cuda.is_available()` trả `False`, hoặc khi gọi `.to("cuda")`
báo kiểu *"The NVIDIA driver on your system is too old (found version ...)"* / *CUDA driver version is insufficient for CUDA runtime version*).
Lỗi nằm ở **ranh giới tầng 3 và tầng 2**: CUDA runtime (trong wheel) yêu cầu một phiên bản driver tối thiểu, mà driver đang cài thấp hơn.
Máy này cho thấy hai con số cần so: driver hỗ trợ tối đa CUDA **13.0**, wheel PyTorch dùng CUDA **13.0**.
Cách sửa: nâng driver, hoặc dùng wheel build cho CUDA thấp hơn. Code ở tầng 5 không liên quan.

## Câu 2. Image chỉ build cho `sm_90` chạy trên GPU của mình sẽ ra sao?

GPU của mình là **sm_75**. Mã GPU (kernel) trong image chỉ được biên dịch cho `sm_90` (kiến trúc Hopper, ví dụ H100) và không có PTX
tương thích ngược, nên khi chạy kernel đầu tiên CUDA báo lỗi kiểu *"no kernel image is available for execution on the device"*
(`cudaErrorNoKernelImageForDevice`). Lỗi nằm ở **tầng 1 và tầng 4**: kiến trúc của GPU so với danh sách kiến trúc mà thư viện đã biên dịch.
Driver và CUDA runtime vẫn bình thường, `torch.cuda.is_available()` vẫn có thể là `True`; lỗi chỉ hiện ra lúc chạy phép tính.
Cách sửa: dùng image/wheel có biên dịch cho `sm_75` (hoặc kèm PTX để driver biên dịch lại khi chạy).
