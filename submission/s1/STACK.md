# Stack GPU của lượt đo

Tài liệu kỹ thuật có hỗ trợ AI; phiên bản lấy từ [env.json](../../results/env.json). Học viên cần tự kiểm chứng và giải thích được từng tầng.

```text
RTX 3050 Laptop GPU, VRAM 4096 MiB, compute capability 8.6 (sm_86)
  → NVIDIA driver 566.07 trên Windows 11
  → CUDA runtime 12.6 của wheel PyTorch
  → cuDNN 9.7.1 (torch báo 90701)
  → PyTorch 2.7.1+cu126 / torchvision 0.22.1+cu126
  → Python 3.12.6 trong .venv
  → ResNet-18, ảnh 64×64, pipeline của lab
```

`nvidia-smi` báo CUDA 12.7 là mức CUDA driver hỗ trợ, không phải bằng chứng đã cài CUDA Toolkit 12.7 hoặc đang dùng runtime đó. Lượt đo thực tế dùng `torch.version.cuda == '12.6'`. PyTorch ban đầu trên máy là `2.11.0+cpu`; bản CUDA được cài riêng trong `.venv`, không thay bản toàn máy. Driver có sẵn; bài này không tự cài driver nên không nhận bonus tự cài đầy đủ stack local.

## Wheel CUDA mới hơn driver

Không thể kết luận chỉ bằng việc hai số minor khác nhau: CUDA có cơ chế tương thích trong một số điều kiện. Nếu runtime hoặc tính năng thực sự vượt khả năng driver và không có cơ chế tương thích phù hợp, lỗi nằm ở ranh giới driver–runtime, thường được báo dưới dạng `CUDA driver version is insufficient for CUDA runtime version`, lỗi khởi tạo CUDA hoặc `torch.cuda.is_available()` không thành công. Đây không phải lỗi kiến trúc ResNet hay dữ liệu. Cách xử lý là chọn wheel tương thích hoặc cập nhật driver phù hợp, rồi kiểm lại phép tính CUDA thật. [Tài liệu tương thích NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/595/minor-version-compatibility.html).

## Binary chỉ có sm_90 trên GPU sm_86

Nếu các kernel chỉ có cubin `sm_90`, không có binary hay PTX phù hợp với GPU 8.6, RTX 3050 không chạy được chúng; khi launch thường gặp lỗi `no kernel image is available for execution on the device`. PTX nhắm compute capability cao hơn cũng không tự biến thành mã chạy trên GPU cũ hơn. Cần build lại cho `sm_86` hoặc dùng gói chứa kiến trúc phù hợp. Điều này khác với tương thích phiên bản driver/runtime. [CUDA platform và binary compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html).

## Bằng chứng kiểm chứng

- `nvidia-smi`: driver, model GPU và VRAM được lưu trong `env.json`.
- `.venv/Scripts/python.exe run.py check env`: CUDA available, capability `[8, 6]`.
- Phép nhân ma trận CUDA thật đã chạy và synchronize thành công trước baseline.
- [Baseline](../../results/s1/bench_baseline.json) và [lượt export](../../results/s1.json) có `valid: true`; inference của lượt export agreement 1.0.
- Cài lại đúng wheel theo [requirements-gpu.txt](../tools/requirements-gpu.txt), dựa trên [lệnh chính thức PyTorch](https://pytorch.org/get-started/previous-versions/).
