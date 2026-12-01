# YOLOX-tiny: setup và benchmark thực tế

Tài liệu và script được AI hỗ trợ thực hiện theo yêu cầu học viên. Đây là log kỹ thuật của phép chạy thật trên máy học viên; không thay thế phân tích hoặc báo cáo cá nhân. Core S1–S3 chạy độc lập với thử thách này.

## Nguồn, file và môi trường

- Source upstream: [YOLOX tag 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0), tải archive về `data/yolox/yolox-0.3.0.zip`, giải nén thành `data/yolox/source/`. SHA256 archive: `50b484d2fe08dd8d90fe66d41b71072eb10c7065a661086364b1482d98413bf6`.
- Weights upstream: [YOLOX-tiny release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth), lưu `data/yolox/yolox_tiny.pth`, 40.755.013 bytes, SHA256 `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0`.
- Ảnh duy nhất: [dog.jpg tag 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/assets/dog.jpg), lấy từ source archive tại `data/yolox/source/assets/dog.jpg`. SHA256 `5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866`.
- Windows 11; Python 3.12.6; RTX 3050 Laptop GPU 4 GB; driver 566.07; torch `2.7.1+cu126`; torchvision `0.22.1+cu126`; CUDA runtime 12.6; cuDNN 90701; OpenCV 4.13.0.
- Dependencies inference cài riêng trong `.venv`: loguru 0.7.3, win32-setctime 1.2.0, tabulate 0.9.0, thop 0.1.1.post2209072238, pycocotools 2.0.11. Export: onnx 1.17.0, onnxruntime-gpu 1.20.2. Các gói nền đã dùng: numpy 2.3.5, Pillow 11.0.0, opencv-python 4.13.0.92 (module cv2 báo 4.13.0); requirements bonus pin các phiên bản này để môi trường sạch có đủ dependency. Máy hiện tại cũng có opencv-python-headless cùng phiên bản 4.13.0.92, cả hai khai báo module `cv2` ở cùng vị trí; không thể phân biệt gói nào ghi file cuối cùng. Khi tái lập chỉ cài opencv-python từ requirements để tránh xung đột namespace.
- Không cài `pip install -e .` hoặc nguyên requirements cũ của YOLOX. Script thêm source vào `sys.path`, gọi model và preprocessing upstream, giữ PyTorch CUDA đã dùng cho core lab.

## Lệnh tái lập

Chạy từ root repo trong PowerShell. `.venv` CUDA đã được chuẩn bị bằng `submission/tools/requirements-gpu.txt`. Khi tạo môi trường sạch, dùng pip thông thường để cài cả dependency bắc cầu như protobuf, coloredlogs và flatbuffers; không dùng `--no-deps`. Không dùng Python CPU toàn cục để đo.

```powershell
.venv/Scripts/python.exe -m pip install -r submission/yolox/requirements-yolox.txt
.venv/Scripts/python.exe submission/yolox/setup_assets.py
.venv/Scripts/python.exe submission/yolox/benchmark.py --warmup 5 --repeats 20 --onnx
```

Các lệnh đã thực sự chạy trong phiên này gồm tải hai URL upstream bằng `urllib`, kiểm hash, cài bốn dependencies inference nêu trên với `--no-deps`, bổ sung `win32-setctime`, rồi cài `onnx==1.17.0 onnxruntime-gpu==1.20.2 --no-deps` và chạy `benchmark.py --onnx`. Script setup lưu cùng các file/hash để tái lập thao tác tải. `data/` bị Git ignore: không nộp archive, source tải về, weights hoặc model ONNX lớn.

Đã kiểm `pip install --dry-run -r submission/yolox/requirements-yolox.txt`: dependency của thop chấp nhận torch 2.7.1+cu126 hiện tại, không yêu cầu thay torch. Bản tqdm đã đo là 4.67.0 và được pin tương ứng. Reproduction dùng dependency resolution thông thường; các cài đặt `--no-deps` ở trên là lịch sử phiên có sẵn các dependency bắc cầu, không phải hướng dẫn cho môi trường sạch.

## Lỗi thực tế và cách xử lý

1. Kiểm tra dependency ban đầu thấy thiếu `loguru`, `tabulate`, `thop`, `pycocotools`, `onnx`; bản ONNX Runtime có sẵn là CPU 1.23.2, chỉ có Azure/CPU providers. Đã bổ sung dependencies vào `.venv`, không thay torch hoặc cài global.
2. Sau khi cài loguru với `--no-deps`, import YOLOX thất bại ở `loguru/_ctime_functions.py`: `ModuleNotFoundError: No module named 'win32_setctime'`. Đã cài `win32-setctime==1.2.0 --no-deps`; import `get_exp` và build YOLOX thành công, input size `(416, 416)`.
3. `pip install onnx==1.17.0 onnxruntime-gpu==1.20.1 --no-deps` thất bại: không có wheel 1.20.1 phù hợp Python 3.12 Windows trên index. Danh sách wheel có 1.20.2; chuyển sang phiên bản đó và cài thành công. [Tài liệu CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) liệt kê dòng 1.20.x tương thích CUDA 12.x/cuDNN 9 và PyTorch từ 2.4.
4. ONNX Runtime báo warning `ScatterND ... only guarantees to be correct if indices are not duplicated`. Không bỏ qua kiểm output: đã lưu sai lệch raw và kiểm detection so với PyTorch. Chưa có kiểm chứng dataset COCO hoặc mọi input.

## Phương pháp đo

Evidence gốc: [bench_20261201T201730Z.json](../../results/yolox/bench_20261201T201730Z.json), `status: complete`. Timestamp filename là UTC, tương ứng ngày 02/12/2026 tại GMT+7.

- Cùng pretrained weights, ảnh dog.jpg, input 416×416, confidence 0.3, NMS 0.3, class-agnostic. Batch 4 lặp cùng ảnh bốn lần: đây là microbenchmark, không phải tập đánh giá đa dạng.
- Mỗi cấu hình warmup 5 lượt, đo 20 lượt, đồng bộ CUDA trước/sau forward, báo median; giữ toàn bộ timing từng lượt trong JSON.
- Tách CPU decode/resize/preprocess, H2D, GPU forward, D2H và CPU NMS. NMS được cố ý chạy trên CPU trong script, khác cách demo upstream giữ output trên GPU; mọi cấu hình trong bảng dùng cùng cách này.
- End-to-end bắt đầu từ đọc/chuẩn bị ảnh CPU đến sau CPU NMS; không bao gồm thời gian xếp batch, tải model, tải weights hoặc cold start. Throughput không phải latency cho dịch vụ tương tác.
- Giữ CPU torch/OpenCV một thread trong mọi cấu hình. Không kết luận fp16/channels_last luôn nhanh hơn từ một máy và một lượt chạy.

| Batch | Precision | channels_last | CPU preprocess ms | GPU forward ms | CPU NMS ms | Tổng ms/batch | img/s end-to-end |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | fp32 | false | 5.920 | 15.237 | 1.398 | 25.247 | 39.609 |
| 1 | fp32 | true | 8.039 | 20.661 | 2.058 | 33.510 | 29.842 |
| 1 | fp16 | false | 7.886 | 26.059 | 1.913 | 37.815 | 26.445 |
| 1 | fp16 | true | 8.587 | 25.976 | 1.919 | 37.199 | 26.883 |
| 4 | fp32 | false | 29.885 | 22.144 | 8.619 | 67.442 | 59.311 |
| 4 | fp32 | true | 23.538 | 18.136 | 6.418 | 51.135 | 78.224 |
| 4 | fp16 | false | 20.710 | 18.907 | 5.583 | 51.677 | 77.404 |
| 4 | fp16 | true | 23.135 | 18.685 | 6.078 | 53.268 | 75.092 |

Median từng stage không nhất thiết cộng đúng median tổng; bảng tổng còn bao gồm H2D/D2H, chi tiết ở JSON. Baseline batch1 fp32 contiguous đạt 39.609 img/s. Cấu hình nhanh nhất đo được là batch4 fp32 channels_last, 78.224 img/s, khoảng 1.97× baseline; batch tăng là yếu tố chính. Ở batch1, fp16 và channels_last đều không giúp ích trong lượt đo này. Với batch4 cấu hình tốt nhất, CPU preprocessing 23.538 ms lớn hơn GPU forward 18.136 ms, thêm CPU NMS 6.418 ms: phần CPU giới hạn end-to-end sau khi tăng batch.

Tất cả tám cấu hình giữ ba detections và vượt tiêu chí khớp theo class, matching một-một, IoU ≥ 0.90, độ lệch score ≤ 0.05 so với fp32 batch1. Sai lệch phần tử raw vẫn được ghi nguyên trong JSON; không khẳng định raw tensor giống hệt hoặc độ chính xác COCO không đổi.

## Export ONNX và chạy GPU

Tham khảo [exporter upstream](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.3.0/tools/export_onnx.py); script dùng API hiện tại `torch.onnx.export(..., dynamo=False, opset_version=17)`, fixed shape `[1,3,416,416]`, decoded output, không export CPU NMS. Model tại `data/yolox/yolox_tiny_416.onnx`, SHA256 `9cd20b36da2af4102bc6160decda93ffb32d7c9bcbf58bb675e980fa92398ddc`; `onnx.checker.check_model` thành công.

ONNX Runtime load được CUDA EP; script không chấp nhận CPU fallback. Profile ghi 5.325 CUDA node events và không có CPU node event trong phép chạy này. Profile lớn nằm trong `data/yolox/ort_profile_2026-12-02_03-17-45.json`; JSON evidence nộp giữ số đếm provider và đường dẫn. Import torch trước ORT để dùng CUDA/cuDNN DLL đi kèm PyTorch, theo [hướng dẫn CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

So sánh công bằng tại batch1: input đã preprocess ở CPU → H2D → model → output CPU, không gồm preprocessing/NMS, 5 warmup và 20 samples:

| Runtime | Median ms | Nhận xét |
|---|---:|---|
| PyTorch fp32, cùng scope | 19.160 | raw samples giữ trong JSON |
| ONNX Runtime CUDA fp32 | 9.228 | khoảng 2.08× nhanh hơn trong scope này |

Sai lệch ONNX so với PyTorch: max absolute **1.920319**, mean absolute **0.001991** trên toàn raw output. Strict elementwise `allclose(atol=0.001, rtol=0.001)` **không đạt**; không báo hai raw output tương đương ở mức dung sai đó. Sau NMS, ba detections vẫn match: minimum same-class IoU **0.999803**, maximum score difference **0.001721**. Đây là kiểm chứng trên một ảnh mẫu, chưa phải chứng minh chất lượng trên dataset hoặc mọi box confidence thấp.
