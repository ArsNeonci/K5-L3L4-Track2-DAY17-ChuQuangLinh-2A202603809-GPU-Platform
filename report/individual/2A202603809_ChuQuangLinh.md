# Báo cáo cá nhân · Lab 17 ·

## 1. Thông tin học viên

| Trường | Nội dung |
|---|---|
| Họ và tên | Chu Quang Linh|
| MSSV | 2A202603809 |
| Lớp | K5 L3B, Track 2;  |
| Email | 26ai.linhcq3@vinuni.edu.vn |
| Repo | [Repo bài thực hành](https://github.com/ArsNeonci/K5-L3L4-Track2-DAY17-ChuQuangLinh-2A202603809-GPU-Platform) |
| Ngày học Day17 | 01/12/2026 |
| Môi trường S1 | Windows 11, Python 3.12.6, RTX 3050 Laptop 4 GB, driver 566.07; `.venv` dùng PyTorch 2.7.1+cu126 và torchvision 0.22.1+cu126 |
| Môi trường S2 | Cùng laptop, Python 3.12.6; matrix/scaling dùng Python hệ thống, xem fingerprint trong `results/s2.json` |
| Nguồn S1 | GPU thật trên máy học viên, chạy qua công cụ tự động; không dùng fixture |

## 2. Tóm tắt cách làm

Luồng thực hành bắt đầu bằng kiểm tra stack GPU và đo pipeline gốc. Profile baseline tách thời gian chờ dữ liệu khỏi move+compute; sau đó từng thay đổi được đo bằng tag riêng và lưu cùng commit tương ứng. S2 so sánh Python thuần, thư viện C và IO qua matrix, rồi kiểm spawn, sharding và policy hàng đợi. S3 dùng throughput/cold start đã export, cộng phép đo preprocessing CPU và các giả định tải do học viên chọn để tính số replica.

Lượt S1 được chọn là `train64`: inference 5.151,37 ảnh/s, nhanh hơn baseline 2,89×; train 967,69 ảnh/s, nhanh hơn 1,45×. Agreement của inference với reference cùng weights là 100%; đây không phải accuracy trên bộ dữ liệu kiện hàng thật. Matrix S2 đủ 12/12 ô. Thiết kế S3 giả định peak 1.000 ảnh/s, trung bình 250 ảnh/s, SLO p95 500 ms và một GPU hoạt động.
## 3. Kết quả và bằng chứng

### S1 — GPU

| Nội dung | Bằng chứng |
|---|---|
| Stack và hai câu hỏi tương thích | [STACK.md](../../submission/s1/STACK.md) |
| Baseline và các thay đổi | [OPTIMISE.md](../../submission/s1/OPTIMISE.md) |
| Benchmark gốc | [bench_baseline.json](../../results/s1/bench_baseline.json) |
| Profile trước khi tối ưu | [profile_baseline_trace_summary.json](../../results/s1/profile_baseline_trace_summary.json) |
| Lượt được chọn | [bench_train64.json](../../results/s1/bench_train64.json), commit `b81a17c` |
| Input cho S2/S3 | [s1.json](../../results/s1.json) |

Các tag lần lượt là `baseline`, `amp`, `infer128`, `channels_last`, `numpy_preprocess`, `train64`. Một ví dụ thay đổi chưa giúp inference là AMP ở batch 16: 1.751,30 ảnh/s so với baseline 1.784,98 ảnh/s. Diễn giải nguyên nhân và giới hạn phép so sánh nằm trong OPTIMISE; cần chú ý khác biệt nhỏ giữa các lượt không đủ để kết luận nguyên nhân nếu chưa đo lặp lại.

Với batch 128, frozen benchmark chỉ có 16 mẫu và ghi maximum vào trường tên `p95_ms`; cold timer cũng không gồm đọc checkpoint từ ổ đĩa. 

### S2 — Cụm worker

| Nội dung | Bằng chứng |
|---|---|
| Dự đoán trước phép đo | [predictions.yaml](../../submission/s2/predictions.yaml); commit gốc `3687c56` |
| So sánh, Amdahl và autoscaler | [FINDINGS.md](../../submission/s2/FINDINGS.md) |
| Matrix 8 worker | [matrix.json](../../results/s2/matrix.json) |
| Scaling 1/2/4/8 process | [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) |
| Shard 6.000 kiện | [shard.json](../../results/s2/shard.json) |
| Hai policy | [CPU](../../results/s2/autoscale_cpu_sim.json), [queue](../../results/s2/autoscale_queue_sim.json) |
| Tổng hợp | [s2.json](../../results/s2.json) |

Bản gốc được commit trước matrix.  còn số và lý do giữ nguyên; phải đối chiếu bản nộp cuối với SHA đã lưu.

Shard không mất/trùng kiện, imbalance 1,0313×. Fit Amdahl cho `s ≈ 0,3467`; giá trị này phản ánh cả overhead của phép đo spawn/IPC, không chỉ phần code tuần tự. Với seed 1487 và cold start từ S1, policy CPU có p95 wait 221 s, policy queue 0 s trong mô phỏng bước 1 s. Chưa xác minh đường `--live`.

### S3 — Thiết kế scale

| Nội dung | Bằng chứng |
|---|---|
| Tám câu hỏi | [DESIGN.md](../../submission/s3/DESIGN.md), mục 1–8 |
| Số liệu có cấu trúc | [design.yaml](../../submission/s3/design.yaml) |
| Preprocessing CPU thực đo | [preprocess.json](../../results/s3/preprocess.json) |
| GPU serving | [serving.yaml](../../submission/s3/manifests/serving.yaml) |
| Kết nối dịch vụ | [service.yaml](../../submission/s3/manifests/service.yaml) |
| Autoscaling hàng đợi | [autoscaling.yaml](../../submission/s3/manifests/autoscaling.yaml) |

Ứng dụng được chọn là phân loại ảnh kiện hàng. Với utilization mục tiêu 0,7, tính toán hiện tại cho một replica CPU và một replica GPU ở peak. Giá GPU 0,50 USD/giờ là giả định ngân sách do học viên chọn, không phải báo giá thực tế. 

### Thử thách bổ sung

- [Log YOLOX và ONNX CUDA](../../submission/yolox/SETUP-yolox.md), kèm [benchmark thực đo](../../results/yolox/bench_20261201T201730Z.json): raw ONNX không đạt strict allclose 1e-3 dù detection mẫu vẫn match.
- [Gloo all-reduce](../../submission/bonus/gloo_allreduce.py), [kết quả](../../results/bonus/gloo_full.json): so công thức ring với bandwidth đo riêng bằng ping-pong; localhost không đại diện mạng nhiều máy.
- [Ray so với spawn](../../submission/bonus/ray_compare.py), [kết quả](../../results/bonus/ray_compare.json): tách warm throughput và chi phí khởi động.

## 4. Quyết định kỹ thuật

| Quyết định trong bản nháp | Căn cứ và đánh đổi |
|---|---|
| Chọn tag `train64` để export | Cả train và inference nhanh hơn baseline; loss tail 1,6493 so với 1,8721; agreement 1,0. Các lượt train lại weights nên không quy toàn bộ thay đổi inference cho một yếu tố duy nhất. |
| Dùng processes cho Python thuần | Matrix W1 processes 2,21×; threads khoảng 1,03×. Spawn/IPC làm speed-up thấp hơn lý tưởng 8×. |
| Scale theo queue thay vì CPU đơn thuần | Worker IO-bound có thể giữ CPU thấp khi backlog tăng; mô phỏng S2 cho khác biệt lớn về wait/cost. Policy không bảo đảm mọi trace hoặc serving thực tế đều có p95 bằng 0. |
| Chọn một GPU hoạt động | Lựa chọn tiết kiệm của học viên; không có HA khi GPU hỏng, cần durable queue và kiểm thủ công. |

Ví dụ một con số để luyện vấn đáp: `T_cold = 0,1833237 s` lấy từ `results/s1.json`, được frozen benchmark đo ở bước chuẩn bị model và batch đầu. Với tải giả định 1.000 ảnh/s, `λ × T_cold ≈ 183,32 ảnh`. Nếu tải tăng gấp đôi và cold start không đổi, lượng ảnh đến trong khoảng đó cũng tăng gấp đôi. Đây không phải thời gian boot GPU node hoặc cam kết SLO.

## 5. Khó khăn và cách xử lý

| Vấn đề thực tế | Cách xử lý đã thực hiện | Bằng chứng/giới hạn |
|---|---|---|
| PyTorch ban đầu là bản CPU | Tạo `.venv`, cài wheel CUDA 12.6, chạy phép tính GPU và `check env` | [env.json](../../results/env.json); driver đã có sẵn, không nhận bonus tự cài driver |
| Spawn bị WinError 5 trong sandbox | Chạy kiểm tra có quyền tạo pipe ngoài sandbox | [local.json](../../results/local.json); giữ start method spawn |
| Chứng chỉ nguồn CIFAR-10 hết hạn | Tải mirror Keras qua HTTPS và đối chiếu SHA256 | [prepare_data_mirror.py](../../submission/tools/prepare_data_mirror.py) |
| Profiler ban đầu không ghi được trace do thiếu thư mục | Ghi lại profile tag `baseline_trace` khi thư mục đã có | Summary lần đầu vẫn giữ; trace lớn không commit |
| Dependency YOLOX chưa phù hợp | Cài dependency vào `.venv`, giữ source tag/weights/hash và ghi lỗi cụ thể | [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md) |

## 6. Tự đánh giá

| Checkpoint | Trạng thái bằng chứng | Việc học viên cần tự hoàn thiện |
|---|---|---|
| CP1 | Có bằng chứng GPU và laptop | Giải thích được các tầng stack và MSSV/seed |
| CP2 | Baseline, profile, 5 lượt thay đổi, export, commit theo tag | Đọc lại và tự diễn giải OPTIMISE |
| CP3 | Matrix 12/12, scaling, dự đoán có commit trước đo | Khai nguồn AI của dự đoán; kiểm hash bản cuối và giải thích ô đoán sai |
| CP4 | Shard đúng, hai policy mô phỏng, export | Hiểu công thức cost và giới hạn chưa xác minh live |
| CP5 | Có YAML, ba manifest và bản nháp tám câu hỏi | Tự hoàn thiện thiết kế, giả định, sơ đồ; serving/SLO thực tế chưa được đo |

Kết quả [score_public.json](../../results/score_public.json) hiện ghi **67/67 phần script**. Đây là tự kiểm, không xác nhận 100/100: ngưỡng GPU còn tạm thời, TA chấm 33 điểm nội dung và vấn đáp, bonus cũng cần xét bằng chứng. Checker Windows từng có thể nhận nhầm `design.yaml` là `DESIGN.*`; phải có tài liệu `DESIGN.md` thật khi nộp và dùng [check_portable_submission.py](../../submission/tools/check_portable_submission.py) để kiểm tra tên file/hash.

Công cụ AI đã dùng là Codex cùng ba agent. AI đọc đề, hỗ trợ code, chạy lệnh trên máy học viên, chuẩn bị dự đoán theo yêu cầu, đề xuất lựa chọn S3, tính sizing, tạo tài liệu tham khảo và kiểm tra bằng chứng. Nhật ký phạm vi hỗ trợ nằm trong [ai_assistance.json](../../submission/tools/ai_assistance.json). Các số đo được script thực thi tạo ra.

## 7. Tài liệu tham khảo

- [RULES](../../RULES.md), [RUBRIC](../../RUBRIC.md), [CHECKPOINTS](../../CHECKPOINTS.md), [SUBMISSION](../../SUBMISSION.md): yêu cầu và tiêu chí của lab.
- [Danh mục nguồn kỹ thuật](../../submission/tools/sources.json): PyTorch CUDA, mirror CIFAR-10 và Kubernetes probes/HPA.
- [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/): cặp torch/torchvision và lệnh cài CUDA 12.6.
- [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/595/minor-version-compatibility.html): phân biệt khả năng driver/runtime.
- [YOLOX tag 0.3.0](https://github.com/Megvii-BaseDetection/YOLOX/tree/0.3.0) và [ONNX Runtime CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html): thử thách inference/export; xem log setup để biết source, weights và hash.
