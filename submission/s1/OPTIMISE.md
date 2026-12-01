# S1 — đọc profile, tối ưu và bảo vệ số liệu

## 1. Phạm vi và cách đọc các con số

Thực nghiệm chạy ResNet-18 trên RTX 3050 Laptop GPU 4 GB, torch 2.7.1+cu126, torchvision 0.22.1+cu126. Cả sáu tag đều có `valid: true`, `train.valid_device: true` và `infer.valid_device: true`; không dùng fixture hoặc CPU dev mode. Mỗi tag train một epoch 10.000 ảnh, inference trên 2.000 ảnh. Nguồn môi trường: [env.json](../../results/env.json).

- **Train img/s** = 10.000 / wall time train có synchronize; gồm việc lấy batch, chuyển dữ liệu và tính toán trong epoch.
- **Infer img/s** là throughput end-to-end của pass đo sau warmup, gồm DataLoader, chuyển ảnh, forward và thu prediction; không phải chỉ GPU kernel throughput.
- **`p95_ms` trong JSON** đo khoảng gọi `infer_step` và synchronize theo batch; H2D ở trước timer này. Không dùng trực tiếp nó làm p95 toàn request có decode, queue và network. Với batch128, chỉ có 16 batch; benchmark frozen đi vào nhánh ít hơn 20 mẫu và ghi **maximum** vào trường `p95_ms`, không phải một ước lượng p95 đáng tin cậy từ nhiều mẫu.
- **Cold start** ở đây bắt đầu sau khi checkpoint đã được đọc vào CPU: tạo model, `load_state_dict`, prepare/đưa model lên GPU, lấy batch đầu và forward đầu rồi synchronize. Nó không gồm tải image container, Python startup, import torch hoặc đọc checkpoint bằng `torch.load` từ ổ đĩa. Vì vậy không coi 0,183 s là cold start Kubernetes đã được đo.
- **Loss tail mean** là trung bình loss của 20% step cuối, không phải validation accuracy. **Agreement** so pipeline của mỗi tag với fp32 reference dùng **chính weights của tag đó**, không so predictions cuối với model đã train ở baseline.

## 2. Bằng chứng có trước thay đổi và profile baseline

[Profile baseline gốc](../../results/s1/profile_baseline_summary.json) ghi timestamp `1796155534.0968926`, trước raw baseline benchmark timestamp `1796155540.1463308` và trước benchmark AMP timestamp `1796155621.151545`. Code baseline chưa đổi, hash `39106c29a962b173`. Vì vậy có bằng chứng đã profile baseline trước chuỗi sửa code. Tuy nhiên tài liệu này được soạn sau các thí nghiệm; các giả thuyết dưới đây là **cách giải thích có thể kiểm chứng**, không phải bản ghi contemporaneous của học viên.

Profile baseline báo median chờ dữ liệu **6,936100 ms/step**, move+compute **25,454900 ms/step**. Tỷ lệ từ hai median là xấp xỉ **21,41% / 78,59%**. Đây là tỷ lệ giữa các median stage, không phải phân rã chính xác tổng thời gian epoch. Nhóm move+compute lớn hơn, nhưng nhóm đó gộp H2D và tính toán; riêng summary chưa đủ để kết luận kernel nào hoặc PCIe là nút thắt.

[Profile bổ sung có trace](../../results/s1/profile_baseline_trace_summary.json), tag `baseline_trace`, vẫn trước AMP, cho chờ dữ liệu **4,440300 ms** và move+compute **20,106700 ms**. Khác biệt giữa hai lượt cho thấy timing có nhiễu và overhead profile. Trace local là `results/s1/trace_baseline_trace.json`, bị Git ignore vì lớn. Profile loop frozen dùng bước fp32 baseline; không coi nó là profile AMP hoặc một phép đo speed-up của pipeline cuối.

Giả thuyết để thử theo thứ tự: AMP có thể giảm phần compute; batch inference lớn hơn có thể tăng mức tận dụng GPU; layout phù hợp có thể giảm chi phí convolution; CPU preprocessing vẫn cần xem xét vì DataLoader xuất hiện trên đường end-to-end. Đây là các hướng thử, chưa phải kết luận từ profile.


## 3. Bảng kết quả đầy đủ và mốc code

Speed-up trong bảng đều lấy tag chia **baseline**, không chia tag ngay trước. Throughput hiển thị ba chữ số thập phân; loss sáu chữ số; p95/cold lần lượt bốn/sáu chữ số. Phép tính dùng số đầy đủ trong JSON.

| Tag / raw evidence | Train img/s | Train × | Infer img/s | Infer × | Agreement | Loss tail | p95 field ms/batch | Cold s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [baseline](../../results/s1/bench_baseline.json) | 669,372 | 1,000 | 1.784,981 | 1,000 | 1,0000 | 1,872057 | 6,1029 | 0,149358 |
| [amp](../../results/s1/bench_amp.json) | 697,944 | 1,043 | 1.751,303 | 0,981 | 0,9985 | 1,807112 | 7,3588 | 0,135337 |
| [infer128](../../results/s1/bench_infer128.json) | 690,656 | 1,032 | 2.843,872 | 1,593 | 0,9990 | 1,807112 | 10,0701 | 0,219680 |
| [channels_last](../../results/s1/bench_channels_last.json) | 674,820 | 1,008 | 2.927,526 | 1,640 | 0,9990 | 1,846485 | 7,6370 | 0,197446 |
| [numpy_preprocess](../../results/s1/bench_numpy_preprocess.json) | 714,761 | 1,068 | 3.612,186 | 2,024 | 0,9990 | 1,846485 | 8,3165 | 0,233623 |
| [train64](../../results/s1/bench_train64.json) | 967,685 | 1,446 | 5.151,372 | 2,886 | 1,0000 | 1,649333 | 7,0301 | 0,183324 |

Các thay đổi là tích lũy, mỗi mốc thêm một yếu tố so với mốc ngay trước. Tất cả giữ `IMAGE_SIZE=64`, `NUM_WORKERS=0`.

| Tag | Batch train/infer | Commit chứa code và bằng chứng | `pipeline_sha` ghi trong raw JSON |
|---|---|---|---|
| baseline | 16 / 16 | `cc6487a` | `39106c29a962b173` |
| amp | 16 / 16 | `430dc49` | `69325a55bc21c5bb` |
| infer128 | 16 / 128 | `ef25832` | `ac57dff39dd38a8f` |
| channels_last | 16 / 128 | `b65abcb` | `3ebc9be3a8cc4c28` |
| numpy_preprocess | 16 / 128 | `2d11ba9` | `13140f9ad3cdf661` |
| train64 | 64 / 128 | `b81a17c` | `4ef20fde366380be` |

Đã tính SHA256 của `git show <commit>:lab/s1/pipeline.py` và đối chiếu 16 ký tự đầu với cả sáu raw JSON: đều khớp. Dùng `git show <commit>:lab/s1/pipeline.py` để xem đúng code của tag; không dùng code cuối để mô tả mọi lượt.


## 4. AMP: một thay đổi không giúp inference batch nhỏ

**Giả thuyết:** profile gộp move+compute chiếm phần lớn median step; RTX 3050 có khả năng tính fp16 nên thử AMP để giảm thời gian tính. Profile summary chưa chứng minh Tensor Core đang là nút thắt hoặc AMP chắc chắn có lợi.

**Đổi gì:** commit `430dc49` thêm autocast fp16 cho train/infer, GradScaler cho train; giữ batch16, preprocessing, worker và optimizer. Đây là một yếu tố precision, gồm các thành phần cần đi cùng nhau để train ổn định.

**Đo được:** train 669,372 → 697,944 img/s, tăng **4,27%**; inference 1.784,981 → 1.751,303 img/s, giảm **1,89%**. p95 field tăng 6,1029 → 7,3588 ms. Agreement 0,9985 vẫn qua ngưỡng 0,98; tail loss 1,807112 so baseline 1,872057.

**Diễn giải có giới hạn:** ở batch16/ảnh64×64, lợi ích compute có thể chưa bù chi phí autocast/cast và dispatch, trong khi CPU data path vẫn tồn tại. Timing giữa các lượt có nhiễu; không có nhiều repeat độc lập hoặc profile kernel AMP ở đây, nên không kết luận overhead autocast là nguyên nhân duy nhất. Kết quả đủ để bác bỏ khẳng định “thêm AMP luôn làm inference nhanh hơn” trên phép đo này. Không sửa hoặc bỏ tag AMP vì nó chậm hơn.


## 5. Tăng batch inference, rồi đổi channels_last

**Mốc `infer128` — giả thuyết và thay đổi:** sau AMP chưa có lợi cho inference batch16, thử tăng riêng `INFER_BATCH` từ 16 lên 128 để amortize overhead và tận dụng GPU tốt hơn; train batch vẫn 16. So với AMP, inference tăng **1,624×** lên 2.843,872 img/s. p95 field theo batch tăng 7,3588 → 10,0701 ms và cold tăng 0,135337 → 0,219680 s. Điều này minh họa throughput cao hơn không tự đồng nghĩa request latency tốt hơn: batch lớn có thêm thời gian gom batch trong dịch vụ, mà benchmark này chưa đo.

Train path không đổi giữa AMP và infer128, nhưng train throughput 697,944 → 690,656 img/s; tail loss giống nhau đến số JSON lưu. Chênh lệch này là một ví dụ timing variation, không phải tác động hợp lý của inference batch lên train.

**Mốc `channels_last` — giả thuyết và thay đổi:** với AMP và inference batch128 đã có, thử layout channels_last cho model, train input và infer input. So tag infer128, inference tăng **1,029×**, 2.843,872 → 2.927,526 img/s; p95 field giảm 10,0701 → 7,6370 ms. Tuy nhiên train giảm **2,29%**, 690,656 → 674,820 img/s. Không gọi layout này là tối ưu tất cả stage; chỉ thấy lợi ích inference trong lượt đo hiện tại. Cần repeat hoặc profile để xác định phần gain nhỏ có bền vững hay không.

Agreement hai tag đều 0,999, cùng vượt guard. Mỗi tag được train lại; guard so reference cùng weights chứ không bảo đảm weights hay predictions giữa các tag giống nhau.

## 6. CPU preprocessing NumPy

**Giả thuyết:** profile baseline có thời gian lấy dữ liệu đáng kể; khi GPU/batching tốt hơn, CPU preprocessing có thể giới hạn throughput end-to-end. Chưa có profile riêng tag channels_last chứng minh tỷ lệ mới.

**Đổi gì:** commit `2d11ba9` giữ resize PIL bilinear 64×64; thay chuỗi `ToTensor + Normalize` bằng NumPy float32: chia 255, trừ mean/chia std cùng giá trị, transpose HWC → CHW, copy rồi `torch.from_numpy`. Không đổi ảnh, lớp, batch, model hoặc worker. “Tương đương” ở đây là chủ đích thuật toán; cần kiểm sai số thực tế, không chỉ dựa vào việc công thức nhìn giống nhau.

**Đo được:** so channels_last, train tăng **1,059×**, 674,820 → 714,761 img/s; inference tăng **1,234×**, 2.927,526 → 3.612,186 img/s. p50 gần như không đổi 6,8950 → 6,8964 ms, trong khi p95 field tăng 7,6370 → 8,3165 ms. Throughput end-to-end tăng cùng p50 forward gần như giữ nguyên phù hợp với giả thuyết giảm overhead ngoài forward, nhưng chưa tự chứng minh toàn bộ gain là do CPU normalize. Tail loss giữ 1,846485 và agreement giữ 0,999.

**Kiểm cần tự làm:** lấy cùng ảnh và so output preprocessing cũ/mới về dtype, layout, max absolute error, mean/std và thứ tự kênh. Agreement với fp32 reference trong raw benchmark là bằng chứng toàn pipeline hữu ích; nó không thay thế một phép kiểm trực tiếp trên tensor preprocessing nếu cần xác định nguyên nhân.


## 7. Train batch64 và lựa chọn lượt export

**Giả thuyết và thay đổi:** sau các mốc trên, tăng riêng `BATCH_SIZE` train từ 16 lên 64, giữ inference batch128, AMP, channels_last và NumPy preprocessing. Mục tiêu là giảm overhead/step và xử lý nhiều ảnh mỗi bước, trong giới hạn VRAM 4 GB.

**Đo train:** so numpy_preprocess, throughput tăng **1,354×**, 714,761 → 967,685 img/s; so baseline là **1,446×**. Epoch giảm 13,990681 → 10,333940 s, số step từ 625 xuống 157 cho cùng 10.000 ảnh. Thay batch cũng đổi số optimizer updates và thống kê gradient/BatchNorm; không coi đây là cùng quỹ đạo huấn luyện với batch16. Tail loss 1,649333 thấp hơn baseline, nhưng chưa có validation accuracy hay nhiều seed để kết luận model tốt hơn.

**Đo infer:** raw train64 cho 5.151,372 img/s, **2,886× baseline** và **1,426× tag trước**. Inference code/config giữa numpy_preprocess và train64 không đổi; weights được train lại và điều kiện runtime có thể khác. Vì vậy **không quy toàn bộ inference gain này cho tăng train batch**. Muốn kết luận nhân quả, cần đo lặp nhiều lần với cùng checkpoint, cùng preprocessing/infer code và điều kiện máy tương tự; chuỗi hiện tại chưa làm phép kiểm đó.

Lượt `train64` được chọn theo throughput inference tốt nhất đã đo và các guard hiện có; [results/s1.json](../../results/s1.json) dẫn `source: bench_train64.json`, `X_gpu_img_s: 5151.371771820566`, `T_cold_s: 0.1833236999809742`, batch128. Đây là số đầu vào S2/S3; không viết đè để lấy một giá trị đẹp hơn.

## 8. Guard tính đúng, tính nhất quán và giới hạn

- Agreement thấp nhất trong năm lượt thay đổi là **0,9985 = 99,85%**, cao hơn 98%; cả năm có `agreement_ok: true`. Vì inference 2.000 ảnh, 0,9985 tương ứng ba prediction khác reference của chính tag; không phải ba prediction khác baseline.
- Guard loss trong public grader dùng mọi lượt hợp lệ có train: `loss_tail_mean <= 1,15 × baseline`. Ngưỡng tính từ số đầy đủ là **2.152866116094589**; loss lớn nhất trong năm lượt thay đổi là **1.846484588623047**, nên đều qua. Đạt guard này không chứng minh validation accuracy hoặc convergence dài hạn không giảm.
- Public practice floors cho GPU này là inference **2,0×**, train **1,2×**; best thực đo lần lượt **2,885953×** và **1,445661×**. `GPU_THRESHOLDS_CALIBRATED` vẫn false: đây là mục tiêu tự kiểm tạm thời, không phải cam kết điểm S1 chính thức.
- Timing consistency được checker đối chiếu bằng tổng latency batch không vượt wall time end-to-end quá tolerance. Cần giữ các mảng `per_batch_ms`, `batch_sizes`, losses và fingerprint gốc; không sửa JSON hoặc FROZEN để đạt kiểm tra.
- Mỗi tag chỉ có một lượt train/benchmark độc lập trong chuỗi này. Không có khoảng tin cậy throughput giữa các lần chạy. Chênh lệch nhỏ vài phần trăm và cold start không đơn điệu không đủ để khẳng định nguyên nhân duy nhất.

## 9. Cách tự kiểm lại bản tham khảo

```powershell
.venv/Scripts/python.exe run.py s1 report
.venv/Scripts/python.exe submission/tools/inspect_evidence.py
git show 430dc49:lab/s1/pipeline.py
git diff 2d11ba9 b81a17c -- lab/s1/pipeline.py
```

Các lệnh trên đọc báo cáo/tính từ JSON và xem lịch sử code, không tạo số đo GPU mới. Nếu thực sự đo lại, đặt tag mới, giữ phiên bản code và commit tương ứng; không ghi đè tag cũ để che khác biệt.