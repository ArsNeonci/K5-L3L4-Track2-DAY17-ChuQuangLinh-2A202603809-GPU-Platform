# S2 — Cụm worker: từ bằng chứng đã đo

## 1. Nguồn bằng chứng và thứ tự dự đoán trước phép đo

- [Dự đoán hiện tại](predictions.yaml), lựa chọn **8 worker** cho matrix.
- Commit **`3687c56`** lưu dự đoán trước phép đo; xem bản gốc bằng `git show 3687c56:submission/s2/predictions.yaml`.
- [Matrix gốc](../../results/s2/matrix.json), [đường scaling W1](../../results/s2/scale_w1_processes.json), [shard](../../results/s2/shard.json), [policy CPU](../../results/s2/autoscale_cpu_sim.json), [policy queue](../../results/s2/autoscale_queue_sim.json).
- [Bản export S2](../../results/s2.json) gom các kết quả trên, bỏ timeline dài; timeline vẫn còn trong từng file autoscale gốc.
- [Môi trường laptop](../../results/local.json): Windows 11, Python 3.12.6, 16 CPU logic; kiểm tra spawn và local IO đạt. Matrix ghi nhận PyTorch hệ thống `2.11.0+cpu`; S2 không cần GPU.

Matrix lưu `predictions_mtime = 1796155103.9845915`, nhỏ hơn `matrix.time = 1796155175.7997527`. Quan trọng hơn, SHA256 của blob dự đoán trong commit `3687c56` là `7d337a067f9bdb06a774d7c5bd6ed98a89dd6493acc91ea843bc95440279d2d6`; tiền tố `7d337a067f9bdb06` khớp `matrix.predictions_sha`.

SHA256 hiện tại là `20e9c77b7d6bfefe2cd5e16d6a74d603ae9a89d121a704580f79e120b426bf91`, khác hash matrix. Các giá trị `n_workers`, chín dự đoán và các lý do vẫn giống bản gốc. Ghi nhận này không xác định ai hoặc công cụ nào đã xóa comment, không khôi phục hay sửa dự đoán và không coi việc giá trị giữ nguyên là đủ để bỏ qua chênh lệch hash. Bản gốc trong commit là bằng chứng đối chiếu cần giữ; học viên cần khai rõ thay đổi này với TA.


## 2. Chín dự đoán so với matrix đã đo

Matrix đạt **12/12 ô**, gồm ba baseline tuần tự và chín ô cần dự đoán. Các baseline: W1 **2,5482 s**, W2 **1,3674 s**, W3 **6,8660 s**. Đơn vị speed-up là lần (`×`); delta cũng là chênh lệch theo lần, không phải phần trăm.

| Workload | Cách chạy | Dự đoán | Thời gian đo (s) | Speed-up đo | Delta |
|---|---|---:|---:|---:|---:|
| W1 — Python thuần | threads | 0,900× | 2,4635 | 1,034× | +0,134× |
| W1 — Python thuần | processes | 3,000× | 1,1522 | 2,212× | −0,788× |
| W1 — Python thuần | async | 1,000× | 2,6926 | 0,946× | −0,054× |
| W2 — SHA256 trong C | threads | 3,000× | 0,2156 | 6,344× | +3,344× |
| W2 — SHA256 trong C | processes | 2,000× | 0,8092 | 1,690× | −0,310× |
| W2 — SHA256 trong C | async | 1,000× | 1,3891 | 0,984× | −0,016× |
| W3 — gọi IO cục bộ | threads | 6,000× | 0,7983 | 8,601× | +2,601× |
| W3 — gọi IO cục bộ | processes | 4,000× | 1,2154 | 5,649× | +1,649× |
| W3 — gọi IO cục bộ | async | 7,000× | 0,7822 | 8,778× | +1,778× |

**W1:** các vòng lặp số học chạy trong Python và giữ GIL. Threads đo được 1,034× thay vì 0,9×, nhưng chênh lệch nhỏ trong một lượt wall-clock không chứng minh threads song song hóa được Python bytecode. Processes đạt 2,212×, thấp hơn dự đoán 3×: mỗi process có interpreter/GIL riêng, nhưng khởi động `spawn`, truyền task/kết quả và số task hữu hạn đều có chi phí. Async đạt 0,946× vì nhánh CPU trong harness gọi hàm CPU ngay trong coroutine, không có điểm `await` để các phép tính chồng lên nhau; thêm coroutine không tạo thêm CPU core.

**W2:** mỗi task băm 160 khối 1 MiB; `hashlib` thực thi trong C và nhả GIL cho các khối lớn. Threads đạt 6,344×, tốt hơn dự đoán 3×, phù hợp khả năng chạy băm trên nhiều core mà không trả startup/IPC như processes. Processes đạt 1,690×, thấp hơn dự đoán 2×; startup đáng kể so với tổng thời gian tuần tự chỉ 1,367 s. Async đạt 0,984×, gần dự đoán 1×: công việc C đồng bộ vẫn được gọi trên event loop của harness, không biến thành async IO.

**W3:** thời gian chờ socket/server có thể chồng lên nhau. Threads đạt 8,601×, processes 5,649×, async 8,778×, đều tốt hơn các dự đoán tương ứng. Processes vẫn trả chi phí spawn nên chậm hơn threads/async trong lượt này. Speed-up lớn hơn 8 không nên được tuyên bố là hiệu suất CPU trên 100%: workload là IO, thời gian thực tế có thêm scheduler, timer, socket và server overhead; thời gian mỗi request không nhất thiết cố định giữa hai lượt. Matrix chỉ có một số wall-clock cho mỗi ô, chưa có phân phối lặp để định lượng độ tin cậy. Kết luận phù hợp là **IO hưởng lợi lớn từ concurrency**; chưa có bằng chứng thống kê đủ mạnh để kết luận async luôn nhanh hơn threads từ chênh lệch khoảng 16 ms này.


## 3. Spawn, async và shard: sửa gì, vì sao đúng

Trong [demo_spawn.py](../../lab/s2/demo_spawn.py), pool được tạo trong `main()` và chỉ gọi dưới `if __name__ == "__main__"`. Khi process con import lại module theo `spawn`, nó không tự tạo thêm pool. Start method vẫn là `spawn`.

Trong [executors.py](../../lab/s2/executors.py), `run_processes` dùng context `spawn` tường minh; thay lambda gửi vào executor bằng `_invoke` ở cấp module kết hợp `functools.partial`. Hàm cấp module có thể được pickle/import lại, còn lambda cục bộ là nguyên nhân lỗi starter. `executor.map` trả kết quả theo thứ tự task đầu vào. Điều này không có nghĩa executor có thể chạy mọi callable Python: callable truyền vào vẫn phải phù hợp cơ chế serialization của spawn.

`run_async` dùng `asyncio.Semaphore(n)` để giới hạn số coroutine đang thực hiện; `asyncio.gather` gom kết quả đúng thứ tự đầu vào. `n < 1` báo lỗi; exception từ task được truyền về caller. Công cụ [verify_s2.py](../tools/verify_s2.py) kiểm thứ tự, giới hạn concurrency, input rỗng, exception, shard ổn định và các ràng buộc policy; nó không chỉnh kết quả benchmark.

Trong [shard.py](../../lab/s2/shard.py), khóa là **toàn bộ parcel ID**, thay cho riêng tên kho; `blake2b` tạo digest ổn định giữa các process, thay cho `hash(str)` có randomization giữa interpreter. Hai thay đổi xử lý hai vấn đề khác nhau: cùng một ID phải luôn được gán cùng rank; các ID trong kho đông không nên dồn hết vào một worker.

| Chỉ số shard | Kết quả |
|---|---:|
| Tổng kiện | 6.000 |
| Xử lý đúng một lần | 6.000 |
| Trùng / mất | 0 / 0 |
| Rank 0 / 1 / 2 / 3 | 1.525 / 1.447 / 1.481 / 1.547 kiện |
| Imbalance `max_count/(total/n)` | `1547/1500 = 1,0313×` |

Imbalance đạt ngưỡng ≤ 1,25. Đây là cân bằng theo **số kiện** trong dữ liệu lab; chưa chứng minh cân bằng thời gian nếu từng kiện có chi phí xử lý khác nhau. Hash ổn định cũng không tự tạo bảo đảm exactly-once cho hệ thống có retry, worker chết hoặc message broker; bài đo này chỉ kiểm assignment và xử lý trong harness hiện tại.

## 4. Đường scaling W1 và fit Amdahl

Nguồn: [scale_w1_processes.json](../../results/s2/scale_w1_processes.json). Đây là phép đo riêng với số process 1/2/4/8, không sửa `n_workers: 8` của dự đoán matrix. Baseline scaling là **2,8754255 s**, khác baseline tuần tự matrix; bảng dưới dùng đúng baseline của scaling.

| Process `n` | Thời gian (s) | `S(n)=T(1)/T(n)` | Hiệu suất `S(n)/n` | Amdahl fit |
|---:|---:|---:|---:|---:|
| 1 | 2,8754 | 1,0000× | 100,00% | 1,0000× |
| 2 | 2,1212 | 1,3556× | 67,78% | 1,4851× |
| 4 | 1,3730 | 2,0943× | 52,36% | 1,9607× |
| 8 | 1,2062 | 2,3839× | 29,80% | 2,3345× |

Mô hình `S(n) = 1/[s + (1−s)/n]`. Đặt `x_n = 1−1/n`, `y_n = T(n)/T(1)−1/n`; fit bình phương tối thiểu không trọng số cho `y_n ≈ s*x_n` cho:

`s = Σ(x_n*y_n)/Σ(x_n²) = 0,3466970366697028`.

Công cụ [inspect_evidence.py](../tools/inspect_evidence.py) in lại phép tính. Với mô hình này, giới hạn lý tưởng khi `n → ∞` là khoảng **2,884×**. Số process tăng từ 4 lên 8 chỉ tăng speed-up từ 2,094× lên 2,384×, trong khi hiệu suất mỗi process giảm rõ rệt.

`s ≈ 34,67%` là **phần tuần tự hiệu dụng trong mô hình fit**, không phải phép profile chứng minh đúng 34,67% dòng code không song song được. Thời gian đo bao gồm startup spawn, import, serialization/IPC, scheduling và tác động phần cứng; một số overhead thay đổi theo `n`, trái giả định đơn giản của Amdahl. Chỉ có một lượt cho mỗi `n`, không có confidence interval. Do đó giới hạn 2,884× là diễn giải của mô hình với dữ liệu hiện tại, không phải trần vật lý đã được xác minh.


## 5. Autoscaler CPU và queue trên cùng đầu vào

Hai policy chạy cùng **seed 1487**, cùng capacity **8 task/s/worker** và `T_cold = 0,1833236999809742 s` từ [S1 đã export](../../results/s1.json). Đây là **simulation replay** theo bước 1 giây, controller quyết định mỗi 5 giây; chưa phải lượt `--live`.

| Chỉ số | Policy CPU | Policy queue |
|---|---:|---:|
| Served | 2.430 | 2.430 |
| p95 wait | 221 s | 0 s |
| Tỷ lệ vi phạm wait SLO 2 s | 96,5021% | 0% |
| Worker-seconds | 306 | 575 |
| Late task-seconds sau SLO | 266.522 | 0 |
| Số lần thay đổi scale | 0 | 8 |
| Cost mô phỏng | 53.610,4 | 575 |

Công thức từ [sim.py](../../lab/s2/sim.py):

`cost = worker_seconds + 0,2 * Σ max(0, wait_i − 2 s)`.

CPU: `306 + 0,2*266522 = 53610,4`. Queue: `575 + 0,2*0 = 575`. Queue dùng **1,879× worker-seconds** nhưng tổng cost chỉ còn **1,073%**, giảm khoảng **98,927%**, vì tránh được phần phạt chờ lớn. Đánh đổi là giữ nhiều worker hơn và thay đổi scale nhiều lần hơn để giảm độ trễ; không thể kết luận nó rẻ hơn về mọi thành phần tài nguyên.

CPU policy không tăng worker vì worker IO-bound, ngay cả khi bận cũng chỉ tạo mức CPU thấp trong mô phỏng; target CPU 60% không phản ánh backlog. Khi hết 90 giây phát sinh tải, simulator vẫn tiếp tục chạy để xả queue. Vì vậy worker-seconds của CPU có thể tăng đến 306 dù không có lần scale nào; đây không phải so hai policy chỉ trong đúng 90 giây rồi bỏ các request chưa phục vụ.

`p95 wait = 0 s` của queue nghĩa là ít nhất phần p95 được phục vụ trong cùng tick mô phỏng mà task được đưa vào queue. Nó **không** chứng minh độ trễ bằng 0 ms ngoài thực tế hoặc SLO end-to-end của dịch vụ ảnh đã đạt: mô phỏng chỉ đo thời gian chờ, không gồm đầy đủ truyền ảnh, preprocessing, inference hay trả kết quả.

## 6. Logic policy và giới hạn khi chuyển sang hệ thống thật

[policy_queue](../../lab/s2/policy.py) giữ lần quan sát trước trong `mem`. Khi có backlog, nó dùng capacity của Ready workers cùng biến thiên queue để ước lượng arrival rate; dự báo theo xu hướng tăng và cold-start horizon, cộng nhu cầu xả backlog rồi chia cho `0,9*capacity`. Desired workers được giới hạn trong 1–16. Khi xét scale-down, cửa sổ giữ khuyến nghị cao nhất là `max(15 s, cold_s)` để giảm tháo worker quá sớm. Tổng hiện tại là `ready + starting`: starting có tính chi phí và được tính vào số đã đặt, nhưng chưa được coi là capacity Ready ngay lập tức. Không có bảng hành vi hard-code riêng cho seed 1487.

[score_public.json](../../results/score_public.json) ghi policy đạt **8/8 điểm script công khai**, với cost/reference khoảng `0,86; 0,81; 0,59; 0,83; 0,84; 0,81` trên sáu cặp seed/cold công khai. Từ harness, đó là seed 11/12/13 và cold start 10/40 giây. Kết quả này kiểm các cold start dài hơn nhiều so với S1 local hiện tại; vẫn chưa bảo đảm điểm seed ẩn hoặc hiệu quả trên mọi traffic pattern. Script [verify_s2.py](../tools/verify_s2.py) có thêm kịch bản kiểm bounds và tính độc lập với CPU utilization.

**Giới hạn quan trọng của observation:** trong [sim.py](../../lab/s2/sim.py), `Obs.running` được gán số task vừa phục vụ trong tick một giây; trong [cluster.py](../../lab/s2/cluster.py), nó là số task đang in-flight tại thời điểm quan sát (`started−done`). Policy hiện tại dùng `obs.running` như rate khi queue rỗng. Điều này tương đối phù hợp với đại lượng mỗi tick trong simulation, nhưng **sai đơn vị nếu bê nguyên sang live**: in-flight task không tự bằng task/s. Ngay trong simulation, số phục vụ ở tick cuối cùng cũng chỉ là ước lượng cho cả khoảng controller 5 giây. Cần một bộ đếm completed task theo thời gian hoặc arrival counter độc lập trước khi tuyên bố policy tương đương trên live/production.

Ngoài ra, trend từ hai quan sát có thể nhiễu; dự báo tuyến tính không biết trước burst; saturation 16 worker có thể không đủ; cold-start dài hơn burst làm capacity đến muộn. Cửa sổ scale-down giảm dao động nhưng tốn worker idle. Bằng chứng hiện tại chưa có kết quả `autoscale_*_live.json`, nên không nhận là đã kiểm chứng đầy đủ các tình huống vận hành đó.

## 7. Thử nghiệm bonus và phạm vi kết luận

- **Gloo all-reduce:** [script](../bonus/gloo_allreduce.py), [full evidence](../../results/bonus/gloo_full.json), 2/4 process và ba kích thước payload. Có warmup, bảy lần đo, kiểm sum đúng, lấy median thời gian của rank chậm nhất. So `2(N−1)/N*S/B` với `B` đo riêng bằng ping-pong hai rank. Đây là loopback trên một laptop, chia sẻ CPU/RAM; mô hình bandwidth không gồm latency/scheduling/contention và không khẳng định Gloo dùng ring. Không lấy bandwidth suy ra từ chính all-reduce rồi coi nó là kiểm chứng độc lập.
- **Ray local:** [script](../bonus/ray_compare.py), [requirements tùy chọn](../bonus/requirements-ray.txt), [evidence](../../results/bonus/ray_compare.json). Cùng W1, 16 task, 4 worker; kết quả chính xác khớp. Warm median: sequential **2,1453 s**, spawn **0,7105 s** (**3,019×**), Ray **0,7976 s** (**2,690×**). Ray init **9,7816 s** cộng batch đầu **1,1790 s** thành cold **10,9606 s**; spawn cold gồm startup, batch đầu và shutdown **0,9991 s**. Không trộn cold với warm để quảng bá speed-up. Thử nghiệm này có pool sống lâu nên không so trực tiếp warm speed-up với matrix khởi tạo pool mỗi lượt. Ray Windows là beta và chỉ thử local, chưa kiểm đa máy.

Hai thử nghiệm bonus là bằng chứng bổ sung, không thay thế matrix, shard, scaling và hai policy bắt buộc. Điểm bonus và phần TA cần xác nhận theo rubric; bản nháp này không tự nhận điểm chính thức.
