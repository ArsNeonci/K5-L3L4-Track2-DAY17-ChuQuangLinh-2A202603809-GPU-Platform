# Thiết kế tham khảo: phân loại ảnh kiện hàng

## 1. Ứng dụng và tải

Ứng dụng nhận một ảnh camera cho mỗi kiện hàng, phân loại rồi gửi kết quả về bộ phận phân luồng. Học viên chọn kịch bản **20 làn × 50 ảnh/giây = 1.000 request/giây ở peak**, tăng 100 lần từ mức xuất phát giả định 10 request/giây. Tải trung bình bằng một phần tư peak, tức **250 request/giây**, và SLO mong muốn là **p95 end-to-end ≤ 500 ms**. Đây là các giả định thiết kế do học viên chọn, không phải traffic đã quan sát tại doanh nghiệp.

Một request đi qua nhận ảnh/kiểm tra đầu vào, resize và normalize, hàng đợi cùng bước gom batch, suy luận GPU, rồi lưu và trả kết quả gắn với mã kiện. Quy ước tính toán là một request chứa một ảnh. Nếu camera gửi nhiều ảnh cho một kiện, phải tính lại tải theo ảnh và quy tắc tổng hợp kết quả.

**Chưa kiểm chứng SLO production.** Bài lab dùng CIFAR-10 để đo pipeline, không cung cấp bằng chứng rằng model đã phân loại đúng các loại kiện hàng thực tế. Trước khi triển khai cần dữ liệu camera có nhãn, taxonomy phân loại và đánh giá accuracy theo từng làn/điều kiện sáng.


## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Bằng chứng | Số đo | Ý nghĩa và giới hạn |
|---|---:|---|
| [S1 đã export](../../results/s1.json), tag `train64` | 5.151,3718 ảnh/s, inference batch 128 | Throughput toàn vòng benchmark gồm cả preprocessing; là proxy sizing, không phải throughput kernel GPU riêng hoặc SLO server. |
| S1 inference | p95 batch 7,0301 ms; cold start 0,183324 s | Đo trên RTX 3050 laptop; cold start chỉ load/prepare model và batch đầu, chưa gồm node boot hay image pull. |
| [CPU preprocessing](../../results/s3/preprocess.json) | median 9.285,5253 ảnh/s; mean 0,111420 ms/ảnh | Một caller, 7 lượt × 2.000 ảnh sau warmup; chỉ resize RGB đã decode, normalize và tạo tensor CPU. |
| [S2](../../results/s2.json), W1 processes | 2,21× so với sequential | Python thuần cần cân nhắc process; kết quả không chứng minh tăng process sẽ tăng throughput preprocessing này cùng tỷ lệ. |
| S2, W2 threads / W3 async | 6,34× / 8,78× | Lựa chọn cơ chế song song phải theo loại công việc; không quy đổi trực tiếp sang request/giây của dịch vụ ảnh. |
| S2, queue / CPU policy | p95 wait 0 s / 221 s; cost 575 / 53.610,4 | Cùng seed 1487 và cold start S1; là simulation bước 1 giây, không phải đo latency HTTP. |

Trong các thành phần đã đo, năng lực proxy của pipeline GPU thấp hơn năng lực resize/normalize CPU. Tuy nhiên JPEG decode, network, lưu kết quả và serving chưa được đo; một trong các bước đó có thể trở thành nút thắt thật. CPU utilization cũng không đại diện đầy đủ cho backlog IO/GPU, vì vậy thiết kế theo dõi số ảnh đang chờ và tuổi ảnh lâu nhất.

Tên `p95_ms` được giữ theo schema frozen. Với 2.000 ảnh và batch 128 chỉ có 16 batch, benchmark ghi maximum vào trường này vì chưa đủ 20 mẫu; không coi 7,0301 ms là ước lượng p95 thống kê của dịch vụ.

S2 p95 wait bằng 0 chỉ cho biết chưa thấy chờ theo độ phân giải simulation đó; không chứng minh p95 dưới 500 ms trong production.

## 3. Sizing

Các số máy đọc nằm trong [design.yaml](design.yaml). Dùng λ peak = 1.000 ảnh/s, `load_share = 1` và mức sử dụng mục tiêu ρ = 0,7 cho cả hai tầng:

- CPU: `ceil(1000 / (9285,52525895 × 0,7)) = 1 replica`.
- GPU: `ceil(1000 / (5151,37177182 × 0,7)) = 1 replica`, mỗi replica dùng một GPU.

Đây là sizing theo **capacity proxy**, chưa cộng availability headroom. Học viên chọn giữ tối thiểu một GPU ấm và chấp nhận gián đoạn khi GPU đó hỏng. CPU benchmark chỉ đo preprocessing đã decode; số replica này chưa bao phủ đầy đủ một tầng ingress/decode/storage.

Little’s Law `L = λW` dùng **thời gian trung bình**, không dùng p95:

- CPU: `1000 × 0,000111419535714 = 0,111419535714 ảnh` đang hoạt động trung bình trong bước preprocessing.
- GPU: mean batch service time từ raw benchmark là `0,006734875 s`; mỗi ảnh trong batch trải qua thời gian batch đó, nên `L = 1000 × 0,006734875 = 6,734875 ảnh` đang hoạt động trung bình trong bước suy luận. **Không chia thời gian batch cho 128** để suy ra residence time của ảnh.

Hai giá trị trên chỉ tính phần đang xử lý, **không phải tổng backlog hay số request toàn hệ thống**. Tổng thời gian request còn có chờ batch, queue, decode, truyền dữ liệu và phản hồi.

Headroom số ảnh đến trong cold start:

- CPU cold start **giả định**, chưa đo: `1000 × 0,5 = 500 ảnh`.
- GPU model cold start đã đo: `1000 × 0,183323699981 = 183,3237 ảnh`.

Đó là lượng đến cần tính đến, không có nghĩa phải cộng từng ấy request vào RAM; queue bền vững, năng lực sẵn có và giới hạn admission cùng quyết định phần thật sự tồn đọng. Node provisioning có thể dài hơn nhiều nhưng chưa có số đo trong bài.

Batch đầy 128 ở 1.000 ảnh/s cần khoảng **128 ms** nếu tải đều. Timeout flush **100 ms** là giả định ban đầu, vì thế nhiều batch chỉ có khoảng 100 ảnh ở peak hoặc khoảng 25 ảnh ở tải trung bình. Throughput 5.151 ảnh/s được đo với batch 128; **chưa kiểm chứng năng lực partial batch** nên cần load test lại trước khi tin vào sizing production.

Một budget AI đề xuất để kiểm thử là ingress/decode 50 ms + queue/batching 200 ms + GPU 20 ms + lưu/phản hồi 100 ms + dự phòng 130 ms = 500 ms. Đây là phân bổ mục tiêu, **không phải phép cộng các p95 đã đo** và chưa chứng minh SLO end-to-end.


## 4. Kiến trúc

```mermaid
flowchart LR
    C[Camera và mã kiện] --> I[Ingress: kiểm tra ảnh và giới hạn tải]
    I --> P[CPU Deployment: decode và preprocessing]
    P --> Q[Queue bền vững: parcel ID và image reference]
    Q --> G[GPU Deployment: gom batch và suy luận]
    G --> R[Lưu kết quả: parcel ID và model version]
    R --> S[Điều khiển phân luồng]
    Q --> M[Exporter: pending images và oldest age]
    M --> A[External metrics adapter]
    A --> H[HPA theo queue depth]
    H -. số replica .-> G
    I -->|ảnh lỗi| F[Quarantine và kiểm tra thủ công]
    G -->|quá hạn hoặc lỗi| F
```

Hai tầng xử lý là Deployment, phù hợp dịch vụ hoạt động liên tục; không chọn Job cho request đường phục vụ. Queue lưu bền vững giữ ảnh hoặc reference cùng mã kiện. Consumer chỉ ack sau khi kết quả được lưu thành công; retry dùng parcel ID và phiên bản yêu cầu để tránh một kiện bị áp dụng kết quả lặp. Cơ chế này hướng tới xử lý idempotent, không tuyên bố delivery exactly-once của broker.

Tầng GPU scale theo pending images, bổ sung cảnh báo oldest age để nhìn tác động tới SLO. Không chọn CPU làm tín hiệu duy nhất vì CPU thấp vẫn có thể đi cùng hàng đợi dài, như S2 thể hiện. HPA và policy queue của S2 khác cơ chế; không coi kết quả policy simulation là xác nhận HPA này có cùng chất lượng.

External metrics phải trả số ảnh pending cho đúng queue, không phải số batch hay số HTTP call. Queue, exporter, adapter và nơi lưu kết quả là dependency của thiết kế, **chưa được cung cấp hoặc triển khai bởi ba manifest hiện tại**.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

GPU dùng để đo là **NVIDIA GeForce RTX 3050 Laptop GPU 4 GB**. Thiết kế dùng năng lực này làm proxy, baseline **một replica với một GPU dedicated**, phục vụ một team. Không có bằng chứng rằng GPU cloud khác sẽ đạt cùng throughput/cold start, và mức giá 0,50 USD/GPU-giờ phía dưới không phải báo giá RTX 3050 cloud.

Dedicated giúp giảm biến động do tranh tài nguyên khi chưa có phép đo nhiều workload. Bản nháp không chọn time-slicing hoặc MPS vì chưa đánh giá interference, VRAM và ảnh hưởng p95; cũng **không giả định máy đo hỗ trợ MIG**. Nếu đổi GPU hoặc cơ chế chia sẻ phải benchmark lại.

Quota mục tiêu cho team là một GPU thường trực, có thể xin tối đa hai GPU khi khẩn cấp. Nếu dùng Kueue để quản lý quota thì cần cấu hình và xác minh khả năng quản lý loại workload tương ứng; repo hiện không có cấu hình đó. HPA max hai replica chỉ có hiệu lực khi cluster thật sự có GPU thứ hai allocatable; đây không phải HA và không tự tạo node GPU.

Sự cố GPU duy nhất sẽ gây gián đoạn. Phương án được học viên chấp nhận là giữ công việc trong queue bền vững và chuyển kiểm tra thủ công khi cần; không thể bảo đảm SLO 500 ms cho request đi qua thời gian gián đoạn.

## 6. Manifest

| File | Vai trò và hợp đồng |
|---|---|
| [serving.yaml](manifests/serving.yaml) | Deployment một replica; GPU requests/limits đều bằng số nguyên 1. Startup/readiness `/ready` phải trả chưa sẵn sàng cho đến khi weights load, kiểm version/checksum và warmup CUDA thành công; `/live` kiểm sức khỏe process. |
| [service.yaml](manifests/service.yaml) | ClusterIP và selector nối đến pod phục vụ, cổng 8000. |
| [autoscaling.yaml](manifests/autoscaling.yaml) | HPA `autoscaling/v2`, external metric `parcel_pending_images`, target trung bình 128 ảnh/replica; min 1, max 2 và stabilization scale-down 120 giây. Target này là giả định ban đầu cần load test, không phải tối ưu đã chứng minh. |

Rolling update dùng `maxSurge: 0`, `maxUnavailable: 1`: không giả định có GPU dư để rollout, đổi lại một replica có thể tạm ngừng. Hành vi này nhất quán với lựa chọn chấp nhận gián đoạn của học viên.

**Chưa triển khai Kubernetes thực.** `parcel-classifier:day17` là image placeholder, cần build/publish server có các endpoint đúng hợp đồng. PVC `parcel-model-weights` phải chứa model được chọn và có khả năng mount phù hợp nếu mở rộng nhiều node; cần GPU device plugin, queue exporter và external metrics adapter. Sự hiện diện của readinessProbe trong YAML không chứng minh server đã thực thi điều kiện readiness đúng.

## 7. Khi nó hỏng


| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Ảnh camera hỏng hoặc mờ, khiến một kiện có thể bị phân loại sai | Decode-error counter, tỷ lệ quality rejection theo camera/làn; kiểm kích thước, dung lượng và định dạng trước xử lý | Từ chối ảnh hỏng, quarantine reference và mã kiện; chuyển kiện sang kiểm tra thủ công, báo camera/làn có tỷ lệ lỗi bất thường. Không retry vô hạn một ảnh không decode được. |
| Pod load sai model version so với quy tắc phân luồng | So checksum/version đã phê duyệt với model load; kiểm metadata model version trong kết quả | Giữ pod unready khi không khớp, rollback về version đã xác minh; đánh dấu các kết quả liên quan để nghiệp vụ xem xét. Readiness không chỉ kiểm cổng HTTP mở. |
| GPU OOM trong lúc queue tăng | CUDA OOM counter, pending images, oldest queued-image age và số lần retry theo parcel ID | Hạ batch theo cấu hình có giới hạn, retry idempotent; không nhận thêm vô hạn, chuyển fallback/manual khi quá deadline. Đo lại throughput/SLO sau thay batch. Chỉ scale sang replica thứ hai nếu thực sự có GPU và ngân sách. |

Ngưỡng cảnh báo cần được đặt theo budget và diễn tập; ví dụ tuổi queue vượt budget batching phải báo trước khi request vượt 500 ms. Đó là đề xuất vận hành, không phải ngưỡng đã hiệu chuẩn. Model semantic drift cũng cần đánh giá trên ảnh thật; kiểm checksum không phát hiện model đúng version nhưng chất lượng suy giảm.

`[BẠN ĐIỀN: ngưỡng quality/queue tuổi và retry, kết quả diễn tập từng lỗi, người/cơ chế chịu trách nhiệm xử lý thủ công.]`

## 8. Chi phí và một phương án rẻ hơn

Giá **0,50 USD/GPU-giờ là giả định ngân sách do học viên chọn**, không phải giá niêm yết đã xác minh. Chỉ tính GPU; chưa gồm CPU, queue, storage, network, thuế, control plane hay GPU thứ hai khẩn cấp.

- Minimum: `1 GPU × 24 giờ = 24 GPU-giờ/ngày`, chi phí `24 × 0,50 = 12 USD/ngày`.
- Peak 1.000 RPS vẫn được công thức sizing proxy tính ra một GPU, nên envelope giữ peak cả ngày cũng là **24 GPU-giờ và 12 USD/ngày**. Điều này chưa xác nhận partial-batch/serving thực sự chịu được peak.
- Tổng request/ngày theo tải trung bình giả định: `250 × 86.400 = 21.600.000`.
- Chi phí GPU cho 1.000 request: `12 / 21.600.000 × 1000 = 0,00055556 USD`.

Nếu GPU khẩn cấp thứ hai chạy `h` giờ, cộng thêm `h GPU-giờ` và `0,50 × h USD`; phần đó không nằm trong chi phí minimum/peak bình thường trên.

**Phương án rẻ hơn, hoàn toàn giả định:** chỉ bật một GPU trong cửa sổ xử lý bulk tám giờ/ngày, lưu công việc vào queue ngoài cửa sổ. GPU cost còn `8 × 0,50 = 4 USD/ngày`, tương ứng khoảng `0,00018519 USD/1.000 request` nếu vẫn xử lý đủ 21,6 triệu request/ngày. Năng lực bulk, thời gian xả backlog và chi phí lưu ảnh phải được kiểm chứng; không tự coi throughput benchmark là cam kết xả queue production.

Đánh đổi là request ngoài cửa sổ phải chờ lâu, **vi phạm SLO 500 ms**, không phù hợp phân luồng kiện thời gian thực trừ khi nghiệp vụ chấp nhận chuyển sang xử lý offline. Storage/queue có thể tăng và chưa được đưa vào 4 USD/ngày. Vì vậy đây là phương án tham khảo để so sánh yêu cầu dịch vụ, không phải phương án thay thế tương đương cho SLO đã chọn.
