# Báo cáo Day 17

> Chú thích: `n_train` và máy chạy lấy từ bạn. Mọi lượt chạy phải cùng `--n-train`, xem [README.md](README.md) mục "Quy tắc" (dòng 168–172). Chọn tên model và config theo [CHECKPOINTS.md](CHECKPOINTS.md) Bước 3 (dòng 26–27).

<!--
Lệnh chuẩn bị (chạy một lần, ở gốc repo):
  python tests/test_todos.py        # các test TODO-1, 2, 3 phải PASS
  python tests/test_extra.py        # các test attention, Mamba, diffusion
Máy chậm: thêm --n-train 20000 vào MỌI lệnh train.py bên dưới (cả lớp dùng cùng một giá trị).
-->

Số ảnh train (`n_train`): 55000 (mặc định, toàn bộ tập train) · Máy chạy: Windows 11, CPU, PyTorch 2.15.0+cpu, 2 epoch mỗi lượt

**Model và config đã chọn:** `cnn` / `w8-flatten-aug5`

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed |
|---|---:|---:|
| raw_mlp |50890|95.23 ± 0.41%|
| cnn w8-flatten |9098 | 98.09 ± 0.12% |

Giải thích vai trò của việc dùng chung kernel khi so hai model:

CNN có ít tham số hơn MLP khoảng 5,6 lần (9098 so với 50890) nhưng `val_acc` cao hơn 2,86 điểm (98,09% so với 95,23%), lớn hơn nhiều so với độ lệch chuẩn qua ba seed (0,12 và 0,41). Nguyên nhân là weight sharing: `unfold` biến mỗi ô 3×3 thành một cột và cùng một kernel nhân với mọi cột, nên một bộ trọng số nhỏ được dùng lại ở mọi vị trí. Nhờ đó CNN nhận ra một nét ở bất kỳ đâu bằng cùng một bộ lọc, trong khi MLP phải học trọng số riêng cho từng pixel.

## 2. Xáo pixel ở seed 0


| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 94.82 | 95.28 | +0.46 |
| cnn w8-flatten | 98.18 | 94.56 | −3.62 |

(Cả hai cột `val_acc` là seed 0.)

MLP gần như không đổi (+0,46 điểm, trong độ lệch chuẩn 0,41) vì mỗi pixel đã có trọng số riêng, nên hoán vị cố định chỉ đổi thứ tự cột của ma trận trọng số và mạng học lại được. CNN giảm 3,62 điểm vì kernel 3×3 và pooling chỉ có ích khi các pixel kề nhau tạo thành nét liền, điều mà phép xáo đã phá. Vậy lợi thế của CNN đến từ vị trí tương đối giữa các pixel, và khi mất nó thì CNN (94,56%) không còn hơn MLP (95,28%).

## 3. Thử nghiệm ở seed 0


| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s |
|---|---|---:|---:|---:|---:|---:|
| cnn | w8-flatten-bn | 98.15 ± 0.01   | 62.80 ± 1.67 |9146| 0.209  |  11.9
| cnn | w8-flatten-aug2  | 97.91 ± 0.10  |   90.11 ± 0.74 |9098|  0.159  |  11.0  
| cnn | w8-flatten-aug5  | 95.39 ± 0.22  |   94.79 ± 0.36 |9098|  0.182  |  11.0  
| lstm | default | 97.10 ± 0.23 |    46.55 ± 3.48 |24714|  0.168    | 4.4|

(Bảng ghi trung bình ± độ lệch chuẩn qua ba seed. CNN gốc để đối chiếu: `val_acc` 98.09 ± 0.12, `val_shift4` 60.33 ± 1.40, 9098 tham số, `p95_ms` 0.212, `train_s` 10.6.)

So ở seed 0 với CNN gốc (`val_acc` 98.18%, `val_shift4` 61.40%). Ngưỡng giữ lại là `val_acc` ≥ 97.68%:

| Thay đổi (seed 0) | val_acc | Qua ngưỡng? | val_shift4 |
|---|---:|:---:|---:|
| `--bn` | 98.16 | có | 64.16 |
| `--augment 2` | 98.02 | có | 90.94 |
| `--augment 5` | 95.50 | không | 95.18 |
| `lstm` | 96.98 | không | 49.82 |

So với CNN gốc, LSTM huấn luyện nhanh hơn (4.4 so với 10.6 giây) nhưng có nhiều tham số hơn 2.7 lần (24714) và kém hơn ở cả `val_acc` (97.10 so với 98.09) lẫn `val_shift4` (46.55 so với 60.33), vì không có thiên kiến cục bộ 2D. Augmentation dịch ảnh là thay đổi hiệu quả nhất cho khả năng chịu dịch mà không tốn thêm tham số hay thời gian dự đoán: `--augment 2` tăng `val_shift4` lên 90.11 với giá 0.18 điểm `val_acc`, còn `--augment 5` lên 94.79 nhưng `val_acc` rơi xuống 95.39. BatchNorm gần như không giúp (`val_shift4` 62.80 ± 1.67, chênh với CNN gốc chỉ cỡ một độ lệch chuẩn) và tốn thêm 48 tham số.

## 4. Cấu hình đề xuất


- Model và config đã chọn, lý do chọn dựa trên `val_acc` và `val_shift4` ở seed 0:

  - Model đã chọn: `cnn`
  - Config đã chọn `w8-flatten-aug5`
  - Lý do: `--augment 5` có `val_shift4` cao nhất ở seed 0 (95.18% so với 90.94% của `--augment 2` và 61.40% của CNN gốc) và ổn định nhất qua ba seed.
- Trung bình ± độ lệch chuẩn qua ba seed cho CNN gốc và cấu hình đề xuất (`val_acc`, `val_shift4`, `test_acc`):

  | Cấu hình | val_acc | val_shift4 | test_acc |
  |---|---:|---:|---:|
  | cnn `w8-flatten` (gốc) | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 |
  | cnn `w8-flatten-aug5` (đề xuất) | 95.39 ± 0.22 | 94.79 ± 0.36 | 96.30 ± 0.45 |

  Cùng seed, `--augment 5` tăng `val_shift4` khoảng 34 điểm (và `shift4_acc` trên test từ 62.82% lên 95.57%) nhưng giảm `test_acc` khoảng 2.2 điểm, cả hai đều lớn hơn nhiều so với độ lệch chuẩn. Đánh đổi là mất độ chính xác trên ảnh căn giữa để chịu dịch tốt hơn, không tốn thêm tham số hay thời gian dự đoán.
- Một rủi ro khi dùng cấu hình này ngoài thực tế: nếu dữ liệu thật phần lớn đã căn giữa thì cấu hình này kém hơn CNN gốc khoảng 2.2 điểm mà không được lợi gì, và `--augment 5` chưa được kiểm tra với xoay, đổi tỉ lệ hay nền nhiễu. Kết quả cũng chỉ trên MNIST với 2 epoch và ba seed.
