# CS406.R11 — Phase 6: giải thích mô hình bằng Grad-CAM

## Cách chạy trên Kaggle
1. Giải nén ZIP Phase 6 trên máy. Import `kaggle/CS406_GradCAM.ipynb` vào notebook Kaggle mới (private).
2. Tạo private dataset **CS406 FER GradCAM Code**: upload ZIP Phase 6 nguyên vẹn. Add Input cho notebook: dataset mới + **CS406 FER Source Code**, **RAF-DB DATASET**, **CS406 FER Test Inputs** đã dùng ở Phase 5.
3. Bật GPU T4. Chạy cell chuẩn bị, cell unittest. Sau khi PASS, đặt RUN=True ở cell tạo Grad-CAM. Không cần huấn luyện hoặc chạy đủ bộ test lần nữa.
4. Khi COMPLETE, chạy cell kiểm tra/tải: giữ cả hai ZIP. Gói Metrics có số liệu để phân tích; gói Results có 24 hình PNG/SVG và 6 file NPZ. Không public ảnh/checkpoint nếu điều khoản RAF-DB không cho phép. Gửi Metrics để kiểm chứng; chỉ chia sẻ ảnh nếu được phép.
5. Nếu lỗi, giữ log và không thay đổi checkpoint hoặc sample plan; sửa nguyên nhân rồi chọn thư mục output mới. Không ghi đè output hoàn chỉnh.

## Thiết kế thực nghiệm
- Cặp 1: EfficientNet-B2 (M01/M02); cặp 2: ConvNeXt-Tiny (M03/M04); cặp 3: ConvNeXt-Small (M05/M06).
- Dùng P01, seed 42, frozen test manifest và best checkpoint đã chọn bằng validation Macro F1.
- Chia theo cặp × true label × kết quả: cả hai đúng; baseline sai/CBAM đúng; baseline đúng/CBAM sai; cả hai sai. Từ mỗi stratum có dữ liệu, lấy một ảnh có thứ hạng SHA256 nhỏ nhất với seed 42 (không chọn theo confidence hoặc heatmap). Đóng băng kế hoạch dựa trên file test kết quả đã gửi.
- 84 strata lý thuyết, 83 có mẫu. Cặp 1/class Fear/baseline đúng CBAM sai = 0. Tổng 27 + 28 + 28 = 83 cặp ảnh, 166 heatmap. Một ảnh có thể xuất hiện ở nhiều cặp.
- Với activation A trước attention, lấy gradient logit lớp ground truth theo A; alpha_k = mean spatial(gradient_k); map = ReLU(sum_k alpha_k*A_k). Không cần backward qua backbone vì đích gradient là activation đó. Attention, GAP và classifier vẫn nằm trong đồ thị gradient.
- Cùng vị trí feature map 7×7 trước CBAM/Identity, cùng lớp đích và ảnh trong cặp. Kết quả normalized bằng maximum riêng từng map, zero map giữ nguyên 0. Bilinear lên 224×224 để overlay. Không so sánh độ lớn tuyệt đối của hai heatmap hoặc suy ra chính xác từng pixel từ map 7×7.
- Dùng ảnh test thật sau tiền xử lý P01, không augmentation/TTA, FP32, eval mode, không cập nhật tham số. Replay ảnh đơn có thể khác dự đoán batched Phase 5 do số học; ghi cả hai và đánh dấu sai khác, không thay mẫu.
- Phân tích hậu nghiệm, định tính. Không dùng kết quả này để chọn/checkpoint lại, không tuyên bố heatmap chứng minh quan hệ nhân quả hoặc hiệu quả thống kê.

## Output
- `gradcam_summary.json`: khóa nguồn, manifest, plan, checkpoints, trạng thái, đếm số cam/zero/replay mismatch.
- `gradcam_cases.csv`: 166 dòng, 1 dòng/mô hình/ảnh; dự đoán Phase 5 + replay, xác suất lớp thật, chỉ báo sai khác.
- `gradcam_strata.csv`: 84 dòng, số lượng ứng viên của từng nhóm.
- `gradcam_plan.json`: danh sách ảnh cố định + checksum.
- `M01_maps.npz` tới `M06_maps.npz`: raw và normalized map 7×7, không chứa ảnh.
- `figures/<pair>/<emotion>.png/.svg` (7 lớp) và `overview.png/.svg` (4 nhóm). 24 hình, mỗi hình 2 định dạng.

## Kiểm tra phát triển
Kế hoạch tạo từ dữ liệu thật Phase 5; test công thức NumPy, nhóm, khóa plan, render bằng fixture tổng hợp. Máy soạn code chưa có PyTorch/torchvision/CUDA nên chưa xác minh gradient runtime hoặc chạy checkpoint thật; unit test PyTorch được chạy trên Kaggle trước khi thực hiện.
