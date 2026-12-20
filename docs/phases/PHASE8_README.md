# Phase 8 — Web Demo FER Lab

Ứng dụng FastAPI + HTML/CSS/JavaScript chạy local trên Windows; không cần Node.js, không cần train lại hoặc chạy Kaggle. Sử dụng đúng source đã khóa và checkpoint best.pt thực tế.

## Cài đặt và chạy

Giải nén ZIP Phase 8 thẳng vào thư mục CS406_FER hiện có (các file mới: webdemo/, tools/check_webdemo.py, tools/setup_webdemo.py, tests/test_phase8.py, docs/phases/PHASE8_README.md). Không sửa source training hay manifest.

Trong PowerShell đã kích hoạt venv:

```powershell
python -m tools.setup_webdemo
python -m pip install "fastapi>=0.110" "uvicorn>=0.27" "python-multipart>=0.0.9" "httpx>=0.27"
python -m unittest discover -s tests -p test_phase8.py -v
python -m tools.check_webdemo --root data/RAF-DB --model M06
python -m uvicorn webdemo.app:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Dừng server bằng Ctrl+C. Nếu port đang dùng, đổi --port 8001 và mở http://127.0.0.1:8001.

- Nếu muốn kiểm thử thật cả 6 model trên cùng ảnh train đã xác minh: `python -m tools.check_webdemo --root data/RAF-DB --all`. Đây chỉ là smoke test, không thay thế test benchmark.
- Mặc định tự chọn GPU nếu có, nếu không CPU. Ép CPU: `$env:FER_DEMO_DEVICE="cpu"`. Chỉ dùng CUDA khi torch.cuda.is_available().
- Tải ảnh RAF-DB đã aligned: chọn "Ảnh mặt đã cắt / RAF-DB", sau đó chọn model. Với ảnh bất kỳ/webcam, mặc định Haar Cascade + cắt một khuôn mặt. Nếu không phát hiện hoặc nhiều mặt, cắt ảnh riêng một mặt rồi dùng chế độ aligned. Không thực hiện landmark alignment; không đánh giá định lượng ảnh ngoài RAF-DB.
- Một model mặc định M06; cặp chọn bất kỳ model cùng backbone; all model chạy tuần tự, không ensemble. CPU có thể chậm hơn, đặc biệt khi bật Grad-CAM. Mỗi lần chỉ cần tối đa 2 model cache, không tải tất cả vào bộ nhớ cùng lúc.
- Grad-CAM trên last backbone features trước CBAM/Identity, cùng một lớp đích khi so sánh. Auto chọn lớp dự đoán của model đầu tiên trong yêu cầu, không giả định ground truth. Xác suất softmax chưa hiệu chuẩn; không suy luận cảm xúc nội tâm.
- API: GET /api/status và POST multipart /api/analyze. /api/docs cung cấp schema.

## Kiểm chứng
Fingerprint của training được kiểm tra, mỗi checkpoint được xác minh metadata và SHA256 khi nạp lần đầu, torch.load(weights_only=True), strict state_dict; không tải pretrained từ Internet. Backend từ chối checkpoint sai/thiếu. Không dùng ảnh từ Phase 5 để tinh chỉnh.
Các số đo benchmark hiển thị là kết quả thật từ Phase 7 nếu tìm thấy reports/benchmark/benchmark_summary.json khớp reference. Local compute_ms gồm tính toán và lấy kết quả xác suất, có thể gồm Grad-CAM, không gồm nạp checkpoint; không so trực tiếp với CUDA event Phase 7.

Ảnh input tối đa 8 MiB, 12 megapixel; chỉ JPEG/PNG/WebP tĩnh. File multipart có thể được framework spool tạm trong thư mục hệ thống, được đóng sau request; không lưu ảnh trong project hoặc gửi đến dịch vụ bên ngoài. Dùng 127.0.0.1; không expose ứng dụng này trên Internet. Webcam cần người dùng bấm nút và trình duyệt cấp quyền; chỉ gửi frame khi người dùng chụp/phân tích.

## Hoàn thành local
Sau khi kiểm thử thật và giao diện chạy thành công:
```powershell
python -m tools.setup_webdemo --verified
```
Lệnh đánh dấu Phase 8 hoàn thành trong README nếu đang dùng bản tổng thể đã cung cấp. Không đưa checkpoint, dữ liệu RAF-DB, ảnh chụp webcam hoặc file upload lên GitHub.

## Trạng thái khi bàn giao
6 unit test kiểm thử API/validate ảnh với fixture, kiểm tra cú pháp JavaScript và setup idempotent. Browser headless không khởi động được tại môi trường soạn code; chưa kiểm tra trực quan UI. Môi trường này cũng không có PyTorch/torchvision/OpenCV hoặc bộ checkpoint thật, nên inference thực tế và kiểm tra giao diện cần chạy trên máy đã hợp nhất project. Không có xác suất/hình Grad-CAM giả trong ứng dụng phát hành.
