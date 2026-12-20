# Phase 2 — RAF-DB preprocessing & DataLoader

Đây là gói **cập nhật bổ sung** cho dự án CS406_FER của Phase 1.

## 0. Cài đặt
Giải nén các file/thư mục trong ZIP vào thư mục CS406_FER đang có. Không thay thế `tools/audit_rafdb.py`, `configs/experiments.json`, `data/`, `results/data/` hoặc manifest đã tạo. Không chạy lại audit nếu dữ liệu và manifest không thay đổi.

Mở PowerShell trong thư mục dự án, kích hoạt venv đã có. Nếu cần:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-phase2.txt
```

Phase 2 chạy CPU; chỉ cần PyTorch cho DataLoader. Kiểm tra PyTorch:

```powershell
python -c "import torch; print(torch.__version__)"
```

Nếu chưa cài, có thể cài phiên bản CPU (không cần GPU, không sửa driver). Nếu đã có torch hoạt động, bỏ qua bước cài này.

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Phase 3/4 dự kiến dùng GPU phù hợp (Kaggle nếu có); phiên bản torch/torchvision sẽ được kiểm tra riêng ở đó.

## 1. Unit tests

```powershell
python -m unittest discover -s tests -p test_phase2.py -v
```

9 bài test kiểm tra fixture ảnh nhân tạo, SHA256 và nhãn, chống leakage, 4 pipeline, Gamma Correction, augmentation, PyTorch DataLoader, xuất hình/CSV. Đã chạy PASS trong môi trường kiểm tra Python 3.12, torch 2.7.1 CPU, OpenCV 5.1.0, Pillow 13.0, NumPy 2.3.5, matplotlib 3.10.8. Chưa kiểm tra trên máy Windows hay ảnh RAF-DB thật.

## 2. Kiểm tra DataLoader trên manifest thật

```powershell
python -m tools.check_data_pipeline --root data/RAF-DB --manifest results/data/manifest.csv --verify-files
```

Dùng batch size 8 và 0 worker mặc định để tương thích Windows. `--verify-files` kiểm tra toàn bộ SHA256 ảnh khớp audit.json; kiểm tra này có thể mất thời gian. Không đọc test ảnh qua DataLoader, chỉ kiểm tra danh mục và hash. Sau khi hash đã xác minh, có thể bỏ cờ này khi smoke test lại và dữ liệu không đổi. Hash manifest trong audit phải khớp file CSV, mapping phải đúng và mọi ảnh trùng pixel phải nằm cùng tập. Tạo `results/checks/phase2_pipeline_check.json`.

## 3. Chạy phân tích tiền xử lý

```powershell
python -m tools.analyze_preprocessing --root data/RAF-DB --manifest results/data/manifest.csv --out results/preprocessing --samples-per-class 20
```

Lệnh lấy tối đa 20 ảnh training khác nhóm pixel trên mỗi lớp (140 ảnh với RAF-DB hiện tại), dùng seed 42. Các pipeline được áp dụng **trên cùng ảnh**. Không phân tích ảnh test để chọn pipeline. Các file ảnh, số liệu và biểu đồ được tạo từ dữ liệu thật trên máy, không có dữ liệu giả. Mỗi biểu đồ có PNG và SVG. Nếu cần chạy lại, chọn thư mục mới như `--out results/preprocessing_v2`.

Output:
- `01_class_distribution.png/.svg`: phân bố train/val/test, dựa trên manifest (không mở ảnh test).
- `02_preprocessing_comparison.png/.svg`: một ảnh train mỗi lớp, ảnh gốc và 4 pipeline.
- `03_intensity_histograms.png/.svg`: histogram cường độ của các ảnh đã xử lý, chung thang đo.
- `04_image_statistics.png/.svg`: mean intensity, intensity standard deviation, entropy.
- `05_augmentation_examples.png/.svg`: ví dụ augmentation trên cùng ảnh, dùng seed khớp giữa 4 pipeline.
- `analysis_samples.csv`, `image_metrics.csv`, `pipeline_summary.csv`, `distribution.csv`, `analysis.json`.

Các hình chứa ảnh khuôn mặt của RAF-DB; chỉ dùng/chia sẻ theo điều khoản dataset, không cần gửi ảnh nếu chỉ muốn phân tích số liệu. PNG/SVG dùng nhãn tiếng Anh kỹ thuật để tránh lỗi font; có thể Việt hóa khi dựng slide.

## 4. Thiết kế thực nghiệm

| ID | Tiền xử lý |
| --- | --- |
| P01 | RGB nguyên bản |
| P02 | Grayscale → replicate RGB |
| P03 | Grayscale → CLAHE → replicate RGB |
| P04 | RGB → LAB → CLAHE kênh L → RGB |

CLAHE clipLimit=2.0, lưới 8×8 tile tại kích thước gốc; Bicubic resize 224×224 cho cả 4. Đây là grid 8 hàng/cột, không phải tile 8×8 pixel. Normalization ImageNet. Không cần Face Alignment lần nữa nếu đúng ảnh đã align.

Tập train: Flips, affine nhẹ (viền reflect), brightness/contrast, gamma (xác suất 0.2; gamma 0.8–1.2; gamma<1 sáng hơn), erasing trước Normalize. Val/test: chỉ xử lý xác định, không augmentation. Cấu hình độc lập trong `configs/preprocessing.json`, `selected_pipeline: null`. Tham số Phase 1 cũ là tạm thời, chưa coi P03 là đã thắng.

Kết quả thống kê ảnh (intensity, std, entropy) là minh họa định tính/định lượng về xử lý ảnh, **không chứng minh model nhận diện tốt hơn**. Thời gian đo trong CSV chỉ là latency xử lý ảnh CPU (không bao gồm đọc ảnh, augmentation, normalization hay inference model); chưa phải benchmark đáng tin cậy cho toàn bộ hệ thống.

## 5. Tích hợp ở Phase 3/4

```python
from src.manifest import read_manifest
from src.dataset import make_loaders

manifest = read_manifest("data/RAF-DB", "results/data/manifest.csv")
loaders = make_loaders(manifest, "P01", seed=42, batch_size=32, num_workers=0)
for epoch in range(3):
    loaders["train"].dataset.set_epoch(epoch)
    for images, labels in loaders["train"]:
        # images: float32 (B,3,224,224); labels: int64 (B,)
        pass
```

DataLoader dùng seed riêng cho shuffle và augmentation seed theo (seed, epoch, sample_index). Không bật persistent_workers để epoch mới được truyền cho worker. Không tự loại batch cuối; trainer phải xử lý batch size 1 nếu dùng BatchNorm head. Không tạo test loader mặc định; dùng include_test=True **chỉ khi protocol đã cố định**. Cùng seed/epoch và manifest cho mọi cặp Baseline/CBAM.

Chưa có trainer hoặc checkpoint mới. Preprocessing Ablation thực hiện ở Phase 3/4: EfficientNet-B2 không CBAM, 4 pipeline độc lập, cùng lịch và seed, lựa chọn theo Macro F1 validation. Sau khi cố định pipeline mới chạy sáu cấu hình model; không tối ưu trên test.

## 6. Gửi lại kết quả
Gửi terminal của 2 lệnh chạy dữ liệu thật, hoặc các file:
- results/checks/phase2_pipeline_check.json
- results/preprocessing/pipeline_summary.csv
- results/preprocessing/analysis.json

Các biểu đồ PNG có thể gửi nếu cần nhận xét chất lượng trực quan và phù hợp điều khoản dataset.
