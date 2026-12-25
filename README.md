# Facial Expression Recognition trên RAF-DB

**Môn học:** Xử lý ảnh và ứng dụng — CS406.R11  
**Trường:** Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (UIT)  
**Trạng thái:** Hoàn thành.

## 1. Giới thiệu

Đồ án nghiên cứu bài toán phân loại bảy biểu cảm khuôn mặt trên RAF-DB (Basic Expression), tập trung vào hai câu hỏi:

- Tiền xử lý RGB, Grayscale và CLAHE ảnh hưởng thế nào đến hiệu quả phân loại?
- CBAM (Convolutional Block Attention Module) có cải thiện kết quả của từng backbone hay không, và mức cải thiện có tương xứng với chi phí tính toán bổ sung?

Ba backbone được khảo sát độc lập trước và sau khi thêm CBAM: EfficientNet-B2, ConvNeXt-Tiny và ConvNeXt-Small. CBAM nằm sau feature extractor, trước Global Average Pooling và classifier. Hai mô hình trong mỗi cặp có cùng khởi tạo phần tham số chung, cùng dữ liệu, pipeline và giao thức huấn luyện. Mỗi mô hình có checkpoint riêng; không dùng ensemble.

Kết quả tốt nhất đã ghi nhận trong bộ thực nghiệm seed 42 là M06 (ConvNeXt-Small + CBAM): **84,58% Accuracy và 75,99% Macro F1** trên 3.068 ảnh test.

## 2. Dữ liệu

Chỉ sử dụng ảnh RAF-DB Basic Expression cho huấn luyện, validation và test FER. Các backbone sử dụng khởi tạo ImageNet pretrained; không huấn luyện FER với dataset biểu cảm khác.

| Lớp | Train | Validation | Test |
|---|---:|---:|---:|
| Angry | 635 | 70 | 162 |
| Disgust | 645 | 72 | 160 |
| Fear | 253 | 28 | 74 |
| Happy | 4.295 | 477 | 1.185 |
| Neutral | 2.271 | 253 | 680 |
| Sad | 1.784 | 198 | 478 |
| Surprise | 1.161 | 129 | 329 |
| **Tổng** | **11.044** | **1.227** | **3.068** |

- Tập train chính thức (12.271 ảnh) được chia train/validation với seed 42, validation khoảng 10%.
- Giữ nguyên tập test chính thức (3.068 ảnh).
- Kiểm tra hash file và pixel đã giải mã; các ảnh trùng pixel được giữ cùng split, không tùy ý loại ảnh test.
- Manifest được đóng băng và chia sẻ cho toàn bộ run. Kích thước ảnh đầu vào là 224×224×3.
- Không khẳng định đã loại toàn bộ ảnh gần trùng, overlap danh tính hay xác thực hoàn toàn nguồn gốc dataset.

Thứ tự nhãn đầu ra:

```text
0 Angry | 1 Disgust | 2 Fear | 3 Happy | 4 Neutral | 5 Sad | 6 Surprise
```

Repository không chứa dữ liệu ảnh RAF-DB. Người tái hiện cần tự xin quyền truy cập và chuẩn bị đúng phiên bản dữ liệu theo điều khoản của bộ dữ liệu. Không công khai ảnh khuôn mặt, Grad-CAM chứa ảnh, checkpoint hoặc dữ liệu chi tiết theo từng ảnh nếu không được phép.

## 3. Tiền xử lý và lựa chọn pipeline

| ID | Pipeline | Validation Accuracy | Validation Macro F1 |
|---|---|---:|---:|
| P01 | RGB | **78.73%** | **71.19%** |
| P02 | Grayscale → 3 kênh | 78.08% | 69.96% |
| P03 | Grayscale + CLAHE → 3 kênh | 76.45% | 67.25% |
| P04 | LAB: CLAHE trên kênh L → RGB | 77.75% | 70.87% |

Pilot sử dụng M01, cùng manifest, seed 42 và ngân sách tối đa 15 epoch. Chọn **P01** theo Validation Macro F1; khóa pipeline cho cả sáu main run. Không chọn pipeline bằng test. Pilot chỉ là phép sàng lọc trên một backbone/ngân sách nhất định, không chứng minh P01 tối ưu tuyệt đối trên mọi mô hình.

Các phép augmentation chỉ áp dụng cho train: horizontal flip, xoay/biến đổi affine nhẹ, brightness, contrast, gamma và random erasing. Validation/test dùng biến đổi xác định và ImageNet normalization. Chi tiết trong `configs/preprocessing.json`.

![So sánh pipeline tiền xử lý](reports/pilot_analysis/pilot_comparison.png)

## 4. Kiến trúc và huấn luyện

| ID | Backbone | Attention |
|---|---|---|
| M01 | EfficientNet-B2 | Không |
| M02 | EfficientNet-B2 | CBAM |
| M03 | ConvNeXt-Tiny | Không |
| M04 | ConvNeXt-Tiny | CBAM |
| M05 | ConvNeXt-Small | Không |
| M06 | ConvNeXt-Small | CBAM |

CBAM thực hiện Channel Attention nối tiếp Spatial Attention; giảm chiều channel MLP theo tỷ lệ 16, spatial kernel 7×7.

Main training gồm ba stage: train head/CBAM, fine-tune phần cuối backbone, fine-tune toàn bộ backbone. Giới hạn mỗi stage 10, 20, 30 epoch; early stopping theo Validation Macro F1, patience 7. Global best checkpoint được chọn qua tất cả các stage bằng Validation Macro F1.

| Thiết lập | Giá trị |
|---|---|
| Seed thực nghiệm chính | 42 |
| Microbatch / gradient accumulation | 16 / 2 |
| Batch hiệu dụng (thông thường) | 32 |
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| Loss | Focal Loss (gamma 1,5), label smoothing 0,05 |
| Mixup | alpha 0,2, stage 2–3 |
| Learning rate | Theo backbone và stage trong architecture.json |
| Scheduler | Cosine theo từng stage |
| Train precision | CUDA AMP |
| Test precision | FP32; không TTA |

Chi tiết có thể xem trong `configs/architecture.json`, `configs/training.json` và source chính xác đã khóa. Cấu hình có seed dự phòng nhưng kết quả trình bày ở đây chỉ gồm seed 42: không phải trung bình nhiều seed.

## 5. Kết quả Validation và Test

Tất cả 6 checkpoint được chọn trên validation, sau đó đánh giá trên cùng 3.068 ảnh test đã xác minh SHA256. Accuracy đo tỷ lệ phân loại đúng; Macro F1 là trung bình F1 của bảy lớp với trọng số bằng nhau (quan trọng khi dữ liệu mất cân bằng).

| Model | Epoch tốt nhất / tổng epoch | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| M01 | 39 / 46 | 80.60% | 73.12% | 80.90% | 71.46% |
| M02 | 29 / 36 | 78.08% | 71.50% | 77.93% | 68.96% |
| M03 | 34 / 41 | 79.38% | 71.78% | 81.03% | 71.78% |
| M04 | 55 / 60 | 79.79% | 72.25% | 81.49% | 72.78% |
| M05 | 36 / 43 | 82.48% | 75.44% | 83.51% | 74.79% |
| M06 | 56 / 60 | **82.72%** | **76.16%** | **84.58%** | **75.99%** |

![So sánh kết quả test](reports/test_evaluation/test_comparison.png)

### 5.1. Ablation Study: hiệu quả của CBAM

| Cặp | Δ Test Accuracy (điểm %) | Δ Test Macro F1 (điểm %) | Sửa dự đoán sai | Làm phát sinh lỗi | Chênh lệch số ảnh đúng |
|---|---:|---:|---:|---:|---:|
| M01 → M02 | -2,97 | -2,50 | 154 | 245 | -91 |
| M03 → M04 | +0,46 | +1,01 | 124 | 110 | +14 |
| M05 → M06 | +1,08 | +1,20 | 111 | 78 | +33 |

![Ảnh hưởng của CBAM](reports/test_evaluation/test_cbam_delta.png)

CBAM có lợi đối với hai backbone ConvNeXt trong bộ thực nghiệm này, nhưng làm giảm kết quả EfficientNet-B2. Không thể kết luận CBAM luôn hiệu quả trên mọi backbone. So sánh là mô tả cho seed 42, chưa có kiểm định ý nghĩa thống kê qua nhiều seed.

Bảng theo lớp và confusion matrix có trong [reports/test_evaluation](reports/test_evaluation/).

## 6. Giải thích bằng Grad-CAM

Grad-CAM được tính gradient logit lớp ground truth theo feature map 7×7 cuối backbone trước CBAM/Identity. Cùng một ảnh, cùng lớp đích và cùng vị trí feature map được sử dụng trong từng cặp.

Từ dự đoán Phase 5, chia theo cặp × lớp thật × bốn kiểu kết quả (cả hai đúng, CBAM sửa sai, CBAM gây lỗi, cả hai sai). Chọn một ảnh cho mỗi nhóm không rỗng bằng thứ hạng hash SHA256 với seed 42, không chọn theo độ đẹp của heatmap.

- 83/84 nhóm có mẫu; 81 đường dẫn ảnh khác nhau.
- 166 heatmap, 166/166 dự đoán replay khớp Phase 5, không có heatmap rỗng.
- 24 hình đối chiếu, mỗi hình có PNG và SVG; lưu local theo điều khoản của RAF-DB.

Heatmap chuẩn hóa riêng theo cực đại từng map, không so độ lớn tuyệt đối giữa hai map. Grad-CAM chỉ giải thích định tính, không chứng minh quan hệ nhân quả hoặc ý nghĩa thống kê. Không dùng kết quả Grad-CAM để chọn lại mô hình hoặc pipeline.

Tham chiếu số liệu tổng hợp: [gradcam_summary.json](reports/gradcam/gradcam_summary.json), [gradcam_strata.csv](reports/gradcam/gradcam_strata.csv).

## 7. Độ phức tạp và tốc độ suy luận

Đo thực tế trên một GPU Tesla T4, FP32, 16 ảnh train RAF-DB cố định, 224×224; ba vòng, 30 lượt warm-up mỗi block, tổng 2.700 lượt forward đo bằng CUDA event. Batch 1: 300 lượt/model; batch 16: 150 lượt/model.

| Model | Params (M) | MACs (G/ảnh) | Checkpoint (MiB) | B1 Median (ms) | B1 P95 (ms) | B16 Throughput (ảnh/s) | B16 Peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M01 | 8.43 | 0.6583 | 32.60 | 13.09 | 16.27 | 480.31 | 211.11 |
| M02 | 8.68 | 0.6588 | 33.55 | 12.81 | 14.16 | 473.32 | 212.06 |
| M03 | 28.02 | 4.4550 | 106.95 | 6.03 | 6.64 | 249.95 | 310.08 |
| M04 | 28.09 | 4.4551 | 107.23 | 6.55 | 7.33 | 249.51 | 310.36 |
| M05 | 49.65 | 8.6831 | 189.54 | 10.56 | 11.51 | 144.18 | 392.61 |
| M06 | 49.73 | 8.6833 | 189.82 | 11.63 | 13.03 | 144.06 | 392.89 |

![Chi phí kiến trúc](reports/benchmark/figures/01_architecture_cost.png)

![Thời gian forward GPU](reports/benchmark/figures/02_gpu_timing.png)

![Cân bằng giữa hiệu quả phân loại và latency](reports/benchmark/figures/03_quality_latency.png)

MACs chỉ tính Conv2d và Linear (kể cả shared module được gọi nhiều lần); FLOPs xấp xỉ bằng 2×MACs trong phạm vi này, không phải tổng FLOPs toàn mạng. Latency/throughput chỉ đo GPU forward, loại trừ decode, tiền xử lý, truyền dữ liệu sang/về GPU, khởi tạo và hậu xử lý. Peak memory là PyTorch peak allocated, không phải toàn bộ VRAM thiết bị. Giá trị có thể thay đổi theo GPU, phần mềm, đồng hồ và tải hệ thống.

- M03 có latency ảnh đơn thấp nhất trong phép đo; M04 là lựa chọn cân bằng latency và Macro F1.
- M06 đạt Accuracy/Macro F1 cao nhất trong sáu cấu hình; thêm CBAM tăng 73.826 tham số (~0,15%) và tăng latency batch 1 khoảng 10,18% so với M05.
- M01 nhỏ nhất về số tham số/checkpoint và đạt throughput batch 16 cao nhất.
- Các số đo GPU này không đại diện cho latency ứng dụng thực tế hoặc CPU laptop.

## 8. Cấu trúc repository và dữ liệu local

```text
CS406_FER/
├── configs/          # Cấu hình pipeline, kiến trúc, huấn luyện
├── src/              # Manifest, Dataset và preprocessing
├── models/           # Ba backbone, CBAM và classifier
├── training/         # Training, loss, validation, checkpoint
├── evaluation/       # Guard, metrics, test/report
├── explain/          # Grad-CAM, chọn mẫu, render
├── efficiency/       # MACs, timing và benchmark report
├── tools/            # Công cụ CLI theo phase
├── tests/            # Kiểm thử kỹ thuật
├── kaggle/           # Notebook tái hiện Phase 4–7
├── docs/             # Nhật ký kiểm tra, tài liệu theo phase
├── reports/          # Bảng tổng hợp và biểu đồ không chứa ảnh mặt
├── data/             # RAF-DB local (không commit ảnh)
├── results/          # Manifest, run, checkpoint, kết quả local (ignored)
└── .local/           # ZIP dự phòng (ignored)
```

`reports/` sao chép các bảng tổng hợp và hình thống kê đã chọn từ kết quả thực nghiệm. File ảnh mặt, Grad-CAM có mặt người, prediction theo từng ảnh, manifest và checkpoint được giữ ở `results/` (private); `explain/gradcam_plan.json` cũng cần giữ local theo chính sách hiện tại. Repository **không đủ dữ liệu để tự suy luận ngay khi clone**: phải phục hồi đúng dữ liệu, manifest, checkpoint và plan có quyền truy cập.

## 9. Cài đặt và tái hiện

### 9.1. Môi trường

Python, PyTorch, torchvision, OpenCV, NumPy, Pillow, scikit-learn và Matplotlib. Cài PyTorch/torchvision tương thích với thiết bị (CPU hoặc GPU). Để tái hiện GPU, giữ phiên bản phù hợp với CUDA, không thay bằng bản CPU-only. Kết quả Phase 5–7 ghi nhận Tesla T4, torch 2.11.0+cu130, torchvision 0.26.0+cu130 và Python 3.13.16. Đây là phiên bản đã được ghi lại tại thời điểm đo, không phải yêu cầu bắt buộc cho mọi máy.

Trên Windows PowerShell, từ thư mục project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Cài thêm PyTorch/torchvision tương thích với hệ thống nếu chưa có.
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

Nếu đã có môi trường `.venv` đang chạy thành công, sử dụng lại, không cài lại không cần thiết.

### 9.2. Phục hồi dữ liệu riêng tư

- Chuẩn bị `data/RAF-DB/` đúng phiên bản ảnh đã audit.
- Phục hồi `results/data/manifest.csv` và `results/data/audit.json` từ bản code Kaggle gốc, cùng các checkpoint trong `results/main/M01_s42/` đến `M06_s42/`. Mỗi run có `summary.json`, `history.csv`, `run_spec.json` và `best.pt`.
- Giữ `evaluation/pilot_selection.json`, `evaluation/frozen_main.json`, `efficiency/frozen_test.json` và private `explain/gradcam_plan.json` đúng bản đã tạo. Không sửa hash để lách kiểm chứng.
- `.gitattributes` giữ nguyên byte source/config liên quan fingerprint để tránh chuyển đổi line ending khi clone. Không tự format lại code bị khóa giữa các thực nghiệm.

Manifest SHA256: `28ada4a39a48006a365d77c9731d19af0dc7b2ef8e6c7768ac9c14145fad7379`  
Training fingerprint: `3c4a9482223ddeab9ec8f2b7f96be4bba18c7d9c83b9a4393dc6347d84f11d55`

### 9.3. Kiểm tra trên máy local

```powershell
python -m unittest discover -s tests -v
python -m tools.check_data_pipeline --root data/RAF-DB --manifest results/data/manifest.csv --verify-files
python -m tools.check_models --device cpu
```

Các kiểm thử/smoke test trên dữ liệu tổng hợp chỉ xác minh logic, không tạo accuracy thật trên RAF-DB. Kiểm tra đủ ảnh và SHA256 có thể mất thời gian.

### 9.4. Huấn luyện (chỉ khi cần tái thực nghiệm)

Notebook: [CS406_Training.ipynb](kaggle/CS406_Training.ipynb). Đính kèm bản source và RAF-DB được phép truy cập, bật GPU, đặt đúng đường dẫn và chạy pilot P01–P04. Sau khi cả bốn COMPLETE, khóa lựa chọn pipeline bằng `tools.select_preprocessing`; sau đó main M01–M06 với pipeline đã chọn. Xem hướng dẫn chi tiết tại [docs/phases/PHASE4_README.md](docs/phases/PHASE4_README.md).

Không chạy lại hoặc ghi đè các run đã hoàn thành. Nếu resume run chưa hoàn tất, cần bản lưu run đầy đủ gồm latest/candidate, không chỉ best.pt. Kết quả chính chỉ chạy seed 42; run mới có thể cho số liệu khác do phần cứng/phần mềm và sai khác số học.

### 9.5. Đánh giá checkpoint hiện có — không training lại

Có thể dùng trực tiếp `results/` làm input root vì chứa `main/M01_s42/best.pt` và metadata của cả sáu run. Lệnh bên dưới chạy trên máy có GPU phù hợp; chọn output mới để không ghi đè kết quả đã hoàn thành.

```powershell
python -m tools.evaluate_test --root data/RAF-DB --manifest results/data/manifest.csv --input-root results --out results/test_evaluation_rerun --device cuda --batch-size 16 --num-workers 2
python -m tools.run_gradcam --root data/RAF-DB --manifest results/data/manifest.csv --input-root results --out results/gradcam_rerun --device cuda
python -m tools.benchmark_models --root data/RAF-DB --manifest results/data/manifest.csv --input-root results --out results/benchmark_rerun
```

Phase 5–6 hỗ trợ CPU khi chỉ định `--device cpu` (chậm hơn). Phase 7 yêu cầu CUDA và phải đo trên cùng một GPU/session cho tất cả các model. Để tái hiện Kaggle, dùng notebook dưới đây và các private input theo README từng phase.

| Phase | Notebook | Hướng dẫn |
|---|---|---|
| 4 — Training | [CS406_Training.ipynb](kaggle/CS406_Training.ipynb) | [Phase 4](docs/phases/PHASE4_README.md) |
| 5 — Test | [CS406_Test_Evaluation.ipynb](kaggle/CS406_Test_Evaluation.ipynb) | [Phase 5](docs/phases/PHASE5_README.md) |
| 6 — Grad-CAM | [CS406_GradCAM.ipynb](kaggle/CS406_GradCAM.ipynb) | [Phase 6](docs/phases/PHASE6_README.md) |
| 7 — Benchmark | [CS406_Benchmark.ipynb](kaggle/CS406_Benchmark.ipynb) | [Phase 7](docs/phases/PHASE7_README.md) |

<!-- CS406_WEBDEMO_BEGIN -->
### Web Demo — FER Lab

Ứng dụng FastAPI local hỗ trợ ảnh upload/webcam, P01 RGB, sáu checkpoint độc lập, chế độ so sánh baseline/CBAM hoặc tất cả model, phân bố xác suất và Grad-CAM dùng chung lớp đích trong từng yêu cầu.

Cài dependencies vào môi trường hiện có:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn webdemo.app:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Cần cài PyTorch/torchvision tương thích và khôi phục đúng sáu checkpoint cùng metadata tại results/main/. Ảnh không được lưu trong project. Không mở ứng dụng ra mạng công cộng.

Hướng dẫn: [Phase 8 — Web Demo](docs/phases/PHASE8_README.md). Mô hình phân lớp biểu cảm thị giác, không xác định chắc chắn cảm xúc nội tâm. Số đo Tesla T4 trong bảng thực nghiệm khác thời gian chạy demo local.
<!-- CS406_WEBDEMO_END -->

## Pretrained Model Checkpoints

To reproduce the experimental results and run the Web Demo,
download the trained checkpoints and associated metadata:

[Download Model Checkpoints (Google Drive)](https://drive.google.com/file/d/1Tp7qdbsGpPdLyHwo1BRTud3mUhgp15wA/view?usp=sharing)

Extract the archive into the project directory so that
the model checkpoints are located at:

```text
results/main/
├── M01_s42/
├── M02_s42/
├── M03_s42/
├── M04_s42/
├── M05_s42/
└── M06_s42/
```

## 10. Tiến độ và giới hạn

- [x] Phase 1: Audit dữ liệu, manifest và phân chia
- [x] Phase 2: Nghiên cứu tiền xử lý
- [x] Phase 3: Xây dựng mô hình và kiểm tra kiến trúc
- [x] Phase 4: Pilot và huấn luyện main
- [x] Phase 5: Đánh giá tập test
- [x] Phase 6: Phân tích Grad-CAM
- [x] Phase 7: Benchmark độ phức tạp và tốc độ

Kết luận giới hạn ở RAF-DB, manifest, checkpoint, seed và thiết lập đã mô tả. Các nhãn thể hiện biểu cảm được gán trong dataset, không phải phép đo chắc chắn cảm xúc nội tâm của con người. Không khẳng định mô hình có khả năng tổng quát sang dân số/điều kiện ngoài dataset, không sử dụng làm công cụ ra quyết định về cá nhân.



