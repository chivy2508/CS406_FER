# Phase 3 — Kiến trúc mô hình FER (6 cấu hình)

Gói bổ sung độc lập vào thư mục CS406_FER sau Phase 1 và Phase 2. Không thay đổi dataset, manifest, audit, kết quả xử lý ảnh hoặc code cũ.

## 1. Cài đặt trên Windows

Giải nén nội dung ZIP vào thư mục CS406_FER hiện có. Mở terminal đang kích hoạt .venv. Phase 2 đã cài PyTorch CPU. Bổ sung bản torchvision tương thích từ kho CPU:

```powershell
python -c "import torch; print(torch.__version__)"
python -m pip install torchvision --index-url https://download.pytorch.org/whl/cpu
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

Lệnh cài torchvision có thể cập nhật torch để khớp phiên bản; nếu môi trường đã có cặp hoạt động, không cần cài lại. Đã kiểm tra trên Python 3.12, torch 2.7.1+cpu, torchvision 0.22.1+cpu; chưa kiểm tra trên Windows/Python 3.13. Nếu gặp lỗi tương thích, gửi kết quả 3 lệnh trên. Không cần CUDA tại Phase 3.

## 2. Kiểm thử

```powershell
python -m unittest discover -s tests -p test_phase3.py -v
```

6/6 test đã PASS trong môi trường CPU của trợ lý.

Chạy kiểm tra toàn bộ 6 model trên tensor mô phỏng input 224×224. Không tải weights, không dùng ảnh dataset và không huấn luyện thực sự:

```powershell
python -m tools.check_models --device cpu
```

Kiểm tra mở rộng gồm backward ở stage 2/3 trên tensor 64×64 (để nhẹ CPU):

```powershell
python -m tools.check_models --device cpu --full-backward --out results/models_full
```

Có thể mất một thời gian; không cần GPU. Mặc định 2 CPU threads; tùy máy có thể thêm --threads 4. Forward và backward stage 1 dùng batch=2, input=224×224. Stage 2/3 được kiểm tra trạng thái freeze/unfreeze và optimizer coverage; --full-backward bổ sung backward và kiểm tra frozen prefix không thay đổi.

Các output: architecture_check.json, model_parameters.csv, cbam_overhead.csv, model_parameters.png/.svg trong thư mục --out (mặc định results/models). Gói có kết quả kiểm tra CPU thật trong docs/verified_cpu_checks. Các lần smoke test không tạo checkpoint học được và không sinh Accuracy/F1.

## 3. Kiến trúc

| ID | Backbone | CBAM | Parameters |
| --- | --- | --- | ---: |
| M01 | EfficientNet-B2 | Không | 8,428,297 |
| M02 | EfficientNet-B2 | Có | 8,676,203 |
| M03 | ConvNeXt-Tiny | Không | 28,018,535 |
| M04 | ConvNeXt-Tiny | Có | 28,092,361 |
| M05 | ConvNeXt-Small | Không | 49,653,095 |
| M06 | ConvNeXt-Small | Có | 49,726,921 |

Đây là số tham số thực tế với head 7 lớp, không phải head ImageNet 1000 lớp. Input B×3×224×224 → Backbone → Feature map B×C×7×7 → CBAM hoặc Identity → GAP → classifier → B×7 logits. C=1408 (EfficientNet), 768 (ConvNeXt). Softmax chỉ dùng khi cần xác suất; loss nhận logits.

CBAM gồm shared MLP channel attention (avg/max pooling, ReLU, sigmoid) và spatial attention (avg/max theo channel, convolution 7×7, sigmoid). Không dùng bias trong hai phép biến đổi. Công thức số tham số thêm: 2*C*floor(C/16) + 2*7*7 với C của ba model. CBAM không thay đổi shape. Số FLOPs, latency, peak VRAM chưa được benchmark.

Head kế thừa thiết kế CS338:
- EfficientNet: GAP, Flatten, BatchNorm1d(1408), Linear 1408→512 (bias=False), SiLU, Dropout 0.4, Linear 512→7.
- ConvNeXt Tiny/Small: GAP, Flatten, LayerNorm(768), Linear 768→256 (bias=False), GELU, Dropout 0.3, Linear 256→7.

Giữ nguyên head trong từng cặp; Tiny và Small dùng head và lịch learning rate giống nhau. Với EfficientNet và ConvNeXt head khác (kế thừa kiến trúc cũ), nên chênh lệch giữa các backbone không thể quy hoàn toàn cho backbone. Kết luận chính là delta trong từng cặp CBAM.

## 4. Fine-tuning

```python
import torch
from models import build_model

# Training thật phải có pretrained=True (mặc định).
# Có thể cần mạng khi tải ImageNet weights lần đầu.
model = build_model("M01", pretrained=True, seed=42)
model.set_stage(1)
optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
# Phase 4 sẽ triển khai vòng lặp train/validation, loss, scheduler, checkpoint.

# Khi kết thúc stage 1: tải best validation checkpoint của stage 1,
# chuyển stage, khởi tạo optimizer/scheduler mới:
model.set_stage(2)
optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
```

- Stage 1: freeze toàn bộ backbone, đặt eval để không cập nhật running stats / stochastic depth của phần freeze.
- Stage 2: mở 3 feature module cuối cho EfficientNet (indices 6–8), mở 4 feature module cuối cho ConvNeXt (indices 4–7: downsampling + stages 3–4). Giữ các module trước đó eval.
- Stage 3: unfreeze toàn bộ; classifier và CBAM luôn trainable.
- LR trong configs/architecture.json là đề xuất ban đầu, theo backbone và giống nhau trong cặp, chưa tối ưu. Stage 1/2/3 dùng optimizer/scheduler mới. Checkpoint toàn cục dựa trên validation Macro F1 (trainer Phase 4).
- Model factory khởi tạo CPU với RNG riêng; so sánh SHA256 toàn bộ shared backbone/head trong từng cặp. Các cấu hình được train độc lập; không lấy checkpoint M01 để fine-tune M02.
- Nếu DataLoader có batch size 1 trong train, BatchNorm1d ở EfficientNet head có thể lỗi; trainer cần kiểm soát batch cuối. RAF-DB hiện có 11.044 train samples nên batch=32 còn 4 ảnh.
- Khi cần Grad-CAM, dùng cùng target layer model.gradcam_target_layer() (feature map trước attention); đảm bảo gradient được bật, input/target cần thiết có requires_grad. Heatmap không phải bằng chứng nhân quả.

## 5. ImageNet weights và tài nguyên GPU

build_model(..., pretrained=True) chọn rõ enum IMAGENET1K_V1 cho từng backbone. Không tải weights trong smoke tests. Nếu Kaggle không có Internet, có thể chuẩn bị official full torchvision ImageNet state_dict tương ứng (tin cậy, không phải FER checkpoint) rồi build_model(..., pretrained=True, local_weights=...). Đường load offline dùng weights_only=True, strict=True. Chưa kiểm tra tải weights thực tế hoặc GPU do chỉ hoàn thành phase kiến trúc.

GPU training (Phase 4) sẽ gồm:
1. Preprocessing pilot: M01 với P01–P04, dùng chung manifest và seed, chọn dựa trên validation Macro F1.
2. Cố định pipeline và ngân sách huấn luyện, chạy M01–M06 độc lập (không dùng test để tuning).
3. Lưu checkpoint, history, predictions và metrics; đánh giá official test khi protocol đã khóa.

Không có file checkpoint .pth trong gói Phase 3. Chỉ smoke testing với tensor và random initialization, không có Accuracy hoặc Macro F1 mới.

## 6. Kết quả cần gửi lại

Sau khi chạy unit test và check_models, gửi kết quả terminal và (nếu có) results/models/model_parameters.csv. Từ đó chuyển Phase 4.
