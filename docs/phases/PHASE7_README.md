# CS406.R11 — Phase 7: Computational efficiency

## Chạy trên Kaggle
1. Giải nén ZIP trên máy để import `kaggle/CS406_Benchmark.ipynb` (notebook private).
2. Tạo private dataset **CS406 FER Benchmark Code** bằng ZIP Phase 7 nguyên vẹn. Add Input dataset mới và ba dataset cũ: CS406 FER Source Code, RAF-DB DATASET, CS406 FER Test Inputs.
3. Bật GPU T4, sử dụng một session duy nhất, không chạy tác vụ GPU khác. Chạy cell 1 (setup), cell 2 (6 unit tests), đổi RUN=True ở cell 3 rồi chạy. Không dùng Run All trước khi kiểm tra setup.
4. Khi COMPLETE: chạy cell 4, tải `CS406_Benchmark_Results.zip`. Cell 5 xem biểu đồ. Không cần upload lại checkpoints/Phase 5 hoặc train.
5. Nếu lỗi, gửi log; sửa nguyên nhân và chọn output mới nếu đã có thư mục complete. Không ghi đè kết quả cũ.

## Thiết kế
- Khóa test accuracy/Macro F1 của Phase 5, tính lại từ toàn bộ 3.068 dự đoán thật và đối chiếu summary. Khóa hash 6 best.pt và manifest. 
- 16 ảnh train RAF-DB chọn cố định theo thứ hạng SHA256(seed 42, path), không theo nhãn/kết quả. P01 preprocessing + normalization, 224×224. Batch 1 lấy ảnh đầu, batch16 lấy cả 16. Kiểm chứng SHA256 từng ảnh, giữ tensor thiết bị cố định. Không tính độ chính xác trên workload.
- FP32, eval/inference_mode, no AMP/TTA/TF32, deterministic algorithms warn_only. GPU cuda:0. 3 vòng luân phiên thứ tự 6 model (thuận, nghịch, xoay), reload từng model từ checkpoint. Mỗi block 30 lượt warm-up, 100 lượt đo batch1 hoặc 50 lượt đo batch16. Tổng 36 block, 2.700 timed forward.
- CUDA event elapsed + synchronize từng forward. Métriques latency median/mean/p95/std, throughput là tổng ảnh/tổng thời gian CUDA forward, không bao gồm đọc ảnh, resize/normalize, copy host-device, postprocess, model loading. Không đo latency webcam/API. Có thể biến động do GPU clocks, scheduler, tải hệ thống.
- GPU memory peak: PyTorch allocated memory, không phải toàn bộ VRAM hệ thống; gồm model, input và activation. Báo cả phần tăng so với resident baseline.
- Conv2d MACs = numel(output) × (C_in/groups) × K_h × K_w. Linear MACs = numel(output) × in_features, gồm mọi vị trí trong ConvNeXt. Shared CBAM MLP được tính 2 lần theo số lần forward. Kiểm tra chênh lệch cặp theo công thức CBAM chính xác. FLOPs xấp xỉ 2*MACs, chỉ Conv2d/Linear; **không** tuyên bố tổng FLOPs của toàn mạng vì chưa tính activation, pooling, norm, bias, elementwise và attention gates.
- Parameters gồm toàn bộ tensor tham số, không chỉ phần trainable. Checkpoint size là kích thước best.pt thực tế; state tensor bytes là tổng storage logic của tensors trong state_dict (kể cả buffer), không đồng nhất với checkpoint ZIP/VRAM.
- Không so sánh với thời gian đánh giá Phase 5 (có DataLoader). Kết quả là mô tả một GPU/session, không suy diễn ý nghĩa thống kê.

## Output
- benchmark_summary.json/csv: metadata, chi phí, thời gian, test metrics.
- paired_cbam_deltas.csv: hiệu số và % thay đổi mỗi cặp baseline/CBAM.
- timing_samples.csv: 2.700 lượt đo; timing_blocks.csv: 36 blocks, memory theo block.
- macs_by_module.csv: từng Conv2d/Linear và số lần gọi, MACs.
- workload.json: khóa danh sách 16 ảnh, tensor checksum; không chứa ảnh thực.
- frozen_test.json: tham chiếu metrics test đã khóa.
- figures: architecture cost, GPU timing, quality–latency; 3 PNG + 3 SVG.

## Trạng thái kiểm thử phát triển
Đã tái tính kết quả test từ ZIP Phase 5, khóa checksum, kiểm thử công thức MAC, thống kê, reference, render bằng fixture. PyTorch/torchvision/CUDA chưa có trên máy soạn code; kiểm thử hooks và CUDA timing cần chạy trên Kaggle trước benchmark thật. Không tạo hoặc công bố số đo latency giả.
