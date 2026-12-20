# Phase 4 — Training Pipeline & Preprocessing Ablation

Phase 3 đã được kiểm chứng trên máy người dùng. Gói này chỉ bổ sung mã huấn luyện, lựa chọn pipeline, notebook và công cụ xuất biểu đồ. **Chưa có kết quả accuracy/Macro F1 trên RAF-DB.**

## 1. Quy trình nghiên cứu
1. Pilot P01/P02/P03/P04, đều dùng M01 (EfficientNet-B2 baseline), ImageNet pretrained, seed42, cùng manifest và điều kiện train. Stage 1/2/3 tối đa 3/5/7 epoch (15 tổng). Chỉ train/validation.
2. Chạy select_preprocessing sau khi cả 4 pilot COMPLETE. Chọn checkpoint global-best validation Macro F1 của mỗi pilot, rồi chọn pipeline có Macro F1 cao nhất (hòa: Accuracy validation, sau đó pipeline ID). Lưu lock JSON, bảng CSV, biểu đồ PNG/SVG.
3. Main M01–M06, độc lập từ ImageNet pretrained; giữ pipeline từ lock, các stage tối đa 10/20/30 epoch, early stopping theo Macro F1 validation, patience 7 mỗi stage. Bắt đầu seed42; nếu GPU đủ tài nguyên lặp thêm seed123 và 2026. Pilot là sàng lọc ngân sách nhỏ, không khẳng định pipeline tối ưu tuyệt đối ở mọi backbone.
4. Test official chỉ đánh giá sau khi cố định toàn bộ quy trình. Phase 4 **không tạo test loader và không chạy test inference**; Phase 5 sẽ tổng hợp test metrics sau khi đủ checkpoint.

### Cấu hình đề xuất (provisional)
- Microbatch 16, Gradient Accumulation 2 (effective batch 32, trừ batch cuối; BatchNorm vẫn thấy microbatch 16). Giống trong tất cả pilot/main. Nếu OOM, cân nhắc 8×4 **trước khi chạy suite**; không đổi tham số giữa các run trong cùng suite. Nếu đã chạy suite, cần suite mới và chạy lại các run cần so sánh công bằng.
- AdamW, weight decay=1e-4; LR theo backbone và stage trong architecture.json; Cosine schedule mỗi stage giảm đến 10% LR ban đầu; gradient clip 1.0.
- Focal Loss gamma=1.5, label smoothing=.05; focal factor dùng xác suất nhãn hard, CE dùng target smoothing. Mixup alpha=.2 stage 2/3, không Mixup stage 1. Training accuracy khi Mixup là soft accuracy, không so trực tiếp với val accuracy.
- AMP float16 trên CUDA, gradient accumulation chia tổng gradient theo số sample thực tế; không class-weight/oversample. Bảy lớp luôn được tính khi đánh giá.
- Model builder seed riêng; DataLoader shuffle và mỗi ảnh augmentation theo seed/epoch/index; Mixup seed riêng. Yêu cầu deterministic kernels (warn_only) nhưng không bảo đảm bitwise reproducibility trên mọi GPU/phần mềm.
- Checkpoint stage-best tốt nhất từng stage dùng để khởi tạo stage sau; global-best validation giữ bất kể stage cuối thấp hơn; tie trong một run lấy epoch sớm nhất. Mọi test set prediction để Phase 5.
- Ghi manifest hash, code/config hash, model/pipeline/seed, version torch/torchvision/OpenCV/NumPy/Python, loại GPU, shared weight hashes. Trainer từ chối resume hoặc tiếp tục suite bằng cấu hình khác.
- Các tham số và số epoch là lựa chọn ban đầu, không phải kết quả tuning tối ưu. Không thay đổi sau khi xem Test.

## 2. Kiểm thử local trước khi đưa lên GPU

Giải nén toàn bộ gói vào thư mục CS406_FER hiện tại. Không ghi đè manifest/audit. Trong .venv đã hoàn thành Phase 1–3:

```powershell
python -m unittest discover -s tests -p test_phase4.py -v
python -m tools.check_training
```

7 test logic + M01 synthetic 3-stage integration check đã PASS trên CPU. **Các số val acc/F1 in ra trong test là fixture nhân tạo hoặc giá trị mock để test logic checkpoint; không đưa vào báo cáo RAF-DB.** Không tải pretrained weights trong smoke, không sử dụng dataset thật.
Torch/torchvision trong notebook cần bản tương thích, OpenCV, NumPy, sklearn, Pillow, matplotlib. Kaggle thường có sẵn; kiểm tra import trong notebook, không cài bản CPU-only torch trên GPU. Nếu cần phụ thuộc không phải torch: pip install -r requirements-phase4.txt. Đã kiểm tra CPU với Python 3.12, torch2.7.1+cpu, torchvision0.22.1+cpu. Chưa kiểm tra GPU/cuDNN/AMP hay tải ImageNet weights thật.

## 3. Đóng gói sang Kaggle

Trên Windows chạy:

```powershell
python -m tools.package_for_kaggle --project . --out CS406_Kaggle_code.zip
```

ZIP chỉ chứa source code, config và manifest/audit của chính bạn (không chứa ảnh, pretrained weights hay checkpoint). Manifest SHA256 phải khớp audit. **Không chia lại RAF-DB trên Kaggle.**

Dùng tài nguyên GPU Kaggle hoặc nền tảng GPU khác mà bạn có quyền sử dụng. Chỉ đưa ảnh RAF-DB lên dịch vụ cloud khi giấy phép/điều khoản dataset cho phép; sử dụng dữ liệu đã được cấp phép, giữ private theo yêu cầu. Đính kèm riêng ZIP code và RAF-DB đúng version ảnh đã audit. Dữ liệu gốc phải có cùng hash và đường dẫn tương đối (ví dụ train/6/train_08539_aligned.jpg). Nếu hash không khớp, dừng kiểm tra phiên bản ảnh, không tự sửa hash hoặc audit.

Import notebook `kaggle/CS406_Training.ipynb` lên Kaggle. Điền hai đường dẫn thực tế: CODE_ZIP và RAF_ROOT. Bật GPU accelerator, kiểm tra torch.cuda.is_available(). Notebook sử dụng một GPU (không yêu cầu DDP); chọn GPU phù hợp quota và thời gian phiên chạy. Internet cần thiết cho lần đầu tải official ImageNet weights của torchvision; nếu offline có thể chuẩn bị file full state_dict official tương ứng có quyền sử dụng, đặt LOCAL_WEIGHTS. Không tự động quay về random weights khi thiếu pretrained.
Chạy cell kiểm tra SHA256 + DataLoader; sau đó ACTION='pilot', PIPELINE_ID='P01', SEED=42, RUN=True. Chạy P01 trước để kiểm tra khả năng GPU. Khi COMPLETE thì đổi P02/P03/P04 từng run. Không chạy main trước khi đủ 4 pilot và lock đã tạo.

### CLI tương đương (chạy từ thư mục project trên GPU notebook)
Ví dụ P01, thay /path/to/RAF-DB thành thư mục dữ liệu thật, và --out-root thành nơi kết quả có thể ghi:

```bash
python -m tools.train_experiment --profile pilot --pipeline P01 --root /path/to/RAF-DB --out-root /kaggle/working/CS406_runs --max-hours 4
```

Đổi --pipeline khi chạy P02/P03/P04. Thêm --verify-files cho lần kiểm tra hash đầu tiên nếu chưa chạy check_data_pipeline. Cần bật GPU. Thời lượng 4 giờ là ví dụ dừng sau epoch hoàn thành, không phải cam kết chạy xong trong thời gian đó.

Khóa pipeline sau 4 pilot:

```bash
python -m tools.select_preprocessing --out-root /kaggle/working/CS406_runs
```

Main (ví dụ M01, tiếp M02..M06):
```bash
python -m tools.train_experiment --profile main --model M01 --selection /kaggle/working/CS406_runs/pilot_selection.json --root /path/to/RAF-DB --out-root /kaggle/working/CS406_runs --max-hours 4
```

Không truyền --pipeline thủ công cho main; script đọc lock. Pilot và main mặc định seed42. Các main run trong suite giữ batch/accum, code, configs, device type/GPU/software giống nhau. Thiết bị GPU khác có thể làm khác số học; nếu không thể giữ môi trường, ghi rõ thay đổi và thiết kế suite mới trước khi so sánh.

### Resume

Trong phiên còn output, chạy lại cùng lệnh giữ nguyên mọi tham số run và thêm --resume (có thể đổi --max-hours vì chỉ là giới hạn phiên). Nếu phiên bị ngắt, tải/đính kèm lại thư mục CS406_runs trước đó, dùng RESTORE_ROOT trong notebook để chép sang writable working directory. Giữ **latest.pt cùng candidate_s*_e*.pt và run_spec.json**; chỉ best.pt không đủ resume. Mỗi epoch tạo checkpoint nguyên tử; nếu bị ngắt giữa epoch, resume bắt đầu lại epoch chưa commit. Nếu chưa hoàn thành epoch đầu tiên thì chưa có latest.pt; tạo thư mục suite mới (không xóa dữ liệu gốc). Không ghi đè run đã COMPLETE. Lưu output trước khi session kết thúc; hệ thống không tự bảo đảm giữ checkpoint khi notebook bị thu hồi.

### File output
```
CS406_runs/
  pilot/
    P01_s42/
      run_spec.json
      latest.pt
      candidate_s*_e*.pt
      best.pt             # chỉ khi COMPLETE
      summary.json        # chỉ khi COMPLETE
      history.csv
      learning_curves.png/.svg
    P02_s42/ ...
  pilot_selection.json
  pilot_comparison.csv
  pilot_comparison.png/.svg
  main/
    M01_s42/ ...
```

Biểu đồ learning curves có thể tạo lại với `python -m tools.plot_training --run /path/to/run`. Chỉ metric thực tế của run đó được vẽ. Summary có global best validation metrics, per-class F1, confusion matrix và hash checkpoint. latest.pt có optimizer/scheduler/scaler/progress. Khi COMPLETE chỉ cần giữ best.pt, summary.json, history.csv, run_spec.json, biểu đồ để phân tích/Phase 5 (giữ toàn bộ folder nếu muốn bảo tồn trạng thái). Không cần chia sẻ dataset ảnh để gửi metric.

## 4. Kết thúc đợt pilot
Gửi lại bốn summary.json hoặc pilot_comparison.csv, pilot_selection.json. Chúng ta sẽ phân tích kết quả validation thực tế trước khi chạy main. Đừng dùng số liệu unit test hoặc synthetic sample làm bằng chứng FER.
