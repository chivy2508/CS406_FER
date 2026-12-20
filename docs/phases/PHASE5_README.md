# CS406.R11 — Phase 5: Test Evaluation

Bổ sung vào project CS406_FER đã hoàn thành Phase 1–4. Không thay thế hay sửa source của trainer/manifest cũ. Reference được khóa từ CS406_Main_Metrics.zip thật (6 model, seed 42, P01), và pilot_selection.json thật. Không dùng test để điều chỉnh hoặc chọn lại hyperparameter.

## Windows: đóng gói
Giải nén CS406_FER_Phase5.zip vào thư mục project hiện có (giữ đúng cấu trúc thư mục). Các file M01_s42.zip ... M06_s42.zip phải nằm trong Downloads. Chạy:
```powershell
python -m unittest discover -s tests -p test_phase5.py -v
python -m tools.package_test_inputs --zip-dir "$env:USERPROFILE\Downloads" --out "$env:USERPROFILE\Downloads\CS406_Test_Inputs.zip"
```
Từng run được kiểm tra metadata reference, history SHA256, và best.pt SHA256. Gói mới chứa 6 best.pt, metadata, code Phase 5, 2 file khóa. Không chứa optimizer/latest/candidate/ảnh RAF-DB. Giữ nguyên ZIP train đầy đủ của bạn. File input mới khoảng 660–700 MiB, không gửi qua ChatGPT.

## Kaggle
1. Tạo dataset **CS406 FER Test Inputs**, Private; upload CS406_Test_Inputs.zip. Kaggle có thể giải nén tự động.
2. Import notebook kaggle/CS406_Test_Evaluation.ipynb vào Notebook mới, thêm đúng 3 dataset: CS406 FER Source Code (bản dùng huấn luyện), RAF-DB DATASET, CS406 FER Test Inputs. Dùng một Tesla T4. Không cần Internet tải pretrained weights.
3. Chạy cell setup, kiểm tra đường dẫn. Sau đó đặt RUN=True và chạy cell 2. Script kiểm tra mọi checkpoint trước khi chạy, verifies từng ảnh test; tải trọng số bằng weights_only=True, strict=True; dùng DataLoader test tuần tự, không augmentation, không TTA. FP32 thống nhất. So sánh validation (precision lúc train, AMP) và test (FP32) có thể có khác biệt nhỏ do precision.
4. Cell 3 tạo CS406_Test_Results.zip, tải về và gửi để tổng hợp. Số liệu chưa có cho tới khi user thực sự chạy GPU. Tệp dự đoán gồm path tương đối, nhãn đúng/dự đoán, xác suất 7 lớp; không chứa ảnh. Lưu private, tuân thủ điều khoản RAF-DB.
5. Nếu source fingerprint mismatch: lấy lại chính xác source đã dùng huấn luyện, không sửa fingerprint hay lách guard. Nếu một run tampered/missing, xuất lại từ checkpoint đúng. Script từ chối overwrite output đã tồn tại; dùng thư mục mới nếu cần rerun. Nếu evaluation lỗi, staging directory được giữ để chẩn đoán (không gọi là kết quả complete).

## CLI
```bash
python -m tools.evaluate_test --root data/RAF-DB --manifest results/data/manifest.csv --input-root <extracted_CS406_Test_Inputs> --out results/test_evaluation --device cuda --batch-size 16 --num-workers 2
```
--check-only thực hiện preflight mà không suy luận. Hỗ trợ CPU khi chọn rõ --device cpu (chậm hơn); không trộn thiết bị trong một suite. Test inference dùng 6 checkpoint đã chọn từ validation. Không train, không ensemble, không TTA. Chi phí evaluation ghi để tham khảo, chưa phải benchmark latency. Kết quả một seed chỉ mô tả, không kết luận ý nghĩa thống kê.

## Output
evaluation_summary.json; test_summary.csv; test_ablation.csv; test_per_class.csv; M01..M06/test_metrics.json, test_predictions.csv, confusion_matrix_counts.csv, confusion_matrix.png/svg; test_comparison, validation_vs_test, test_per_class, test_cbam_delta PNG/SVG. Output staging chỉ đổi tên thành folder complete khi cả 6 model và plot hoàn tất.

## Verification
Synthetic tests verify logic, reporting, strict metadata/lock checks; actual provided main metadata verified independently. This development environment lacks PyTorch/torchvision/OpenCV and the real RAF-DB dataset/checkpoints M03–M06. End-to-end inference must be validated in Kaggle. No fabricated test scores are included.
