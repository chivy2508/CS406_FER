# Phase 1

## Đề tài
Đánh giá ảnh hưởng của CBAM trên các kiến trúc Deep Learning trong nhận diện biểu cảm khuôn mặt trên RAF-DB.

## Phạm vi đã rà soát
- Gói CS338_Q21_GROUP_6.rar: danh mục file; mã Python chính; báo cáo DOCX; 3 notebook Kaggle (EfficientNet, ConvNeXt, Ensemble) và kết quả in trong notebook.
- Không chạy mã cũ, không tải checkpoint bằng pickle, không huấn luyện lại, không tự nhận kết quả cũ là kết quả RAF-DB.

## Phát hiện từ dự án cũ

| File / thành phần | Phát hiện | Quyết định |
|---|---|---|
| dataset.py | Dùng FER2013 + RAF-DB train, test FER2013; ảnh RAF-DB đọc theo thư mục 1–7; stratified split seed 42. | Viết data pipeline chỉ RAF-DB, giữ split test chính thức; freeze CSV manifest chung. |
| model_effnet.py | EfficientNet-B2 pretrained, CBAM sau features trước GAP, head BN/512/SiLU/dropout 0.4. | Giữ head trong cặp ablation, thêm Identity khi tắt CBAM. |
| model_convnext.py | ConvNeXt-Tiny pretrained, CBAM cùng vị trí, head LN/256/GELU/dropout 0.3. | Giữ head giống nhau giữa Tiny và Small; thêm Tiny/Small baseline. |
| CBAM trong 2 file model | EfficientNet dùng ReLU, ConvNeXt dùng GELU. | Dùng một CBAM ReLU chung để giảm biến nhiễu; reduction 16, kernel 7. |
| train_effnet.py / train_convnext.py | Số epoch tối đa 10/20/30 vs 10/25/40, batch 48 vs 32; learning rate khác. | Cùng protocol và ngân sách trong từng cặp; đề xuất 10/20/30 chung, batch hiệu dụng 32, kiểm tra VRAM trước khi chốt. |
| utils.py / notebook | EarlyStopping được tạo lại ở từng stage, cùng best path; có nguy cơ ghi đè checkpoint có điểm validation cao hơn ở stage trước. | Mỗi stage có best riêng; cuối cùng chọn global best bằng Macro F1 validation. Tải best stage trước làm điểm bắt đầu stage sau. |
| utils.py | model.train() bật train mode cả backbone đã freeze; BatchNorm running stats vẫn có thể thay đổi. | Trainer đặt frozen module ở eval mode, chỉ module trainable ở train mode; test freeze cả buffers. |
| notebook EfficientNet và ConvNeXt | Dùng shuffle (use_sampler=False), focal gamma 1.5; script dùng sampler mặc định và gamma 2.0. Số epoch notebook 10/20/20 và 10/25/20. | Chọn protocol thống nhất theo notebook (shuffle, focal gamma 1.5, smoothing 0.05); không xem script và notebook là kết quả tương đương. |
| utils.py TTA | Augmentation ngẫu nhiên trên tensor đã normalize và bật Dropout (kết hợp TTA, MC Dropout). | Không dùng cho kết quả chính; nếu nghiên cứu thêm, tách hai kỹ thuật, biến đổi trước normalize và dùng seed cố định. |
| ensemble.py | Có soft voting và stacking; sử dụng val probs. | Hoãn ensemble, ưu tiên sáu model độc lập. |
| check_pipeline.py | Kiểm tra paths, duplicate MD5, shapes, mapping và VRAM; vẫn ràng buộc FER2013. | Thay bằng audit RAF-DB; kiểm tra hash bytes và hash pixel đã giải mã; smoke test model ở Phase 3. |
| server_ensemble.py / frontend | Web Demo chạy ensemble. | Nâng cấp sau khi có 6 checkpoint; lưu lựa chọn model và Grad-CAM. |
| báo cáo cũ | Phần dataset nêu RAF-DB 29.672 ảnh (không đồng nhất phạm vi Basic Expression). | Dùng Basic Expression; kỳ vọng 12.271 train và 3.068 test, xác minh dữ liệu thực khi có. |

## Kết quả cũ — chỉ làm mốc lịch sử
Trích output notebook có trong archive, chưa tái hiện. Test của pipeline cũ là FER2013, không đưa các số sau vào bảng đo RAF-DB.

| Mô hình | Accuracy standard | Macro F1 standard | Accuracy TTA | Macro F1 TTA |
|---|---:|---:|---:|---:|
| EfficientNet-B2 + CBAM | 69.70% | 0.6832 | 70.37% | 0.6907 |
| ConvNeXt-Tiny + CBAM | 68.50% | 0.6582 | 69.53% | 0.6691 |

Soft Voting (TTA) 71.83%, Macro F1 0.7052; Stacking 71.64%, Macro F1 0.7049, theo notebook ensemble.

## Thiết kế thực nghiệm mới
Ba cặp M01/M02, M03/M04, M05/M06; CBAM tắt bằng Identity, không thêm bất kỳ thay đổi nào khác trong cặp.
- Cùng dataset split (manifest hash), label order, input 224, loss, augmentation, sampling, schedule, số lượt optimizer update/budget, quy tắc chọn checkpoint.
- Cùng seed cho các cặp; dùng ImageNet weights tương ứng, khởi tạo classifier giống nhau trong cặp (khởi tạo classifier trước CBAM hoặc điều khiển RNG độc lập). Mỗi cấu hình bắt đầu độc lập từ pretrained backbone, không dùng checkpoint baseline để tiếp tục train CBAM.
- Lưu 1 seed pilot, sau đó thêm 2 seed nếu đủ GPU. Báo cáo mean ± SD và delta theo cặp seed. Test chỉ dùng đánh giá cuối cùng sau khi cố định protocol.
- Learning rate có thể khác giữa EfficientNet và ConvNeXt do đặc thù backbone nhưng phải giống nhau trong cặp; Tiny và Small nên dùng chung lịch để nghiên cứu scale. Không điều chỉnh riêng nhánh CBAM trên test.
- Head giữa EfficientNet và ConvNeXt khác nhau vì muốn kế thừa thiết kế cũ; so sánh chênh lệch trong từng cặp là kết luận chính; không diễn giải chênh lệch toàn bộ các backbone chỉ do kiến trúc.
- Dùng batch thực tế đủ ổn định với BN; nếu dùng accumulation, ghi rõ microbatch và ảnh hưởng BN, Mixup. Chưa chốt trước khi benchmark GPU.
- Giữ CLAHE ban đầu để tái sử dụng pipeline; không mặc định CLAHE là tốt hơn RGB. Kiểm chứng bổ sung RGB vs grayscale+CLAHE trên validation, nếu tài nguyên cho phép.
- Độ đo chính: Macro F1 và Accuracy, macro precision/recall, per-class F1/recall, confusion matrix.
- Chi phí: trainable/total parameters, FLOPs hoặc MACs (ghi quy ước), inference latency cùng thiết bị/batch/warmup, peak VRAM, training time.
- Grad-CAM cùng ảnh và cùng target class khi so cặp; cố định cách chọn layer tương đương, scale/overlay; minh họa định tính, không khẳng định causal attention.
- Không suy luận cảm xúc nội tâm hoặc sử dụng dự đoán cho quyết định nhạy cảm: đây là phân loại biểu cảm được gán nhãn trong ảnh.

## Điểm cần hoàn tất khi Phase 2 trở đi
- Chạy audit trên ảnh RAF-DB thật; lưu manifest.csv, audit.json và class_distribution.csv. Kiểm tra nguồn/giấy phép và cấu trúc dataset. Nếu gặp ảnh trùng qua split: dừng, không âm thầm xóa test, xem xét split nhóm trên train nếu cần.
- Viết data loader từ manifest, kiểm thử preprocessing, trực quan hóa phân bố lớp và CLAHE bằng ảnh thật.
- Build 6 models, test tensor, backward, freeze, optimizer và checkpoint; kiểm GPU (ConvNeXt-Small).
- Huấn luyện pilot rồi chốt cấu hình trước khi đánh giá test; tiếp theo xuất metrics, biểu đồ và Web Demo.

## Giới hạn Phase 1
Đây là thiết kế và công cụ kiểm tra dữ liệu, chưa triển khai model/training cho CS406. Môi trường kiểm tra không có PyTorch/Torchvision và không có ảnh RAF-DB thật. Kiểm tra exact byte/pixel không chứng minh không có near-duplicate hoặc cùng danh tính. Count khớp kỳ vọng không chứng minh dataset có nguồn/chia đúng; phải kiểm tra metadata/nguồn. README phân biệt rõ test mô phỏng với benchmark thực.
