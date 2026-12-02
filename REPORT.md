# Báo cáo Day 18

Mã số: 2A202603161
Link fork GitHub: https://github.com/hungpham10122004-boop/K5-L2-DAY18-PhamVanHung-2A202603161-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA GeForce MX550 2 GB (CUDA), CPU Intel Core i5-1235U

## 1. Dữ liệu và rà nhãn

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 108 | 28 | 130 | 1 | 5 | 12 |
| real_train (30 ảnh) | 143 | 13 | 148 | 0 | 8 | 29 |

Rà nhãn trên CVAT local, nạp sẵn nhãn YOLO26x rồi xem từng ảnh ở mức phóng to. Lỗi lớn nhất của nhãn gán sẵn nằm ở tập train: YOLO26x nhận nắp capo của chính xe ghi hình ở đáy ảnh thành `car` trong 16/30 ảnh, có ảnh tới 2–3 box (ví dụ r047, r050, r061), nên 28/29 box bị xóa ở tập train là lỗi này. Ở tập test, lỗi chính là gán `person` cho người đang đạp xe, như r018, r025, r031 và r033; theo quy tắc lab những người này phải bỏ. Model cũng bỏ sót vật nhỏ hoặc bị che: thêm một người áo trắng ở r011, hai người đi bộ ở r058 và một xe tải khuất sau cây ở r053; box người ở r058 vốn chỉ ôm phần chân nên được nới ra cả người. Trường hợp khó quyết định là r014: người ở mép trái rất nhỏ, dáng hơi cúi về phía trước nên có thể đang đạp xe, nhưng khi phóng to không thấy rõ bánh xe nên em giữ là `person`. Ở r030, box `car` nhỏ cạnh gốc cây thực ra là người áo trắng, đã đổi lớp.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.6 | 64.6 | 32.7 | 86.6 |
| synth_only | 40.3 | 52.0 | 28.6 | 100.0 |

Model chỉ học ảnh mô phỏng đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ 40.3 trên ảnh thật, nên gap là 59.7 điểm. Recall của synth_only trên ảnh thật chỉ 32.4% trong khi precision 86.3%: model đoán ít nhưng đoán đúng, tức là chủ yếu bỏ sót. Trong `results/synth_only_misses.jpg`, ảnh r028 cho thấy model chỉ tìm được chiếc xe trắng lớn ở gần, còn toàn bộ dãy xe đỗ nhỏ, xếp chồng lên nhau ở bãi đỗ phía xa đều bị bỏ sót (khung đỏ); r020 cũng mất hết các xe nhỏ ở xa. Khác biệt rõ giữa hai nguồn là ảnh mô phỏng CARLA thường có ít vật thể, vật to, rõ và đứng tách nhau (nhiều ảnh chỉ có một xe buýt và một người đi ngang), còn ảnh thật có nhiều xe nhỏ ở xa, che lấp nhau, ánh nắng gắt và bóng cây. Model học từ ảnh mô phỏng vì vậy không quen với vật nhỏ và đông.

## 3. Quá trình thử nghiệm

| Lượt | Thay đổi so với lượt trước | AP50 thật | car | person |
|---|---|---:|---:|---:|
| thu1 | real_only + 200 ảnh synthetic | 53.5 | 70.4 | 36.5 |
| thu2 | Giảm synthetic còn 100 | 53.4 | 67.9 | 38.9 |
| thu3 | thu2 + lật ngang `fliplr: 0.5` (đơn giản) | 53.9 | 68.7 | 39.1 |
| thu4 | thu3 + 1 bản sao FDA cho ảnh synthetic (nâng cao) | 52.7 | 67.6 | 37.8 |
| thu5 | thu3 nhưng lọc synthetic `night: 0`, `fog: 0` | 51.4 | 69.5 | 33.2 |

thu1: giả thuyết là thêm 200 ảnh mô phỏng giúp model thấy nhiều vật thể hơn. AP50 thật tăng từ 48.6 lên 53.5 (+4.9), car tăng mạnh nhất (+5.8). Quyết định: giữ trộn synthetic, thử giảm số lượng để ảnh thật chiếm tỉ lệ lớn hơn.

thu2: giảm còn 100 ảnh synthetic (chọn ngẫu nhiên, không lọc). AP50 gần như không đổi (53.4), car giảm còn 67.9 nhưng person tăng lên 38.9. Vì 100 ảnh cho kết quả tương đương và train nhanh hơn, em dùng thu2 làm nền cho các lượt augmentation.

thu3: từ thu2 chỉ thêm lật ngang, vì xe và người trong ảnh thật xuất hiện ở cả hai bên đường. AP50 tăng nhẹ lên 53.9, cao nhất trong các lượt. Trong `results/thu3_batch.jpg`, box của xe ở r046, r059 và người trong ảnh mô phỏng vẫn khớp vật sau biến đổi, nắp capo ở đáy ảnh thật không có box. Mức tăng 0.5 điểm là nhỏ nên chỉ coi lật ngang là không gây hại.

thu4: giả thuyết là FDA mượn màu ảnh train thật sẽ làm ảnh mô phỏng giống ảnh thật hơn và thu hẹp gap. Kết quả AP50 giảm còn 52.7. Trong `results/thu4_augmented.jpg`, ảnh mô phỏng ban ngày đổi màu khá tự nhiên, nhưng ảnh đêm và sương mù bị loang các mảng màu tím, xanh rất lạ và chói ở vùng đèn đường, không giống ảnh thật nào. Quyết định: không dùng FDA cho toàn bộ synthetic.

thu5: vì 30 ảnh thật đều ban ngày, em giả thuyết bỏ ảnh mô phỏng đêm và sương mù (giữ 224/448 ảnh rồi lấy 100) sẽ giúp ảnh thật được phát hiện tốt hơn. Kết quả ngược lại: AP50 giảm còn 51.4, car tăng nhẹ (69.5) nhưng person giảm mạnh từ 39.1 xuống 33.2. Có thể ảnh tối và mờ giúp model nhận người trong vùng bóng râm, vốn rất nhiều trong ảnh thật (r021, r027, r032). Quyết định: giữ ảnh đêm và sương mù, chọn thu3.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.6 | 64.6 | 32.7 | 57.4 | 69.0 | 86.6 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.3 | 52.0 | 28.6 | 32.4 | 86.3 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.9 | 68.7 | 39.1 | 59.6 | 70.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.5 | 70.4 | 36.5 | 56.6 | 72.6 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.4 | 67.9 | 38.9 | 60.3 | 71.3 | 99.8 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 52.7 | 67.6 | 37.8 | 58.1 | 73.8 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 51.4 | 69.5 | 33.2 | 56.6 | 76.2 | 100.0 |

Cấu hình đã chọn: thu3

Cấu hình thu3 (30 ảnh thật, 100 ảnh mô phỏng, lật ngang) đạt AP50 thật 53.9, hơn real_only 5.3 điểm; car tăng 4.1 và person tăng 6.4. Kết luận chắc nhất là trộn ảnh mô phỏng với ảnh thật tốt hơn hẳn chỉ dùng ảnh thật hoặc chỉ dùng ảnh mô phỏng, vì cả ba lượt trộn thu1, thu2, thu3 đều cao hơn real_only khoảng 5 điểm. Giới hạn: em chọn cấu hình trên chính 24 ảnh test_real dùng để so sánh, mỗi lượt chỉ chạy một seed, và chênh lệch giữa thu1, thu2, thu3 chỉ 0.1–0.5 điểm, nhỏ hơn mức dao động có thể có do lấy mẫu và train. Vì vậy thứ hạng giữa ba lượt này chưa đáng tin, và điểm 53.9 có thể lạc quan hơn kết quả trên một tập ảnh thật mới. Muốn chắc hơn cần chạy lại vài seed và đánh giá trên tập riêng chưa dùng để chọn cấu hình. Em không sửa `scripts/augment.py`.
