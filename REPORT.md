# Báo cáo Day 19 · Active learning

Báo cáo tổng hợp baseline COCO và ba lượt train từ `round0` đến `round2`, đo trên cùng bộ test đã chốt. Các số liệu được lấy từ tệp kết quả trong repo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` pretrained COCO cho tất cả các vòng. Mỗi vòng khởi tạo lại từ weight này và train trên toàn bộ ảnh đã duyệt đến vòng đó. Cấu hình được giữ cố định với 50 epoch, ảnh 640, batch 8, `freeze=23`, optimizer AdamW, `lr0=0.001` và seed train 19.
- **Số ảnh test và số box theo từng lớp** Bộ test có 30 ảnh, gồm 10 ảnh mỗi đoạn R04, R05 và R06. Tổng cộng có 108 box, gồm 83 `car`, 11 `truck` và 14 `pedestrian`. Nhãn và SHA-256 đã được chốt trước baseline. Cả bốn phase có cùng `test_sha256` trong `metrics.json`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng danh sách do `python tools/al.py init --seed 42` tạo. Thuật toán xáo trộn ảnh trong từng đoạn ghi theo seed cố định rồi chọn luân phiên giữa các đoạn để tập train ban đầu có nhiều bối cảnh. Danh sách có 20 ảnh từ 7 đoạn ghi. R01, R02, R03, R07, R08 và R09 mỗi đoạn có 3 ảnh, R10 có 2 ảnh. Khoảng cách nhỏ nhất giữa hai ảnh được chọn trong cùng đoạn là 3,25 giây, đạt yêu cầu tối thiểu 3 giây.
- **Quy ước tôi tự thêm khi gán nhãn** Trong `d19_272.jpg`, các xe nhà di động có động cơ (motorhome) được xếp vào `truck` theo nhóm xe chuyên dụng. Đây là cách diễn giải bổ sung vì guideline chưa nêu riêng motorhome. Với các ảnh còn lại, áp dụng ba lớp và ngưỡng chiều cao 16 px trên ảnh gốc theo guideline, box ôm phần nhìn thấy. Xe buýt, rơ-moóc và người đang đạp xe được bỏ qua.

| Lô nhãn | Ảnh đã duyệt | Box car | Box truck | Box pedestrian | Tổng box |
|---|---:|---:|---:|---:|---:|
| test | 30 | 83 | 11 | 14 | 108 |
| round0 | 20 | 37 | 5 | 4 | 46 |
| round1 | 15 | 54 | 6 | 5 | 65 |
| round2 | 15 | 50 | 5 | 2 | 57 |
| Train cộng dồn đến round2 | 50 | 141 | 16 | 11 | 168 |

## 2. Kết quả từng phase

Bảng dưới đây được chép từ `results/summary.md` do `tools/al.py summary` tạo.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.644 | 0.816 | 0.741 | 0.777 | 0.876 | 0.293 | 0.762 |
| round0 | 20 | 0.660 | 0.823 | 0.731 | 0.775 | 0.899 | 0.463 | 0.618 |
| round1 | 35 | 0.771 | 0.856 | 0.824 | 0.840 | 0.946 | 0.608 | 0.760 |
| round2 | 50 | 0.801 | 0.827 | 0.843 | 0.835 | 0.958 | 0.705 | 0.739 |

Precision, recall và F1 được tính tại confidence 0,25 với IoU 0,50. AP50 sử dụng thêm dự đoán dưới ngưỡng confidence hiển thị trong CSV và preview. Các số trong bảng được làm tròn đến ba chữ số thập phân.

## 3. Từng vòng active learning

Số ảnh được đối chiếu với `selections/roundN.txt`, thống kê box lấy từ `labels/roundN.edits.json`. Cả hai vòng đều duyệt đủ danh sách model chọn. Điểm bất định của vòng 1 lấy từ `results/round0/scores.csv`, điểm của vòng 2 lấy từ `results/round1/scores.csv`.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 44 / 8 / 1 / 12 / 9 | `d19_207.jpg`, uncertainty 0.9354, cao nhất trong danh sách được chọn. Xe đỗ bên phải bị cây và cột che, một xe bị cắt ở mép trái. Giả thuyết là các phần bị che và kích thước nhỏ khiến model khó xác định cạnh box và phân biệt các xe. |
| round2 | 15 / 15 | 41 / 4 / 1 / 11 / 8 | `d19_093.jpg`, uncertainty 0.7528, cao nhất trong danh sách được chọn. Ảnh có xe buýt bên phải và xe bị cắt ở mép trái. Pre-label gán `truck` lên xe buýt và có box gộp vùng xe ở mép ảnh. Giả thuyết là hình dạng lớn của xe buýt và sự chồng lấp làm tăng nhầm lẫn. |

Vòng 1 tăng từ 62 box gợi ý lên 65 box sau sửa, vòng 2 từ 54 lên 57 box. Các box thêm vào bù vật bị sót, còn các box xóa gồm dự đoán trên vật bị loại theo guideline, công trình bên đường hoặc box gộp sai. Số box tăng ròng nhỏ vẫn đi kèm nhiều chỉnh sửa có ý nghĩa về lớp và ranh giới.

`d19_057.jpg` được chọn cho vòng 2 với uncertainty 0.5000 và 0 dự đoán ở ngưỡng 0,05 trong `scores.csv`. Sau khi rà ảnh theo ngưỡng 16 px, ảnh được duyệt với 0 box. Trường hợp này cho thấy ảnh được chọn vẫn cần được kiểm toàn cảnh dù pre-label trống.

## 4. Phân tích

**So sánh model sau train với baseline COCO.** mAP50 tăng từ 0.6435 lên 0.8008 ở vòng 2, tương đương khoảng 15,7 điểm phần trăm. Recall tăng từ 0.741 lên 0.843, còn F1 tăng từ 0.777 lên 0.835. Kết quả phản ánh khả năng thích nghi với nhãn và bối cảnh giao thông của bộ dữ liệu sau khi bổ sung nhãn.

| Lớp | AP50 baseline | AP50 round2 | Chênh lệch AP50 | TP / FP / FN ở round2 |
|---|---:|---:|---:|---|
| car | 0.876 | 0.958 | +0.082 | 78 / 13 / 5 |
| truck | 0.293 | 0.705 | +0.412 | 6 / 4 / 5 |
| pedestrian | 0.762 | 0.739 | -0.023 | 7 / 2 / 7 |

`truck` cải thiện AP50 nhiều nhất, khoảng 41,2 điểm phần trăm. Một giả thuyết là các ví dụ van chở hàng, xe tải và việc loại nhãn trên xe buýt giúp model thích nghi với cách phân lớp của bài. Ở vòng 2, `truck` có AP50 thấp nhất trong ba lớp. Recall tại confidence 0,25 chỉ đạt 6/11, khoảng 0.545. Bộ test của lớp này có 11 box nên vài trường hợp motorhome hoặc van bị nhầm đã ảnh hưởng đáng kể đến điểm.

`pedestrian` giảm khoảng 2,3 điểm phần trăm AP50 so với baseline và có recall thấp nhất ở vòng 2, đạt 7/14 = 0.500. Tập train cuối có 11 box người, so với 141 box `car`. Số ví dụ người ít, người nhỏ, bị che và trong bóng râm là các giả thuyết phù hợp với những lỗi quan sát được. `car` đạt AP50 cao nhất ở mọi phase và tăng lên 0.958, phù hợp với việc lớp này có nhiều ví dụ train nhất.

Diễn biến giữa các vòng cũng có đánh đổi. Từ vòng 0 sang vòng 1, mAP50 tăng khoảng 0.111. Từ vòng 1 sang vòng 2, mAP50 tăng khoảng 0.029 và recall tăng từ 0.824 lên 0.843, trong khi precision giảm từ 0.856 xuống 0.827 và F1 giảm từ 0.840 xuống 0.835. Tổng số FP ở ngưỡng 0,25 tăng từ 15 lên 19, còn FN giảm từ 19 xuống 17. AP50 và F1 dùng cách tổng hợp dự đoán khác nhau nên có thể biến động khác chiều.

**Lỗi theo ID ảnh của model vòng 2.** Các ví dụ dưới đây được đối chiếu giữa ảnh gốc, `labels/test.xml` và `results/round2/test_predictions.csv` theo IoU 0,50.

- **Bỏ sót ở `d19_042.jpg`.** Nhãn test có một người bên phải tại box `(368, 133, 380, 166)`, cao 33 px. CSV vòng 2 có 0 dự đoán `pedestrian` cho ảnh này, làm người đó trở thành FN ở confidence 0,25. Cả ba người được gán trong ảnh đều bị bỏ sót ở ngưỡng này. Giả thuyết là người có bề ngang nhỏ, quần áo tối và đứng dưới tán cây nên khó tách khỏi nền.
- **Nhận nhầm ở `d19_253.jpg`.** Model dự đoán `pedestrian` với confidence 0.6918 tại box `(439.1, 124.1, 466.3, 182.7)`. Vùng này là người đang ngồi trên xe đạp ở mép phải, thuộc đối tượng bị loại theo guideline. Dự đoán này được tính là FP. Giả thuyết là model nhận ra hình người nhưng chưa phân biệt đủ tốt tư thế ngồi trên xe đạp với người đứng hoặc dắt xe.

Ở vòng 2, tổng TP/FP/FN lần lượt là 91/19/17 trên 108 box test. Hai ví dụ trên minh họa cả lỗi bỏ sót vật hợp lệ và lỗi áp dụng sai phạm vi lớp.

**Ảnh model chọn so với vòng 0.** Vòng 0 dùng seed 42 và chọn luân phiên qua 7 đoạn ghi để có tập khởi đầu trải đều. Các vòng sau ưu tiên điểm bất định từ model, đồng thời lọc khoảng cách thời gian và ảnh gần trùng. Vòng 1 tập trung nhiều vào R07 và R08, lần lượt 6 và 4 ảnh trong tổng 15 ảnh. Các ảnh được chọn có xe chồng lấp, vật nhỏ, mép ảnh và tình huống dễ nhầm lớp như xe buýt. Việc rà pre-label vì thế tập trung vào lỗi cụ thể mà model đang gặp.

Mức tăng điểm tổng hợp ảnh hưởng của số ảnh train, thành phần ảnh và chất lượng sửa nhãn. Để tách đóng góp của chiến lược active learning, cần thêm một nhánh đối chứng chọn ảnh ngẫu nhiên với cùng ngân sách gán nhãn và cấu hình train.

## 5. Giới hạn

- **Giới hạn bộ test.** Test có 30 ảnh từ ba đoạn ghi R04, R05 và R06, mỗi đoạn 10 ảnh. Các khung hình trong cùng đoạn có tương quan về cảnh, ánh sáng và góc nhìn. Ảnh gốc 480 × 300 và ngưỡng 16 px cũng giới hạn kết luận về vật rất nhỏ. Kết quả chủ yếu mô tả hiệu năng trên những tình huống có mặt trong bộ test này.
- **Giới hạn nhãn và số mẫu.** Test có 83 box `car`, 11 `truck` và 14 `pedestrian`, nên điểm trung bình theo lớp nhạy với từng trường hợp ở hai lớp ít mẫu. Quy ước motorhome vào `truck`, box chỉ ôm phần thấy và việc xử lý vật bị che có thể ảnh hưởng đến IoU và số FN/FP.
- **Giới hạn thực nghiệm.** Các vòng dùng cùng weight, cấu hình và một seed train 19. Độ biến thiên giữa nhiều seed và khoảng tin cậy của các chỉ số cần được đo thêm để đánh giá độ ổn định của mức tăng điểm.
- **Điểm dừng.** Báo cáo chốt ở `round2`, sau khi hoàn thành hai vòng active learning bắt buộc và train trên 50 ảnh. `models/final.pt` được lấy từ `results/round2/model.pt`, là model của vòng cuối đã train và unpack. Vòng 2 đã sinh 15 ảnh cho `round3`, cùng nhãn gợi ý được lưu để có thể làm tiếp vòng tự chọn.
- **Nếu có thêm hai giờ.** Dành khoảng 30 phút rà lại nhãn train ở các trường hợp người nhỏ, van và xe bị che. Dành 45 phút duyệt đúng 15 ảnh model đã chọn cho vòng 3, sau đó 45 phút train với cùng cấu hình, nhập kết quả và phân tích thêm lỗi theo lớp. Nếu sửa nhãn của một vòng trước, cần chạy lại các vòng bị ảnh hưởng để kết quả và mã băm nhãn train khớp nhau.
