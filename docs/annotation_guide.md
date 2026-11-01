# Hướng dẫn gán nhãn tay

Dành cho 3 người gán nhãn của nhóm. Mục tiêu là tạo tập nhãn tay để kiểm tra độc lập luật tự động và các model, nên **hãy gán theo những gì bạn thấy trong pha bóng**.

## Bạn nhận được gì

- `images/<id>.png`: quỹ đạo cả pha. Xanh là đội tấn công, cam là đội phòng thủ, hồng đậm là bóng. Vòng tròn rỗng là vị trí đầu, dấu x là vị trí cuối, mũi tên cách nhau 1 giây.
- `gifs/<id>.gif`: cùng pha đó chạy lại ở tốc độ thật (5 hình/giây). Nên xem GIF, vì ảnh tĩnh không cho biết hai người có ở gần nhau cùng lúc hay không.
- `sheet_A.csv`, `sheet_B.csv` hoặc `sheet_C.csv`: file của riêng bạn.
- Đội tấn công luôn đánh sang phải, rổ ở bên phải, nửa sân tấn công được tô nền xám.

ID là chuỗi ngẫu nhiên và không cho biết trận đấu. **Người phát gói không được đưa `key.csv`, `annotation_sheet.csv` có điền nhãn của người khác, hoặc `data/real/weak_labels.csv`.**

## Năm nhãn

Chỉ ghi đúng một trong năm giá trị dưới đây, viết thường, không dấu cách thừa.

| Nhãn | Bạn thấy gì trên sân |
|---|---|
| `pick_and_roll` | Một cầu thủ không bóng đến đứng sát người giữ bóng và sát hậu vệ đang kèm người đó, người giữ bóng đi qua khoảng chắn, rồi người chắn rời đi: lao về rổ (roll) hoặc giãn ra ngoài đón bóng (pop). Ghi rõ "pop" ở cột `notes` nếu là pop. |
| `isolation` | Một người giữ bóng phần lớn pha và tự đấu với hậu vệ của mình; bốn đồng đội đứng giãn ra xa và gần như đứng yên; không có khoảng chắn cho người giữ bóng. |
| `motion_offense` | Bóng đổi người nhiều lần, nhiều cầu thủ không bóng cắt và di chuyển liên tục; không có một pha chắn hay một người giữ bóng nào chi phối. |
| `fast_break` | Ngay sau khi đoạt bóng hoặc bắt bóng bật bảng, đội tấn công lao nhanh từ sân nhà qua nửa sân, có người chạy trước hậu vệ, và kết thúc trước khi hàng thủ kịp ổn định. |
| `other` | Không thuộc loại nào ở trên, hoặc không đánh giá được: mất bóng ngay, ném biên rồi ném ngay, pha quá ngắn, dữ liệu có vẻ lỗi, hoặc bạn thật sự không chắc. |

Hướng dẫn cố ý không nêu ngưỡng số (mấy feet, mấy giây), để nhãn tay không bị kéo theo luật tự động. `other` là câu trả lời hợp lệ, đừng cố chọn một trong bốn lớp khi không chắc.

## Khi một pha có nhiều thứ

Áp dụng theo thứ tự:

1. **Hành động dẫn đến kết thúc pha quyết định nhãn**, tức là dẫn đến cú ném, mất bóng hoặc phạm lỗi.
2. **Chạy nhanh rồi tổ chức lại:** nếu hàng thủ đã kịp về và đội tấn công bắt đầu đấu bài bản, bỏ qua đoạn chạy nhanh và xét phần sau. Chỉ gán `fast_break` khi pha kết thúc trong lúc chuyển trạng thái.
3. **Có khoảng chắn rồi đấu một mình:** nếu khoảng chắn tạo ra lợi thế dẫn đến kết thúc, gán `pick_and_roll`. Nếu khoảng chắn không tạo ra gì và sau đó một người đấu một mình lâu, gán `isolation`.
4. **Chuyền nhiều rồi có khoảng chắn ở cuối:** theo quy tắc 1, gán `pick_and_roll`.
5. **Vẫn phân vân giữa hai nhãn:** gán `other` và ghi hai nhãn đó ở cột `notes`.

## Quy trình

1. Đọc hết hướng dẫn và cùng gán thử 3 pha **không nằm trong gói** để thống nhất cách hiểu.
2. Mỗi người tự điền file của mình: cột `label_annotator_<tên>`, cột `notes` nếu cần. Không đổi tên cột, không xóa dòng, không thêm dòng.
3. **Không bàn bạc với nhau trong suốt quá trình gán.** Trong file của bạn có 50 pha cả ba người cùng gán để đo độ đồng thuận, và bạn không biết đó là những pha nào. Bàn bạc sẽ làm số đo này mất ý nghĩa.
4. **Không xem nhãn tự động, `key.csv` hay kết quả model** trước khi gán xong.
5. Nên chia nhiều buổi, mỗi buổi tối đa khoảng 40 pha. Không quay lại sửa theo nhãn của người khác.
6. Nộp file. Người giữ repo chạy:

   ```
   python scripts/import_annotations.py --A sheet_A.csv --B sheet_B.csv --C sheet_C.csv
   ```

   Script từ chối cả lượt nhập nếu file có ID lạ, thiếu dòng, trùng dòng hoặc nhãn ngoài danh sách, và không ghi gì cho đến khi cả ba file hợp lệ. Lỗi được liệt kê để sửa rồi nộp lại.

## Sau khi gán

- Script tính Cohen's kappa từng cặp và Fleiss' kappa trên 50 pha chung.
- Pha chung lấy nhãn theo đa số. Ba người ba ý thì pha đó không vào tập gán tay.
- Mọi pha chung không nhất trí hoàn toàn được ghi vào `disagreements.csv` để thảo luận **sau khi** đã chốt số kappa. Không sửa nhãn gốc để tăng kappa.

## Lưu ý cho người dùng kết quả

Mẫu 250 pha được phân tầng theo trận và độ dài, nhưng có hoán đổi để đủ pha `ambiguous` và đủ lớp hiếm theo nhãn weak (cột `selection_reason` trong `key.csv`). Vì vậy tỉ lệ lớp trong tập gán tay không phải tỉ lệ thật trong dữ liệu.
