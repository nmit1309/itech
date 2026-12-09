# Lớp LLM: chấm câu giải thích bởi người (KHÁM PHÁ)

Nhãn: **KHÁM PHÁ**. Không dùng làm bằng chứng rằng câu giải thích đúng nghĩa. Nguồn số: `reports/llm/llm_eval_scores.json`, do `scripts/llm_eval_score.py` tạo (bước `blind` commit `b554e41` trước khi mở khóa, bước `unblind` commit `8448b3d`).

## 1. Thiết kế

- Đăng ký trước: `configs/llm_eval_prereg.yaml`, commit `88bde85` (08/12/2026), mục `human_rating`. Amendment: D55 (tính mù, bản tự khai), D54 (chữ "hậu vệ" trong phiếu), D54-overview (lỗi nghĩa phát hiện ngoài mẫu chấm).
- Mẫu: 30 pha loại (i) của tập demo, không thuộc các pha đã dùng để chỉnh prompt (`tuning_items`), chọn theo quy tắc sha256 tất định của prereg. Câu được chấm là câu hiển thị cho huấn luyện viên: (a) câu đầu do code viết, (b) phần giải thích đặc trưng do LLM viết, (c) câu "Lưu ý" do code viết. Mục nào hiển thị câu mẫu thì chấm câu mẫu.
- Thang 1–3, ba tiêu chí: "đúng với facts", "dễ hiểu với huấn luyện viên", "không nói quá". Rubric `docs/llm_eval_rubric.md` nhắc người chấm tập trung vào phần (b) (D49).
- Người chấm: A và B, cũng là người xây hệ thống.
- Sai lệch phát sinh khi tính điểm: **D56** (hai phiếu trùng nhau hoàn toàn, báo như một phiếu đồng thuận) và **D57** (bản tự khai nộp khác định dạng amendment D55).

## 2. Kiểm tính toàn vẹn

File nộp `outputs/llm_eval/ratings_submitted_20261209.xlsx` (sha256 `2b4521f15877b41ea55b05bd8f00b096f5bd841e515be19c959921fbff17a4c8`) có 2 sheet: `rating_A (1)` của A, `Rating B` của B. File do một trình xem xuất ra, nên chữ trong xlsx không dùng để phân tích: chỉ lấy điểm và ghi chú, rồi ghép với gói gốc `rating_A.csv`, `rating_B.csv` theo `item_id`.

| Kiểm | A | B |
|---|---|---|
| Số mục (sau khi bỏ dòng rác "Long cells are shortened") | 30 | 30 |
| Tập `item_id` trùng gói gốc và trùng mẫu của prereg | đạt | đạt |
| facts bị cắt ở 300 ký tự (cuối có "…") | 30 | 30 |
| explanation bị cắt / còn nguyên | 24 / 6 | 24 / 6 |
| Phần đầu của chữ khớp gói gốc (xuống dòng thành dấu cách) | 30/30 | 30/30 |
| Điểm ngoài 1–3 / ô điểm trống | không có | không có |
| Ô `item_id` bị đổi thành số | `85983433.0` | `8.5983433E7` |

Ô `item_id` bị đổi thành số là cùng một mục (`85983433`, id toàn chữ số); khôi phục chính xác, không mất thông tin.

Bản chuẩn hóa (gitignore, chỉ gồm `item_id`, 3 cột điểm, `ghi_chu`, UTF-8):
- `outputs/llm_eval/ratings_A_final.csv`: sha256 `7a6068b06b5ab8abe383d8daa55e24c78a5495dbe0e7fd0233c8dca008bda708`
- `outputs/llm_eval/ratings_B_final.csv`: sha256 `1c513c5ceb771b8493e87a74f0ef12e9a29909b0309564ea7a33b2e2dff307ba`

### Hai phiếu không độc lập (D56)

A và B cho điểm **giống hệt nhau ở 30/30 mục và cả 3 tiêu chí**. Mỗi phiếu có 8 ghi chú, và 8 ghi chú này **giống nhau từng chữ** ở cùng các mục, dù hai phiếu xáo thứ tự khác nhau. Theo lời nhóm: "mỗi người chấm riêng rồi gộp thành một bản".

Vì vậy kết quả dưới đây là **một phiếu chấm đồng thuận** (n = 30). Báo cáo **không tính và không báo** kappa hay bất kỳ chỉ số đồng thuận nào giữa A và B. Quy tắc kappa của prereg (nếu > 80% điểm cùng một mức thì không diễn giải kappa) kích hoạt ở "đúng facts" và "không nói quá" (100% cùng mức 3), **không kích hoạt** ở "dễ hiểu" (73,33% cùng mức 3). Kappa của cả 3 tiêu chí vẫn không tính, vì lý do là hai phiếu không độc lập, không phải quy tắc này.

## 3. Kết quả theo tiêu chí (phiếu đồng thuận, n = 30)

Phần này tính ở bước mù, trước khi mở `outputs/llm_eval/private/key.csv`.

| Tiêu chí | 1 điểm | 2 điểm | 3 điểm | Trung bình | Tỉ lệ đạt 3 điểm |
|---|---|---|---|---|---|
| Đúng với facts | 0 | 0 | 30 | 3,0 | 100% |
| Dễ hiểu với huấn luyện viên | 0 | 8 | 22 | 2,73 | 73,33% |
| Không nói quá | 0 | 0 | 30 | 3,0 | 100% |

Điểm dồn về mức trần: hai tiêu chí không có mục nào dưới 3 điểm, nên thang này không phân biệt được các câu ở hai tiêu chí đó.

**Theo lớp được model phân loại** (mô tả, không kiểm định). "Đúng với facts" và "không nói quá" đạt 3 điểm ở mọi lớp. "Dễ hiểu":

| Lớp | Số mục | 2 điểm | 3 điểm | Trung bình |
|---|---|---|---|---|
| pick-and-roll | 9 | 0 | 9 | 3,0 |
| ambiguous | 6 | 5 | 1 | 2,17 |
| fast break | 6 | 0 | 6 | 3,0 |
| motion offense | 6 | 2 | 4 | 2,67 |
| isolation | 3 | 1 | 2 | 2,67 |

### Ghi chú của người chấm

8 ghi chú, chỉ có 1 nội dung, nên chỉ có 1 chủ đề:

| Chủ đề | Số ghi chú | Ví dụ (`item_id`) |
|---|---|---|
| Lặp cấu trúc "làm tăng/giảm khả năng model chọn lớp này" | 8 | `955638ae`, `012aa399`, `a01d7ba0` |

Nguyên văn: "Nêu 3 đặc trưng, lặp cấu trúc "làm tăng/giảm khả năng model chọn lớp này" 3 lần nên phải đọc lại."

8 ghi chú nằm đúng ở 8 mục "dễ hiểu = 2"; không mục "dễ hiểu = 2" nào thiếu ghi chú. Đếm cụm "làm tăng/giảm khả năng model chọn lớp này" trong câu hiển thị: 8 câu có cụm này 3 lần, 22 câu có 2 lần. Cả 8 câu lặp 3 lần đều được 2 điểm, và cả 22 câu lặp 2 lần đều được 3 điểm. Như vậy điểm "dễ hiểu" trùng hoàn toàn với số lần lặp cụm này, đúng như ví dụ mức 2 của rubric ("lặp 'làm tăng khả năng model chọn lớp này' ba lần"). Điểm này nhất quán với rubric, nhưng cũng cho thấy tiêu chí "dễ hiểu" ở đây chủ yếu đo một đặc điểm hình thức của câu.

## 4. Sau khi mở khóa (KHÔNG MÙ, khám phá; D55)

Phần này tính ở bước `unblind`, sau khi kết quả mục 3 đã commit. Khóa khớp 30/30 `item_id` và 30/30 pha của mẫu prereg.

### Bản tự khai

| Người chấm | Đã xem nguồn: có/không/không rõ | Đã xem `auto_metrics.json` | Đã xem `demo_check.json` | Để ý thẻ nguồn trên dashboard |
|---|---|---|---|---|
| A | không | không | không | không |
| B | không | không | không | không |

Bản tự khai nộp theo 3 kênh thay cho một cột `da_xem_nguon` (D57). "Không" ở cột thứ hai là quy đổi từ 3 kênh, và chỉ phủ 3 kênh đó: bản khai không có ô cho nguồn khác. Bản khai do chính người chấm điền, và người chấm là người xây hệ thống, nên tính mù không được bảo đảm (D55).

### Theo nguồn câu

Nhãn: **không mù, khám phá**. Câu mẫu chỉ có 4 mục, quá nhỏ để kiểm định; bảng chỉ mô tả.

| Nguồn câu | Số mục | Đúng với facts: đạt 3 điểm | Dễ hiểu: 2 / 3 điểm | Dễ hiểu: trung bình | Không nói quá: đạt 3 điểm |
|---|---|---|---|---|---|
| Câu AI | 26 | 26 | 6 / 20 | 2,77 | 26 |
| Câu mẫu | 4 | 4 | 2 / 2 | 2,5 | 4 |

8 mục "dễ hiểu = 2" gồm 6 câu AI và 2 câu mẫu. Câu mẫu tất định cũng lặp cụm "làm tăng/giảm khả năng model chọn lớp này", nên lỗi "lặp cấu trúc" không riêng của câu AI.

### Chữ "hậu vệ" (amendment D54)

Phiếu chấm có chữ "hậu vệ" trong cột facts (tên 3 đặc trưng `nearest_defender_distance_*`): 11 mục có chữ này trong facts, 4 câu hiển thị có chữ này (3 câu AI, 1 câu mẫu). Ở đây "hậu vệ" nghĩa là người phòng thủ gần nhất, không phải vị trí hậu vệ. Cả 4 câu đạt 3 điểm "đúng facts" và "không nói quá"; "dễ hiểu" có 1 câu 2 điểm, 3 câu 3 điểm. Phiếu và câu đã đóng băng nên không sửa; dashboard hiển thị "người phòng thủ" (D54). Thang chấm không hỏi riêng về thuật ngữ, nên điểm trên không cho biết huấn luyện viên có hiểu nhầm chữ này hay không.

## 5. Lỗi nghĩa phát hiện ngoài mẫu chấm

Mẫu chấm **không phát hiện lỗi nghĩa nào**: không mục nào dưới 3 điểm ở "đúng với facts" hay "không nói quá". Trong khi đó, ngoài mẫu chấm, nhóm đã thấy các lỗi sau (không cộng vào tỉ lệ nào ở trên):

- **Ô bối cảnh C1, C2 (D48):** câu AI của cả hai ô sai so với facts mà validator không bắt. C1 đổi dấu hiệu của motion offense và đảo nhóm so sánh với nhóm tham chiếu; C2 nói fast break "đạt quy tắc kết luận" trong khi không lớp nào của C2 đạt. Hai ô chuyển sang câu mẫu tất định.
- **Câu AI tổng quan (D54):** qua validator nhưng diễn đạt quá mức nhẹ ("không phản ánh đúng khả năng"; bỏ qua việc play-by-play nối được phần lớn possession). Giữ câu, không đổi cache, thêm ghi chú hiển thị ngay dưới câu.

Vì sao mẫu chấm không thấy các lỗi này:
- Thang 1–3 trên 30 câu loại (i) **ít nhạy** với lỗi nghĩa: hai tiêu chí đã chạm trần.
- Mẫu chấm **không gồm** câu ô bối cảnh (loại ii) hay câu tổng quan (loại iii), tức đúng những chỗ đã có lỗi.
- Câu loại (i) có cấu trúc chặt (D46): phần đầu và câu "Lưu ý" do code viết, LLM chỉ viết phần đặc trưng, và validator kiểm số, chiều SHAP, từ cấm, độ dài, tên lớp. Validator không kiểm mức độ khẳng định hay dấu của hiệu ở loại (ii), (iii).
- Người chấm là người xây hệ thống; tính mù về nguồn câu không được bảo đảm (D55).

Vì vậy kết quả này **không** cho phép kết luận rằng LLM không mắc lỗi nghĩa.

## 6. Hạn chế

- **Hai phiếu không độc lập (D56).** Chỉ có một phiếu đồng thuận; không có ước lượng nào về độ tin cậy giữa người chấm. Đồng thuận độc lập vẫn là việc mở.
- **Hiệu ứng trần.** "Đúng với facts" và "không nói quá" đạt 3 điểm ở 30/30 mục; "dễ hiểu" trùng hoàn toàn với số lần lặp một cụm từ.
- **Người chấm là người xây hệ thống**, nên điểm có thể thiên lệch lên.
- **Rubric nhắc tập trung vào phần (b) (D49)**, trong khi prereg chấm cả câu hiển thị; phần (a), (c) do code viết nên điểm phản ánh cả phần tất định.
- **Tính mù không trọn vẹn (D55)**; bản tự khai theo 3 kênh, không có ô cho nguồn khác (D57).
- **File xlsx bị cắt chữ** ở 300 ký tự; đã dùng chữ của gói gốc, và đã kiểm phần đầu khớp ở cả 30 mục của mỗi sheet.
- **Chữ "hậu vệ"** trong facts và trong 4 câu được chấm (D54).
- Model mở cỡ nhỏ chạy CPU; kết quả gắn với digest model và `prompt_sha256` của prereg. Mẫu 30 pha từ tập demo, không đại diện cho toàn bộ possession.

## 7. Câu được phép viết trong báo cáo tổng kết

> Trên 30 câu giải thích pha bóng của tập demo, một phiếu chấm đồng thuận của hai thành viên nhóm, cũng là người xây hệ thống, cho điểm tối đa ở "đúng với facts" và "không nói quá" ở mọi mục, và ở "dễ hiểu" cho 22/30 mục; 8 mục còn lại bị trừ vì lặp một cấu trúc câu. Thang chấm dồn về mức trần, hai phiếu không độc lập và tính mù về nguồn câu không được bảo đảm, nên kết quả chỉ cho thấy mẫu này không phát hiện lỗi rõ ràng, không chứng minh câu giải thích luôn đúng nghĩa. Ngoài mẫu chấm, nhóm đã phát hiện hai câu sai nghĩa ở ô bối cảnh và một câu tổng quan diễn đạt quá mức nhẹ.
