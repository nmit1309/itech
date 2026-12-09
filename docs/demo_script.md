# Kịch bản demo dashboard (Giai đoạn 4B, KHÁM PHÁ)

Dành cho người trình bày trước hội đồng. Thời lượng năm đến bảy phút. Chạy `streamlit run app/Home.py` với `cache_only: true` (không cần mạng, không cần Ollama); trên máy khác, xem README mục "Chạy demo trên máy khác". Mọi số dưới đây tra được về sổ số liệu (`reports/numbers_registry.csv`): số của mô hình qua `configs/dashboard_numbers.yaml`, số của lớp LLM qua `reports/4b_llm_auto_metrics.md`.

Câu nói xuyên suốt: **"được model phân loại là …"**. Không nói "đội chạy …", không nói chiến thuật nào tốt hơn, không đề cập gợi ý chiến thuật.

## Kịch bản

**Phút đầu: Tổng quan (`Home`).**
- Chỉ dải cảnh báo vàng ở đầu trang: đây là công cụ khám phá, nhãn là nhãn do model phân loại.
- Thẻ kết quả chính: model M4 đạt macro-F1 0,491 ± 0,014 trên nhãn người (E-main), hơn luật weak +0,159 [0,070; 0,239].
- Câu nói: "Model học từ nhãn do luật gán tự động, nhưng trên nhãn người nó vẫn hơn chính luật đó."
- Ô giải thích bằng lời ở cuối trang là văn bản AI viết từ các số trên trang, đã qua bộ kiểm tra tự động.

**Phút thứ hai và ba: Possession, hai pha.** Thanh bên: Tập "Demo", rồi chọn trận và possession.
1. Pha `0021500494_0065` (trận `0021500494`), **model đúng so với nhãn người**: được model phân loại là pick-and-roll, nhãn người cũng là pick-and-roll.
   - Chỉ hoạt cảnh sân, cột xác suất năm lớp, biểu đồ SHAP.
   - Ô giải thích: câu đầu (lớp, xác suất) và câu "Lưu ý" do hệ thống viết; phần giữa, hai đặc trưng có |SHAP| lớn nhất, do AI viết.
   - Mở "Xem dữ liệu đưa cho AI": đúng phần số liệu gửi cho model, không có nhãn người, không có tracking.
2. Pha `0021500502_0115` (trận `0021500502`), **model sai so với nhãn người**: được model phân loại là pick-and-roll, nhãn người là motion offense.
   - Câu "Lưu ý" ở cuối ô giải thích nói đúng kiểu nhầm này: precision lớp pick-and-roll trên nhãn người chỉ 0,383, nhiều pha motion offense bị phân loại thành pick-and-roll.
   - Câu nói: "Dashboard không giấu chỗ model yếu: cảnh báo hiện ngay trên pha đó."

**Phút thứ tư: Tra cứu bối cảnh.** Chọn chiều "Thời gian", ô "còn dưới hai phút" (trên giao diện ghi bằng chữ số).
- Phép C1 so với "còn trên sáu phút": tỉ lệ possession được model phân loại là isolation cao hơn +4,85 điểm % [2,30; 7,38], motion offense thấp hơn −7,68 điểm % [−11,26; −4,16] (CI Holm).
- Câu nói: "Đây là mô tả tỉ lệ được model phân loại, không phải tần suất thật, không phải hiệu quả."
- Ô giải thích ở trang này là **câu mẫu tất định**, không phải AI (D48): câu AI cho ô này từng sai dấu.

**Phút thứ năm: Về mô hình.**
- Phần lớn đóng góp SHAP nằm ở nhóm đặc trưng trùng đầu vào luật: 77,0%, so với 66,7% nếu chia đều.
- Lợi thế của M4 so với luật nằm ở các pha luật bỏ trống; trên các pha luật có quyết định, hiệu chỉ +0,028 [−0,042; 0,104].
- Thứ hạng trên test weak không dự báo được thứ hạng trên nhãn người: Spearman 0,34 [−0,28; 0,67] khi bỏ M1.

**Phút cuối: Hạn chế và kết.** Nhãn người do hai người trong nhóm gán, chưa có kappa; không có tỉ số hay kết quả pha bóng, nên không có tầng gợi ý chiến thuật; AI chạy trên máy là model mở cỡ nhỏ.

## Trình diễn AI trực tiếp (tùy chọn, D53)

Chế độ chỉ để trình diễn; không đổi kết quả đã đóng băng. Mặc định dashboard chỉ đọc cache. Chỉ bật khi Ollama đang chạy trên máy trình bày, với đúng model và digest đã chốt trong `configs/llm.yaml`.

Khởi động (Windows PowerShell, trong thư mục repo, venv đã kích hoạt):

```powershell
$env:SMARTCOACH_LLM_LIVE = "1"
streamlit run app/Home.py
```

Tắt: đóng Streamlit, chạy `Remove-Item Env:SMARTCOACH_LLM_LIVE`, rồi chạy lại `streamlit run app/Home.py`.

- Thanh bên phải ghi **"Chế độ AI trực tiếp"**. Nếu thay vào đó là "Chế độ AI trực tiếp không bật được: …" (Ollama không chạy, model chưa có hoặc digest lệch), dashboard đang ở chế độ cache: trình bày như kịch bản chính, không sửa gì trước hội đồng.
- **Chỉ trình diễn trực tiếp một pha**: pha `0021500494_0065` ở phút thứ hai. Bấm **[Sinh lại bằng AI]** trong ô "AI giải thích". Model nhỏ chạy CPU, mỗi lần gọi mất khoảng nửa phút (thời gian ước tính hiện dưới nút và trên thanh tiến trình), nên trong lúc chờ nói tiếp về hoạt cảnh và SHAP.
- Câu sinh xong có nguồn **"AI trực tiếp, chưa được người chấm"**. Câu nói: "Câu này vừa sinh, đi qua cùng bộ kiểm tra; nó không thay câu trong cache và không được tính vào số liệu đánh giá."
- Ô bối cảnh C1, C2 vẫn là câu mẫu tất định (D48), kể cả ở chế độ này; trang Bối cảnh không có nút.
- Trước buổi trình bày: chạy thử một lần trên một pha khác để nạp model vào bộ nhớ (lần gọi đầu chậm hơn).

**Phương án dự phòng là cache.** Quá hai phút chưa xong, hoặc có lỗi, trang tự hiện lại câu của cache và ghi lý do dưới ô; không cần làm gì. Nếu thanh bên báo không bật được, hoặc máy chậm, bỏ phần trình diễn trực tiếp và đi tiếp kịch bản chính bằng cache. Câu sinh trực tiếp được lưu riêng ở `outputs/llm_live/` (gitignore), không ghi đè cache đã đóng băng.

## Câu hỏi hội đồng có thể hỏi

### Sao không có đề xuất chiến thuật?
Để đề xuất cần biết chiến thuật nào hiệu quả hơn, tức cần kết quả từng pha (điểm, PPP). Dữ liệu tracking không có tỉ số; nhóm đã thử nối với play-by-play bốn lần và phép nối không đạt kiểm tra lệch chọn, nên phần này đóng hẳn (D18, D39). Vì vậy mục "gợi ý chiến thuật" của kế hoạch được thay bằng "Tra cứu bối cảnh (mô tả)" (D41), và lớp AI bị cấm nói về đề xuất, kể cả câu phủ định.

### Circularity là gì, có làm hỏng kết quả không?
Nhãn huấn luyện do luật hình học gán, và nhiều đặc trưng của model trùng hoặc tương quan mạnh với đầu vào của luật, nên model có thể chỉ học lại luật. Kết quả không bị "hỏng" nhưng phải đọc thận trọng: nhóm đặc trưng trùng luật mang 77,0% |SHAP| (chia đều: 66,7%); trên nhãn người, model dùng đủ đặc trưng hơn model bỏ nhóm này +0,126 [0,043; 0,212] macro-F1. Lợi thế của M4 so với luật chủ yếu ở các pha luật bỏ trống (trên pha luật có quyết định: +0,028 [−0,042; 0,104]). Vì vậy kết luận chính dựa trên nhãn người, không dựa trên điểm trên nhãn weak.

### Nhãn người tin được đến đâu?
Tập E-main có 217 pha, do hai người trong nhóm gán chia đôi rồi rà chéo; không có hai nhãn độc lập trên cùng một pha nên chưa có kappa. Mọi kết quả trên nhãn người là tạm thời cho tới khi có kappa của gói mù do người ngoài nhóm gán. Isolation là lớp yếu nhất; precision lớp pick-and-roll của M4 chỉ 0,383.

### LLM có bịa số không?
Không bịa số mới, nhưng có viết sai nghĩa. Mọi số trong câu AI phải trùng một số trong dữ liệu gửi cho nó; bộ kiểm tra chặn nếu không. Trên cache demo, số lạ (số không có trong dữ liệu gửi đi) ở mọi lần gọi: không có. Đạt bộ kiểm tra ngay lần gọi đầu: 83,72%; phải dùng câu mẫu: 9,3%. Câu đầu (lớp, xác suất) và câu "Lưu ý" do code viết, nên hai phần này không thể sai số. Nhưng bộ kiểm tra kiểm số và hình thức, không kiểm nghĩa: 2/43 câu qua bộ kiểm tra mà vẫn sai nghĩa. Ở ô bối cảnh C1, AI chép đúng con số nhưng đổi dấu (viết +7,68 thay vì −7,68), vì bộ kiểm tra của loại này so số theo trị tuyệt đối. Ở ô C2, AI nói một lớp đạt quy tắc kết luận trong khi không lớp nào đạt. Hai câu này đã được thay bằng câu mẫu (D48).

### Có câu nào AI viết sai không?
Có. Bộ kiểm tra chặn 11/50 lần gọi. Bảng lý do trượt (`reports/4b_llm_auto_metrics.md`):

| Lý do | Số lần |
|---|---|
| Phần đặc trưng quá dài | 9 |
| Câu ghép quá dài | 7 |
| Nhắc quá ba đặc trưng | 6 |
| Nhắc hạng bốn hoặc năm mà bỏ hạng ba | 2 |
| Thiếu đặc trưng có \|SHAP\| lớn nhất | 1 |

Không lần nào trượt vì số lạ, sai chiều, từ cấm hay tên trường. Câu trượt hai lần thì hiện câu mẫu, có ghi chú "Câu mẫu tự động". Ngoài ra có hai câu qua bộ kiểm tra nhưng vẫn sai nghĩa: câu của hai ô bối cảnh (một hiệu bị đổi dấu, một lớp bị nói là đạt quy tắc khi không lớp nào đạt). Vì vậy ô bối cảnh luôn hiện câu mẫu tất định (D48). Đúng nghĩa và dễ hiểu của câu pha bóng đang được hai người chấm theo rubric đăng ký trước.

### Sao chạy LLM trên máy thay vì dùng API?
Ba lý do: dữ liệu không rời khỏi máy (bundle có nhãn người chưa công bố, dữ liệu NBA chỉ dùng phi thương mại); không phụ thuộc hạn mức hay sự cố của dịch vụ (gói miễn phí của Gemini trả lỗi quá tải liên tục hai ngày, D43–D45); model mở có digest cố định nên tái lập được. Đổi lại: model nhỏ, chạy CPU, trung vị 28,0 s mỗi lần gọi, nên câu được sinh sẵn vào cache và demo chỉ đọc cache.

### SHAP có nghĩa là nhân quả không?
Không. SHAP mô tả đóng góp của từng đặc trưng vào khả năng model chọn một lớp, tức cách model bắt chước luật weak. Câu "làm tăng khả năng model chọn lớp này" nói về model, không nói đặc trưng đó gây ra chiến thuật. Nhóm đặc trưng trùng luật chiếm 77,0% |SHAP| cũng là lý do không đọc SHAP như cơ chế bóng rổ.
