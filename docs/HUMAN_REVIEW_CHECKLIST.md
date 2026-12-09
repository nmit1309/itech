# Danh sách phần cần con người kiểm tra trước nghiệm thu

- **Commit đang kiểm:** `d1cb46d3513d1b45b20d8e65cdc86a1c8c80f85a` (nhánh `stage4-dashboard`, cây sạch). README nhánh `main` của repo cha đọc ở commit `04ae709`.
- **Ngày tạo:** 09/12/2026. **Bản lược** (commit ngày 09/12/2026, sau khi A, B nộp phiếu chấm): bỏ Phụ lục 6 (ứng viên pha trình chiếu, có cột khớp nhãn người) và chi tiết mục P0-01. Bản đầy đủ chỉ ở máy local (`docs/local_review/`, gitignore). Trạng thái các mục là trạng thái lúc tạo, không cập nhật ở bản này.
- **Tổng số mục:** 40, gồm **P0: 17**, **P1: 15**, **P2: 8**.
- **Thời gian ước tính theo người** (tổng; trong ngoặc là phần P0):

  | Người | Tổng | P0 |
  |---|---|---|
  | Chủ nhiệm | khoảng 9 giờ 20 phút | khoảng 3 giờ 45 phút |
  | Người hiểu bóng rổ | khoảng 3 giờ | khoảng 2 giờ 15 phút |
  | Người hướng dẫn | khoảng 4 giờ 50 phút | khoảng 1 giờ 20 phút |
  | A | khoảng 15 phút, **chỉ sau khi nộp phiếu chấm** | 0 |
  | B | khoảng 15 phút, **chỉ sau khi nộp phiếu chấm** | 0 |

**Về tính mù của việc chấm LLM.** A và B đã nộp phiếu chấm (09/12/2026). Kết quả: `reports/4b_llm_eval.md` (D55, D56, D57). Phụ lục 1 chỉ có các mục cache **không thuộc** mẫu chấm, tức danh sách `human_rating.sample` của `configs/llm_eval_prereg.yaml`.

**Mẫu mỗi mục:** Ở đâu / Vì sao cần người / Cách kiểm / Ai, Thời gian, Chặn gì. Mã trong ngoặc vuông (A1, B3, …) là mục tương ứng của prompt.

---

## P0: chặn nghiệm thu

- [ ] **[P0-01][Mù] Kiểm xem nguồn câu (AI hay câu mẫu) của mẫu chấm đã lộ cho A, B hay chưa**
      Chi tiết chỉ có ở bản đầy đủ (local). Kết quả: A và B tự khai trước khi mở khóa (D55, D57); so sánh câu AI với câu mẫu báo là không mù (`reports/4b_llm_eval.md`).

- [ ] **[P0-02][A1] Đọc nghĩa câu tổng quan do AI viết trên Home** (Phụ lục 1, mục O1)
      Ở đâu: cache `33679aa27e53…`; hiện ở khối "AI giải thích" của Home; kịch bản demo nhắc tới ở phút đầu
      Vì sao cần người: validator chỉ kiểm số và hình thức. D48 cho thấy đã có câu qua validator mà sai nghĩa.
      Cách kiểm: đối chiếu từng mệnh đề với 3 thông điệp và 6 ý Hạn chế trong facts. Xem câu có nói quá không, ví dụ "model phân loại chiến thuật tốt hơn luật weak" mà không nêu điều kiện "trên nhãn người, tạm thời".
      Ai: chủ nhiệm | Thời gian: 5 phút | Chặn: demo

- [ ] **[P0-03][A1] Đọc nghĩa 10 câu pha bóng trong cache không thuộc mẫu chấm** (Phụ lục 1, P1–P10)
      Ở đâu: `outputs/llm/cache/<khóa>.json`; hiện khi chọn pha tương ứng ở trang Possession
      Vì sao cần người: máy đã so dấu, mức và giá trị (khớp facts ở cả 10 câu), nhưng không phán được câu có làm người đọc hiểu sai về bóng rổ không. Ví dụ: P6 viết "quãng dịch chuyển dọc sân ở mức thấp làm tăng khả năng" phân loại fast break; P3 viết "làm tăng khả năng model chọn lớp này" với lớp ambiguous.
      Cách kiểm: trả lời câu hỏi ở cột cuối của Phụ lục 1 cho từng pha. Ưu tiên các pha có trong danh sách trình chiếu (Phụ lục 6 của bản đầy đủ, local).
      Ai: người hiểu bóng rổ | Thời gian: 20 phút | Chặn: demo

- [ ] **[P0-04][A2] Đọc banner, 3 thông điệp và 5 thẻ số của Home** (Phụ lục 4, phần a)
      Ở đâu: `src/smartcoach/dashboard/text.py:9-13`, `:35-63`, `:165-169`
      Vì sao cần người: test chỉ quét từ cấm và token số, không kiểm ý có đúng với kết quả không.
      Cách kiểm: đối chiếu với `docs/tong_hop_ket_qua_results.md` (R3–R6) và `reports/3.5b_report.md`. Ba chỗ cần cân nhắc: tiêu đề "Model hơn luật weak trên nhãn người, **nhờ** các pha luật bỏ trống" (chữ "nhờ" có sắc thái nhân quả); "Test trên nhãn weak **xếp hạng model sai**" (Spearman bỏ M1 là 0,34 với CI [−0,28; 0,67], tức chứa 0, nên "không dự báo được" có thể sát hơn "sai"); "Circularity đo được hai lần".
      Ai: chủ nhiệm + người hướng dẫn | Thời gian: 20 phút | Chặn: demo, báo cáo

- [ ] **[P0-05][A2] Đọc 7 ý của hộp Hạn chế trên Home**
      Ở đâu: `src/smartcoach/dashboard/text.py:64-80` (6 ý trong `LIMITATIONS`, ý 7 trong `LIMITATIONS_HOME_ONLY`)
      Vì sao cần người: máy chỉ kiểm từ cấm và token số, không kiểm ý có đúng với kết quả không. Ví dụ ý 2 "Mẫu nhãn người chọn phân tầng theo nhãn gợi ý": cần người biết quy trình chọn bảng 300 để xác nhận.
      Cách kiểm: đọc từng ý, đối chiếu `docs/limitations.md`. `CONTEXT_bao_cao_tong_ket.md` **không có trong repo**, nên phải đối chiếu tay với bản của nhóm.
      Ai: chủ nhiệm | Thời gian: 10 phút | Chặn: demo, báo cáo

- [ ] **[P0-06][A2] Đọc chữ cố định của trang Possession, Bối cảnh, Mô hình và các ghi chú LLM** (Phụ lục 4, phần b–e)
      Ở đâu: `text.py:83-146`, `src/smartcoach/dashboard/view.py:229-232` (cảnh báo lớp), `src/smartcoach/llm/compose.py:13`, `src/smartcoach/dashboard/context.py:19-77`, `src/smartcoach/llm/templates.py:29-50` (câu mẫu)
      Vì sao cần người: đúng nghĩa, không gợi ý nhân quả hay đề xuất, tiếng Việt tự nhiên. Máy không đánh giá được.
      Cách kiểm: đọc một lượt theo Phụ lục 4; đánh dấu câu cần sửa (không sửa ở bước này).
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: demo

- [ ] **[P0-07][A3] Xác nhận tên và mô tả tiếng Việt của 21 đặc trưng**
      Ở đâu: `configs/feature_dictionary_vi.yaml` (tên hiện trên SHAP, trong facts và câu AI)
      Vì sao cần người: cần người hiểu bóng rổ. Riêng **"hậu vệ"** được dùng cho "người phòng thủ" ở 3 đặc trưng `nearest_defender_distance_*` (`vi_name` dòng 71–86). Trong bóng rổ tiếng Việt, "hậu vệ" thường là **vị trí** (guard), nên HLV có thể hiểu sai. Mô tả thì lại viết "cầu thủ phòng thủ", tức hai chỗ không thống nhất. Các mô tả khác cần xác nhận: "người gần bóng" là proxy người cầm bóng; "Số lần đổi người gần bóng … gần với số lần chuyền".
      Cách kiểm: đọc 21 mục; với mỗi mục ghi "đúng / sửa thành …". Lưu ý: file này có sha trong manifest bundle, và tên đặc trưng nằm trong facts nên đổi chữ sẽ đổi khóa cache. Đổi thì phải ghi D-log, dựng lại bundle và cache.
      Ai: người hiểu bóng rổ | Thời gian: 30 phút | Chặn: demo, báo cáo

- [ ] **[P0-08][B1] Đánh giá định nghĩa 4 chiến thuật của luật weak 3.4c** (Phụ lục 5)
      Ở đâu: `configs/labeling.yaml`, `src/smartcoach/labeling/weak.py:105-248`
      Vì sao cần người: chính file config ghi mọi ngưỡng là **giả định, nhóm chưa duyệt**. Mọi kết quả M3, circularity và SHAP đều dựa trên luật này.
      Cách kiểm: đọc Phụ lục 5; với mỗi điều kiện ghi "hợp lý / không hợp lý, vì …". Kết quả chỉ dùng để **mô tả trong báo cáo**. Không chỉnh ngưỡng: chỉnh sau khi đã thấy nhãn người là sai lệch.
      Ai: người hiểu bóng rổ | Thời gian: 30 phút | Chặn: báo cáo

- [ ] **[P0-09][B2] Quyết định cách mô tả con số 37,9%**
      Ở đâu: `reports/3.5b_report.md:121-129`
      Vì sao cần người: 37,9% **không phải** tỉ trọng lỗi của riêng ranh giới early offense / fast break. Đó là tỉ trọng lỗi kỳ vọng của **cả nhóm thẻ "Ranh giới định nghĩa"** (early offense, handoff, pick-and-pop, post-up, hai giai đoạn, nửa sân sau), chỉ trên E-annA (n = 102). Một pha có thể thuộc nhiều nhóm. Nếu báo cáo hoặc slide viết "early offense chiếm 37,9% lỗi" là sai.
      Cách kiểm: tìm mọi chỗ trích 37,9% trong bản docx và slide; viết lại đúng phạm vi. Nếu cần một số riêng cho early offense thì số đó chưa có trong sổ, và phải tính như phân tích khám phá mới.
      Ai: chủ nhiệm + người hiểu bóng rổ | Thời gian: 15 phút | Chặn: báo cáo

- [ ] **[P0-10][B3] Chọn 6–8 pha sẽ trình chiếu và xem hoạt cảnh** (Phụ lục 6 của bản đầy đủ, local)
      Ở đâu: dashboard, tập "Demo" (40 pha); danh sách ứng viên ở Phụ lục 6 của bản đầy đủ (local)
      Vì sao cần người: chỉ người xem hoạt cảnh mới biết pha có **nhìn giống** chiến thuật được nêu không, để không trình chiếu pha gây hiểu nhầm.
      Cách kiểm: với mỗi pha ứng viên: xem hoạt cảnh ít nhất 2 lần, ghi "giống / không giống / không rõ"; bỏ pha "không giống" khỏi danh sách trình chiếu (trừ pha cố ý dùng làm ví dụ model sai).
      Ai: người hiểu bóng rổ (A, B **chỉ sau khi nộp phiếu chấm**) | Thời gian: 40 phút | Chặn: demo

- [ ] **[P0-11][G3] Rà `docs/demo_script.md`**
      Ở đâu: `docs/demo_script.md`
      Vì sao cần người: máy đã kiểm 2 pha được nhắc **có** trong tập demo và lớp model khớp với lời kịch bản. Máy không đo được thời lượng đọc to, và không biết bộ câu hỏi thật của hội đồng.
      Cách kiểm: (1) bấm giờ khi đọc to và thao tác thật (mục tiêu 5–7 phút). (2) Kịch bản có **7** câu hỏi, không phải 6 (dòng 38, 41, 44, 47, 50, 63, 66); đối chiếu với 6 câu hỏi nhóm dự kiến. (3) Mục Possession nêu nguồn phần giữa của câu giải thích. Đối chiếu hai pha được nhắc với danh sách mẫu chấm trong prereg; nếu trùng thì kịch bản này thuộc nhóm file A, B chưa được đọc (P0-01). (4) Dòng 24 "trên giao diện ghi bằng chữ số": xem lại trên giao diện thật.
      Ai: chủ nhiệm | Thời gian: 30 phút | Chặn: demo

- [ ] **[P0-12][G2] Chạy thử demo trên đúng máy sẽ dùng để bảo vệ**
      Ở đâu: máy bảo vệ, gói `outputs/demo_pack_6f8d0a2.zip`
      Vì sao cần người: máy đã chạy `check_demo --fresh-clone` ở `6f8d0a2` (đạt, 40/40 pha, 26,7 s). HEAD `d1cb46d` chỉ đổi `.gitignore` và `reports/deviations.md`, nên không cần đóng gói lại. Máy không kiểm được máy chiếu và mạng ở phòng bảo vệ.
      Cách kiểm: tắt mạng; không chạy Ollama; `cache_only: true` (`configs/llm.yaml:29`); bấm giờ từ lúc gõ lệnh tới khi Home hiện; chiếu ở độ phân giải của máy chiếu (thử cả khổ hẹp); đi đủ 4 trang và các pha đã chọn ở P0-10; xem font Barlow có tải không (khi thiếu sẽ rơi về font hệ thống).
      Ai: chủ nhiệm | Thời gian: 45 phút | Chặn: demo

- [ ] **[P0-13][C2] Tự tính lại các số chủ chốt ít nhất một lần** (Phụ lục 2, phần B)
      Ở đâu: Phụ lục 2, khối lệnh 1 (dưới 5 giây) và khối 2–4
      Vì sao cần người: `check_numbers` chỉ chứng minh số khớp file nguồn, không chứng minh file nguồn tính đúng.
      Cách kiểm: chạy các khối lệnh. Đối với số điểm, so đúng tới chữ số in ra. Đối với CI, so gần đúng (±0,01, vì bootstrap độc lập dùng ít lần lặp hơn). Riêng CI Holm của 3d-2 chạy lại bằng script gốc. Máy đã chạy thử trong lần rà này: mọi số điểm khớp.
      Ai: chủ nhiệm | Thời gian: 30 phút | Chặn: báo cáo, demo

- [ ] **[P0-14][F1] Điều khoản dữ liệu: SportVU, NBA.com play-by-play, repo sealneaward, file xlsx**
      Ở đâu: README `smartcoach-model` mục "Dữ liệu" (dòng 260–276); README nhánh `main` ("**Điều khoản dữ liệu chưa rõ** (việc treo)"); `scripts/fetch_pbp.md`; `docs/team_expectations.md:9` ("File xlsx không có danh sách nguồn")
      Vì sao cần người: máy không đọc được điều khoản NBA.com, và không biết nguồn gốc file xlsx. Giấy phép MIT của các repo chỉ áp dụng cho mã.
      Cách kiểm: đọc nguyên văn điều khoản NBA.com (Terms of Use) và README hoặc giấy phép của `linouk23/NBA-Player-Movements` và `sealneaward/nba-movement-data`; ghi kết luận "được dùng cho nghiên cứu / được công bố hình, số / không phân phối lại file thô". Hỏi người lập file `docs/external/i TECH _ NBA 2015-16 Top8 offense defense tactics.xlsx` về nguồn.
      Ai: người hướng dẫn | Thời gian: 60 phút | Chặn: báo cáo, công bố

- [ ] **[P0-15][F3] Phiếu đồng ý của người gán và người chấm**
      Ở đâu: ngoài repo (README nhánh `main` ghi lưu ở Drive nhóm, file 7z có mật khẩu)
      Vì sao cần người: gói demo chứa nhãn người của 160 pha và được phát "cho người được phép". Máy không xem được phiếu.
      Cách kiểm: xác nhận có phiếu đồng ý của A, B (người gán bảng 300 và người chấm LLM) và của người gán gói mù, ghi rõ phạm vi (dùng trong báo cáo, trong demo, chia sẻ dữ liệu nhãn). Không có phiếu thì không phát gói demo cho người ngoài nhóm.
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: demo, đạo đức

- [ ] **[P0-16][E3] Gói mù 60: ai gán, đã phát chưa, người gán có quyền repo không**
      Ở đâu: `data/annotations/blind_pack_v1/` (local; `sheet.csv` hiện còn trống), `HUONG_DAN.md` của gói, D52 trong `reports/deviations.md:125`
      Vì sao cần người: repo không ghi tên người gán gói mù. D52 yêu cầu người gán **không** có quyền repo, vì 4/60 pha đã lộ nhãn trong 2 báo cáo đã push.
      Cách kiểm: ghi tên người gán (ngoài repo), xác nhận người đó không phải A hoặc B; đối chiếu với danh sách Collaborators (P0-17). Máy đã kiểm: `HUONG_DAN.md` không có nhãn gợi ý hay nhãn cũ, và `sheet.csv` chỉ có cột `id,label,notes`, các ô nhãn trống.
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: kappa, báo cáo

- [ ] **[P0-17][F5] Kiểm Collaborators của GitHub**
      Ở đâu: GitHub, repo `itech`, Settings → Collaborators (máy không xem được)
      Vì sao cần người: P0-01 (A, B đọc được `reports/llm/auto_metrics.json` nếu có quyền) và D52 (người gán gói mù không được có quyền).
      Cách kiểm: chụp danh sách Collaborators và quyền từng người, lưu ngoài repo; so với P0-01 và P0-16.
      Ai: chủ nhiệm | Thời gian: 10 phút | Chặn: kappa, đánh giá LLM

## P1: nên làm trước nghiệm thu

- [ ] **[P1-01][A1] Xác nhận mô tả của D48 về hai ô bối cảnh** (Phụ lục 1, C1 và C2)
      Ở đâu: cache `b1b97473aaf9…` (C1), `a6eb6a5c43b0…` (C2); không hiển thị trên dashboard (D48)
      Vì sao cần người: D48 và `docs/limitations.md` mục 18 nói hai câu này sai nghĩa. Người đọc nên tự thấy chỗ sai trước khi nhắc trong báo cáo hay trả lời hội đồng.
      Cách kiểm: đọc hai câu cạnh facts. Máy đã thấy: C1 viết motion offense "+7,68" trong khi facts là −7,68; C2 viết fast break "đạt quy tắc kết luận" trong khi cả 4 dòng có `passed: false`.
      Ai: chủ nhiệm | Thời gian: 5 phút | Chặn: báo cáo

- [ ] **[P1-02][A4] Đọc các câu diễn giải bóng rổ trong báo cáo**
      Ở đâu (file:dòng):
        - `docs/tong_hop_ket_qua_results.md:146`: "Đây là các proxy cho màn chắn (screen) trong luật weak. Motion offense cũng có nhiều màn chắn không bóng, nên các proxy này không tách được màn chắn có bóng với không bóng."
        - `docs/tong_hop_ket_qua_results.md:145`: "Lớp isolation yếu phần lớn vì model thừa hưởng việc luật bỏ trống."
        - `reports/3d-0_join4_report.md:93` và `docs/tong_hop_ket_qua_results.md:116`: "Isolation tập trung ở run không biết đội (38,27%) và run còn `unmatched` (23,16%)."
        - `reports/3d-2_report.md:198`: "Nếu possession cuối hiệp ngắn hơn, một phần hiệu ở C1 có thể đến từ độ dài thay vì từ kiểu chơi."
        - `reports/3d-2_report.md:383`: "Ô < 2 phút vì vậy không đại diện cho mọi pha cuối hiệp."
        - `docs/followups.md:16-17`, mục 16–20 (isolation bị bỏ sót, motion nhầm thành pick-and-roll, fast break ít phụ thuộc luật, ambiguous gắn với pha ngắn)
        - `docs/demo_script.md:42`, `:67` (circularity, SHAP không phải cơ chế bóng rổ)
      Câu "possession cuối hiệp có thể dành cho một người ghi điểm" **không tìm thấy** trong repo; có lẽ chỉ có trong bản docx.
      Vì sao cần người: máy không phán được lời giải thích có đúng về bóng rổ hay không.
      Cách kiểm: với mỗi câu ghi "đúng / nói quá / sai"; câu nào vào bài báo thì ưu tiên.
      Ai: người hiểu bóng rổ | Thời gian: 30 phút | Chặn: báo cáo

- [ ] **[P1-03][C1] Tính lại bằng tay 15 dòng sổ số liệu rút ngẫu nhiên** (Phụ lục 2, phần A)
      Ở đâu: Phụ lục 2
      Vì sao cần người: như P0-13. Riêng dòng R11 (`review_v2_report-1309`, cận dưới CI = 0,003): khi máy chạy lại bằng bootstrap độc lập, cận này ra −0,001. Kết luận "CI không chứa 0" ở dòng này **nhạy với cách bootstrap**, nên cần người đọc kỹ.
      Cách kiểm: chạy lệnh của từng dòng, ghi "khớp / lệch".
      Ai: chủ nhiệm | Thời gian: 45 phút | Chặn: báo cáo

- [ ] **[P1-04][D1] Duyệt các mục D-log chưa có người duyệt**
      Ở đâu: `reports/deviations.md`
      Vì sao cần người: chỉ D1–D4 ghi "duyệt 03/12/2026", D22 "Đã duyệt (v1.0.1)", D35 "Nhóm đã xác nhận". **Không mục nào ghi tên người duyệt.**
        - "Chờ duyệt": D5, D6, D7 (chờ chọn; đã có lần nối 2), D8, D9, D11, D15, D17, D19, D20, D21, D23, D24, D25, D26, D27, D28, D29, D39.
        - "Chờ nhóm xác nhận nguồn": D30 (đã được D35 thay; nên ghi "đã thay").
        - "Ghi để biết", không có người duyệt: D12, D16, D31, D32, D33, D34, D36, D37, D42, D47.
        - "Đã sửa, ghi để biết": D38, D40.
        - "Theo chỉ đạo / quyết định của người duyệt / người dùng", có ngày nhưng không có tên: D10, D13, D14, D18, D41, D43, D44, D45, D46, D48, D49.
        - Cột cuối là **biện pháp, không phải trạng thái duyệt**: D50, D51, D52.
      Cách kiểm: với mỗi mục ghi "duyệt / không duyệt, người, ngày". Nên làm thành một bảng duyệt riêng, không sửa bảng gốc.
      Ai: người hướng dẫn | Thời gian: 60 phút | Chặn: báo cáo

- [ ] **[P1-05][D2] Xác nhận thứ tự đăng ký trước ở những chỗ git không chứng minh được**
      Ở đâu: lịch sử git; output gitignore (chỉ có mtime làm bằng chứng)
      Vì sao cần người: máy xác nhận bằng git được những thứ tự sau.
        - `docs/eval_preregistration.md`: `2a09cb9` và `9cb13f7` (11/11) có trước khi nhập nhãn tay (`a8851b5`, 02/12). Sửa đổi 2 `3d61db8` (02/12 23:28) có trước dự đoán khóa `22999e2` (03/12 00:20).
        - Sửa đổi 3 `4b8845a` (03/12 01:24) viết **sau** kết quả và tự ghi là viết sau.
        - `configs/3d_prereg.yaml`: `16c0889` và `2aeba4f` có trước lần nối 1; v1.2 `4f5d655`/`fa700de` có trước báo cáo lần nối 2 `0e1c0a6`; v1.3 `c3ba5ce` có trước `9b50d08`; v1.5 `3b4d8c7` (16:08) có trước bảng run4 `8c5eeeb` (16:11), còn chẩn đoán `d9dfbf2` (16:01) có trước v1.5 **theo thiết kế** (D39).
        - `configs/3d2_prereg.yaml` `0f0a8e9` (19:28) có trước báo cáo `53db412` (19:34).
        - `configs/shap_plan.yaml` `bd76b9d` (11:07) có trước SHAP run1 (mtime 11:09).
        - `configs/llm_eval_prereg.yaml` `88bde85` (13:30) có trước lần gọi cache đầu tiên (06:37 UTC = 13:37 giờ máy) và trước mtime cache sớm nhất (13:38).

        **Chưa xác nhận tự động được:**
        - (a) Sửa đổi 1 của `shap_plan.yaml` (`4d6a98e`, 04/12 15:21) ghi "before analyze", nhưng file SHAP run2 đã có từ 15:08 (mtime), và commit analyze là 15:22. Cần người xác nhận không ai xem kết quả analyze trước 15:21.
        - (b) `docs/team_expectations.md` (`6e258d6`, 06/11 17:05) ra **sau** các run C4/C5 của 3.5a (06/11 16:47–16:48, theo CLAUDE.md). Cần xác nhận kết quả theo đội chưa được xem trước 17:05.
        - (c) Mọi thời điểm dựa trên mtime của output gitignore chỉ là bằng chứng yếu, vì chép file làm đổi mtime.
      Cách kiểm: hỏi người chạy, xem log terminal hoặc `outputs/*/log.txt` nếu có; ghi kết luận.
      Ai: người hướng dẫn | Thời gian: 20 phút | Chặn: báo cáo

- [ ] **[P1-06][D3] Duyệt các quyết định Claude Code tự chọn** (Phụ lục 3)
      Ở đâu: Phụ lục 3
      Vì sao cần người: các quyết định này ảnh hưởng tới nội dung hiển thị hoặc cách diễn giải, mà chưa thấy người duyệt ghi lại.
      Cách kiểm: mỗi dòng ghi "giữ / đổi".
      Ai: chủ nhiệm | Thời gian: 30 phút | Chặn: demo, báo cáo

- [ ] **[P1-07][D4] Xử lý các chỗ còn treo (TODO, chưa rõ, cần xác nhận)**
      Ở đâu:
        - `docs/followups.md:17` ("Nguyên nhân chưa rõ, đã hỏi nhóm": `0021500494_0172`, xem P1-12);
        - `docs/stage12_rerun_report.md:243` ("`NBA-Player-Movements/` ở thư mục cha rỗng, chưa rõ mục đích");
        - `docs/stage3_progress.md:53` (tên nhánh `master`/`main` "cần xác minh lại");
        - `docs/tong_hop_ket_qua_results.md:42` ("Cần kiểm lại hai mốc này trong sổ": chance 0,200, nhãn xáo 0,177);
        - 10 mục `TODO(STAGE2)` trong `configs/` (`data.yaml:2,27,28`, `features.yaml:2,5,36`, `model_lstm.yaml:2`, `model_cnnlstm.yaml:2`, `model_xgboost.yaml:2`, `train.yaml:2`).

        README nhánh `main`: không có TODO, nhưng có "Điều khoản dữ liệu chưa rõ (việc treo)", xem P0-14. Không tìm thấy `FIXME`, `TBD`, `[ĐIỀN]`, `???` trong `docs/`, `reports/`, `configs/` hay README.
      Vì sao cần người: mỗi chỗ cần một quyết định (đóng, giữ, ghi vào Hạn chế).
      Cách kiểm: ghi quyết định cạnh từng mục.
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: báo cáo

- [ ] **[P1-08][D5] Biết rõ những phép kiểm không chạy được trên bản clone mới**
      Ở đâu: 19 chỗ `skip`/`skipif` trong `tests/` (không có `xfail`):
        - `test_blind_v2_scripts.py:111`
        - `test_dashboard_bundle.py:24,35`
        - `test_dashboard_pages.py:32` (cả file)
        - `test_dashboard_ui.py:87`
        - `test_declared_files.py:30`
        - `test_excluded_ids.py:38,48,81`
        - `test_llm.py:165,303,360,631,982,1033,1318,1379`
        - `test_llm_eval_pack.py:112`
        - `test_semantic_check.py:78`
        - `test_stage2_labels.py:94,112`
        - `test_stage4_config.py:67`

        Lý do chung: "locked inputs not on this machine", "bundle is gitignored". Manifest bundle khai báo 47 file input; **15 file local-only**: `blind_key_v1.csv`, `possessions_index.csv`, `possessions_unlabeled.pkl`, `weak_labels.csv`, `joined_predictions_labels.parquet`, `tactic_oof.parquet`, và 9 file của `outputs/shap/run2/`.
      Vì sao cần người: trên bản clone mới, pytest "đạt" nhưng các test này không chạy. Người nghiệm thu cần biết điều đó.
      Cách kiểm: quyết định có ghi câu này vào README hay báo cáo không; trên máy chính, chạy `pytest -rs` để thấy danh sách skip thật (máy không chạy lại pytest trong lần rà này).
      Ai: chủ nhiệm | Thời gian: 10 phút | Chặn: báo cáo

- [ ] **[P1-09][D6] README: việc tái lập dài không chạy và các đoạn đã cũ**
      Ở đâu: `README.md:240-320`; `bash scripts/reproduce.sh list`
      Vì sao cần người: `reproduce.sh fast` chỉ tính lại từ intermediate đã khóa. README đã ghi các target MANUAL (> 10 phút, hoặc đọc nhãn tay). **Chưa ghi:**
        - SHAP compute (`scripts/shap_m4.py compute`, người chạy, > 10 phút);
        - lần nối 3 và lần nối 4 (`join_pbp_3d0_v3.py`, `join_pbp_3d0_v4.py`);
        - chẩn đoán `diag_join4_3d0.py`.

        Đoạn đã cũ:
        - README ghi repo "nhánh `smartcoach-model`", rằng nhánh `main` là "notebook giai đoạn 1, không liên quan" (nay `main` là mục lục), và lệnh clone tag `v1.2-results` (không phải `stage4-dashboard`);
        - đoạn "Không công khai trước khi có kappa" chỉ nhắc `reports/3.5b-0/tables.md`, thiếu `reports/3.5b-B0/a6_coverage.md` (D52).
      Cách kiểm: quyết định thêm một bảng "không có target tái lập" và sửa các đoạn cũ (việc sửa làm sau, không làm ở đây).
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: báo cáo

- [ ] **[P1-10][E1] Ghi ai là người gán A, ai là B**
      Ở đâu: repo không ghi. Chỉ có `docs/stage3_progress.md:13` ghi người giữ repo. `docs/limitations.md:7` chỉ ghi "A gán dòng 1–150, B gán dòng 151–300".
      Vì sao cần người: bản thảo ghi hai tên người gán nhưng không ghi ai là A. Mọi bảng E-annA và E-annB phụ thuộc điều này.
      Cách kiểm: nhóm ghi ánh xạ A/B → người **ngoài repo** (thông tin cá nhân), rồi sửa bản thảo cho khớp.
      Ai: A + B (sau khi nộp phiếu chấm) | Thời gian: 5 phút | Chặn: báo cáo

- [ ] **[P1-11][E3] Đưa phân tích độ nhạy 56 pha của D52 vào kế hoạch đã đăng ký**
      Ở đâu: D52 (`reports/deviations.md:125`); `scripts/blind_agreement.py` không có xử lý 4 pha lộ; `data/annotations/blind_key/exposed_D52.csv` (local)
      Vì sao cần người: kế hoạch "kappa trên 60 pha và trên 56 pha" mới chỉ nằm trong D-log, chưa có trong file đăng ký trước hay trong code. Cần quyết định trước khi có nhãn gói mù.
      Cách kiểm: người hướng dẫn quyết định có viết Sửa đổi 4 của `docs/eval_preregistration.md` (commit **trước** khi nhận phiếu gói mù) hay không.
      Ai: người hướng dẫn | Thời gian: 10 phút | Chặn: kappa

- [ ] **[P1-12][E2] Xác nhận nguyên nhân possession `0021500494_0172` bị rơi khỏi gói `stage3_input`**
      Ở đâu: đã giải thích ở `reports/3d-0_report.md:229-245`: nguyên nhân "có khả năng cao nhất, chưa xác nhận vì không có code của nhóm" là pha `unclear` duy nhất của nửa B, trong khi `unclear_possessions.csv` chỉ lấy 32 pha của nửa A. `docs/followups.md:17` vẫn ghi "chưa rõ, đã hỏi nhóm".
      Vì sao cần người: chỉ người viết code tạo gói `stage3_input` xác nhận được.
      Cách kiểm: người lập gói xác nhận hoặc bác bỏ; cập nhật `followups.md` sau.
      Ai: A hoặc B (sau khi nộp phiếu chấm) | Thời gian: 10 phút | Chặn: không (ghi chú)

- [ ] **[P1-13][G1] Xem từng ảnh dashboard và hình bài báo**
      Ở đâu:
        - `outputs/dashboard_screens/after_ui/`: `home_1440.png`, `home_420.png`, `possession_1440.png`, `possession_420.png`, `boi_canh_1440.png`, `boi_canh_420.png`, `mo_hinh_1440.png`, `mo_hinh_420.png`;
        - `paper/figures/`: `confusion_best.png`, `shap_beeswarm_global.png`, `shap_dependence_top3.png`, `shap_importance_global.png`, `shap_waterfall_correct.png`, `shap_waterfall_wrong.png`;
        - `docs/figures/stage34b_direction_check.png`.
      Vì sao cần người: máy không đánh giá được độ đọc được khi chiếu và độ phân biệt màu. Những điểm đã biết:
        - Màu `defense` so với `player` chỉ tương phản khoảng 1,3:1, nên người phòng thủ đã đổi sang vòng rỗng.
        - Hình `paper/figures` dùng **nhãn tiếng Anh** (commit `2519a44`) nhưng hiện trên trang Mô hình tiếng Việt, nền trắng trên theme tối.
        - Dashboard để tên lớp bằng tiếng Anh ("pick-and-roll", "motion offense"…) và các thuật ngữ "macro-F1", "SHAP", "CI Holm", "OOF", "M4 B0".
      Cách kiểm: mở từng ảnh ở 100% và trên máy chiếu; ghi "đọc được / không", "màu phân biệt / không", "chú thích khớp / không", "chữ Anh chấp nhận / cần dịch". Có thể thử bằng bộ lọc mô phỏng mù màu.
      Ai: chủ nhiệm | Thời gian: 30 phút | Chặn: demo, báo cáo

- [ ] **[P1-14][B1] So định nghĩa nhãn người với luật weak**
      Ở đâu: `data/annotations/blind_pack_v1/HUONG_DAN.md` (local), `docs/label_definitions.md`, `configs/labeling.yaml`
      Vì sao cần người: định nghĩa cho người gán chấp nhận cả **pop** cho pick-and-roll, còn luật weak đặt `allow_pop: false`. Quy ước "phòng thủ đã về đủ thì không phải fast break" không có trong luật weak (luật chỉ xét thời điểm qua giữa sân và số người tấn công vượt lên). Đây là nguồn lệch đã biết giữa M3 và nhãn người. Người hiểu bóng rổ nên xác nhận cách mô tả trong báo cáo.
      Cách kiểm: đọc hai định nghĩa cạnh nhau, ghi các điểm khác.
      Ai: người hiểu bóng rổ | Thời gian: 10 phút | Chặn: báo cáo

- [ ] **[P1-15][F2] Giấy phép model, mã bên thứ ba và thư viện**
      Ở đâu: `configs/llm.yaml` (`qwen3:8b`, digest `500a1f06…`); `app/static/fonts/OFL.txt`; `../NBA-Player-Movements-master/` (bản chép không có file LICENSE, theo README nhánh `main`); `requirements-lock.txt`
      Vì sao cần người: máy không gọi mạng, nên không xác minh được giấy phép của `qwen3:8b`. Metadata trong venv cho thấy các gói có giấy phép khác MIT/BSD/Apache:
        - `certifi` 2026.7.22: MPL-2.0;
        - `py7zr` 1.1.4, `pybcj` 1.0.8, `pyppmd` 1.3.1, `inflate64` 1.0.4, `multivolumefile` 0.2.3: LGPL-2.1+ (dùng để giải nén `.7z`);
        - `llvmlite` 0.50.0: metadata trống, cần tra tay.

        Font Barlow: SIL OFL 1.1, có `OFL.txt` đi kèm.
      Cách kiểm: tra giấy phép `qwen3:8b` trên trang Ollama hoặc Qwen; xác nhận LGPL và MPL không cản việc phát gói demo (gói không chứa venv, nhưng ghi lại); quyết định ghi công `NBA-Player-Movements` thế nào.
      Ai: người hướng dẫn | Thời gian: 30 phút | Chặn: công bố

## P2: trước khi nộp bài báo hoặc công khai repo

- [ ] **[P2-01][C3] Đối chiếu tay bản thảo với sổ số liệu**
      Ở đâu: bản thảo **không có trong repo** (không có `paper/*.docx`, `.tex`, `.bib`; `paper/` chỉ có bảng và hình)
      Vì sao cần người: người kiểm phải đối chiếu tay bản docx với sổ số liệu.
      Cách kiểm: với mọi số trong Abstract, bảng 2–9 và Kết luận, tìm cột `printed` trong `reports/numbers_registry.csv`. Số nào không có thì ghi lại, kèm nguồn đề xuất.
      Ai: chủ nhiệm | Thời gian: 120 phút | Chặn: nộp bài

- [ ] **[P2-02][H] Kiểm tài liệu tham khảo**
      Ở đâu: bản thảo (repo không có danh mục tham khảo, không có DOI nào)
      Vì sao cần người: máy không xác minh được tài liệu có thật và có nói đúng điều được trích hay không.
      Cách kiểm: mở từng DOI; ưu tiên tài liệu đỡ một khẳng định cụ thể (Rahimian 2025, Hauri & Vucetic 2023, Wang 2024); ghi "có thật / nói đúng điều được trích".
      Ai: người hướng dẫn | Thời gian: 90 phút | Chặn: nộp bài

- [ ] **[P2-03][F4] Thông tin cá nhân trong repo và lịch sử**
      Ở đâu:
        - `docs/stage3_progress.md:13` (họ tên đầy đủ người giữ repo);
        - email tác giả của **166/166 commit** trong lịch sử git (`git log --format='%ae'`);
        - `pyproject.toml:24` (tên kèm email `@example.com`, có vẻ là giữ chỗ);
        - tên người dùng GitHub trong URL của README hai nhánh.

        Không tìm thấy số điện thoại.
      Vì sao cần người: nhóm quyết định giữ hay bỏ trước khi công khai.
      Cách kiểm: quyết định cho từng chỗ. Nếu công khai thì tạo repo mới từ snapshot sạch, như D52 đã ghi.
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: công bố

- [ ] **[P2-04][D52] `export-ignore` thiếu file thứ hai**
      Ở đâu: `.gitattributes` chỉ có `reports/3.5b-0/tables.md export-ignore`; thiếu `reports/3.5b-B0/a6_coverage.md` (cũng chứa nhãn người theo D52)
      Vì sao cần người: quyết định cách đóng gói khi phát mã nguồn.
      Cách kiểm: quyết định thêm dòng hay thay cả hai file bằng bản tổng hợp.
      Ai: chủ nhiệm | Thời gian: 10 phút | Chặn: công bố

- [ ] **[P2-05][D] File kết quả `check_numbers` đã commit là bản cũ**
      Ở đâu: `reports/check_numbers_result.json` (commit `05b8714`, 03/12) ghi `registry_rows: 1234`, trong khi sổ hiện có 1808 dòng
      Vì sao cần người: người đọc file có thể tưởng đó là kết quả mới nhất.
      Cách kiểm: quyết định cập nhật file khi chốt, hoặc ghi chú rằng file chỉ là ảnh chụp ở v1.0.
      Ai: chủ nhiệm | Thời gian: 5 phút | Chặn: không

- [ ] **[P2-06][D4] 10 mục `TODO(STAGE2)` trong `configs/`**
      Ở đâu: xem P1-07
      Vì sao cần người: trước khi công khai, cần quyết định đóng (ghi giá trị đã dùng) hay giữ.
      Cách kiểm: ghi quyết định.
      Ai: chủ nhiệm | Thời gian: 15 phút | Chặn: công bố

- [ ] **[P2-07][G1] Ảnh "trước" không cùng theme**
      Ở đâu: `outputs/dashboard_screens/before_ui/` (3 trang theme tối, `boi_canh.png` theme sáng, theo `reports/4b_ui_changes.md:22`)
      Vì sao cần người: nếu đưa ảnh trước/sau vào báo cáo thì so sánh không công bằng.
      Cách kiểm: quyết định có dùng ảnh "trước" không.
      Ai: chủ nhiệm | Thời gian: 5 phút | Chặn: không

- [ ] **[P2-08][F3] Đồng ý cho công bố dữ liệu nhãn và điểm chấm cùng bài báo**
      Ở đâu: ngoài repo
      Vì sao cần người: phạm vi phiếu đồng ý ở P0-15 có thể không bao gồm việc công bố.
      Cách kiểm: xác nhận phạm vi; nếu thiếu thì xin bổ sung trước khi nộp.
      Ai: chủ nhiệm | Thời gian: 10 phút | Chặn: nộp bài

---

## Phụ lục 1: câu LLM cần đọc nghĩa (chỉ các mục KHÔNG thuộc mẫu chấm)

Nguồn: `outputs/llm/cache/` (43 mục). Đã bỏ 30 pha thuộc `human_rating.sample`. Còn 13 mục: 1 tổng quan, 2 ô bối cảnh, 10 pha. Năm pha đánh dấu (tuning) là 5 pha đã dùng để chỉnh prompt (`items.tuning_items`). Mọi câu pha bóng gồm (a) câu đầu và (c) câu "Lưu ý" do code viết, cộng (b) phần đặc trưng do AI viết.

Câu hỏi chung cho mọi mục: **câu có đổi dấu, đổi lớp, nói "đạt" sai, hay nói quá so với facts không?**

Facts viết tắt: mỗi đặc trưng ghi theo dạng "tên: mức, giá trị, SHAP". "Luật bỏ trống" nghĩa là `weak_rule_empty = true`.

### O1. Tổng quan (Home), `33679aa27e53…`
- **Facts:** 3 thông điệp của Home (M4 − M3 = +0,159 trên nhãn người; trên các pha luật có quyết định +0,028; Spearman 0,58, bỏ M1 còn 0,34; all21 − noncircular7 = 0,193 trên test weak và +0,126 trên nhãn người), 6 ý Hạn chế, các số R3–R6.
- **Câu:** "Ba thông điệp chính là: model phân loại chiến thuật tốt hơn luật weak trên nhãn người, lợi thế nằm ở các pha luật bỏ trống, và thứ hạng trên test weak không phản ánh đúng khả năng. Hạn chế quan trọng nhất là dashboard không đánh giá chiến thuật nào tốt hơn do không có tỉ số hay play-by-play nối được."
- **Hỏi người đọc:** thông điệp thứ ba (circularity) bị bỏ, có chấp nhận không? "Tốt hơn" không kèm "tạm thời, chưa có kappa" có nói quá không? AI tự chọn ý "Hạn chế quan trọng nhất"; có đúng là quan trọng nhất không?

### C1, C2. Ô bối cảnh (không hiển thị, D48)

| Mã | Facts | Câu AI | Chỗ sai đã biết |
|---|---|---|---|
| C1 `b1b97473aaf9…` | C1: còn dưới 2 phút (n 1772) so với còn trên 6 phút (n 6237). Đạt: isolation +4,85 [2,30; 7,38], motion offense −7,68 [−11,26; −4,16]. Không đủ bằng chứng: fast break +1,80, pick-and-roll +1,04 | "Trong bối cảnh này, hai nhóm được so sánh là "còn trên 6 phút" và "còn dưới 2 phút". Lớp "motion offense" đạt quy tắc kết luận với hiệu +7,68 (CI Holm: −11,26 đến −4,16). Lớp "isolation" cũng đạt với hiệu +4,85 (CI Holm: 2,30 đến 7,38). Hai lớp còn lại không đủ bằng chứng." | dấu motion sai (+ thay −); đảo thứ tự nhóm so sánh / tham chiếu |
| C2 `a6eb6a5c43b0…` | C2: hiệp 4 hoặc hiệp phụ (n 2944) so với hiệp 1 (n 3027). Không lớp nào đạt; fast break −2,69 [−4,83; −0,64], CI không chứa 0 nhưng kiểm tra dấu với nhãn weak thất bại | "Trong hiệp 1, model phân loại là fast break ở mức thấp (-2,69 %) với CI Holm (-4,83 đến -0,64), đạt quy tắc kết luận. Các lớp còn lại không đủ bằng chứng." | nói "đạt" sai; "Trong hiệp 1" sai khung so sánh; gắn "%" vào hiệu |

### P1–P10. Câu pha bóng

| # | Khóa cache | Pha | Lớp (xác suất), luật | 5 đặc trưng có \|SHAP\| lớn nhất | Câu hiển thị | Hỏi người đọc |
|---|---|---|---|---|---|---|
| P1 | `0b3bb5ea4c95…` | `0021500494_0109` | fast break (0,83); luật bỏ trống | Tốc độ bóng trung bình: cao, 18,3 ft/s, +1,50; Tốc độ lớn nhất của người gần bóng: cao, 22,0, +1,14; Tốc độ trung bình của người gần bóng: cao, 15,3, +1,06; Quãng dịch chuyển dọc sân của bóng: trung bình, 70 ft, +0,79; Độ dao động tốc độ bóng: thấp, 5,3, −0,45 | Pha này được model phân loại là fast break, với xác suất 0,83. Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Tốc độ bóng trung bình ở mức cao (18,3 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,50). Tốc độ lớn nhất của người gần bóng ở mức cao (22,0 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,14). Tốc độ trung bình của người gần bóng ở mức cao (15,3 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,06). | Ba câu lặp cùng cấu trúc: có dễ đọc không? |
| P2 | `17e2eb114ec4…` | `0021500491_0145` (tuning) | motion offense (0,49); luật có nhãn | Số lần đổi người gần bóng: cao, 6 lần, +1,68; Quãng đường bóng đi: cao, 254 ft, +0,43; Độ dao động tốc độ bóng: cao, 10,6, +0,28; Quãng dịch chuyển dọc sân: trung bình, 71, +0,13; Độ dàn trải đội hình tấn công (lớn nhất): cao, 23,8 ft, −0,08 | Pha này được model phân loại là motion offense, với xác suất 0,49. Số lần đổi người gần bóng ở mức cao (6 lần) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,68). Quãng đường bóng đi ở mức cao (254 ft) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,43). Độ dao động tốc độ bóng ở mức cao (10,6 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,28). | Xác suất 0,49: câu có làm người đọc tưởng model chắc chắn không? |
| P3 | `35ccb54484f5…` | `0021500492_0253` (tuning) | ambiguous (0,45); luật bỏ trống | Quãng đường bóng đi: thấp, 101 ft, +0,37; Số lần đổi người gần bóng: thấp, 2, +0,30; Khoảng cách tới hậu vệ gần nhất (trung bình): cao, 12,0 ft, +0,19; Độ dao động tốc độ bóng: thấp, 6,3, +0,09; Quãng dịch chuyển dọc sân: thấp, 61, −0,07 | Pha này được model phân loại là ambiguous (không xác định), với xác suất 0,45. Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Quãng đường bóng đi ở mức thấp (101 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,37). Số lần đổi người gần bóng ở mức thấp (2 lần) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,30). | "Chọn lớp này" với lớp ambiguous có làm HLV khó hiểu không? |
| P4 | `4394bd97dc11…` | `0021500544_0132` | isolation (0,51); luật bỏ trống; cảnh báo lớp | Quãng dịch chuyển dọc sân: thấp, 38 ft, +1,08; Tốc độ bóng trung bình: thấp, 8,7, +1,02; Số lần đổi người gần bóng: thấp, 2, +0,75; Tốc độ trung bình của người gần bóng: thấp, 5,5, +0,64; Quãng đường bóng đi: thấp, 56, +0,35 | Pha này được model phân loại là isolation, với xác suất 0,51. Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Quãng dịch chuyển dọc sân của bóng ở mức thấp (38 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,08). Tốc độ bóng trung bình ở mức thấp (8,7 ft/s) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,02). Lưu ý: Isolation là lớp yếu nhất trên nhãn người. | Các đặc trưng này có nói gì về "một người tự đấu" không, hay chỉ là "pha chậm"? |
| P5 | `6b7edf98e9cc…` | `0021500504_0029` (tuning) | pick-and-roll (0,61); luật có nhãn; cảnh báo lớp | Khoảng cách gần nhất giữa hai cầu thủ tấn công (nhỏ nhất): trung bình, 2,3 ft, +0,61; Quãng đường bóng đi: cao, 177, +0,48; Tốc độ trung bình của người gần bóng: trung bình, 8,1, +0,17; Độ dao động khoảng cách tới hậu vệ: cao, 6,9, +0,15; Độ dao động tốc độ bóng: thấp, 6,6, +0,13 | Pha này được model phân loại là pick-and-roll, với xác suất 0,61. Khoảng cách gần nhất giữa hai cầu thủ tấn công (nhỏ nhất) ở mức trung bình (2,3 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,61). Quãng đường bóng đi ở mức cao (177 ft) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,48). Lưu ý: Precision lớp pick-and-roll của M4 trên nhãn người thấp (0,383): nhiều pha motion offense bị phân loại thành pick-and-roll. | "Precision" để nguyên tiếng Anh: HLV có hiểu không? |
| P6 | `7581d9579567…` | `0021500002_0086` | fast break (0,38); luật có nhãn | Quãng dịch chuyển dọc sân: **thấp**, 59 ft, +0,90; Độ dao động tốc độ người gần bóng: cao, 6,1, +0,56; Quãng đường bóng đi: thấp, 84, +0,49; Tốc độ lớn nhất của người gần bóng: cao, 17,9, +0,42; Tốc độ bóng trung bình: cao, 14,6, +0,40 | Pha này được model phân loại là fast break, với xác suất 0,38. Quãng dịch chuyển dọc sân của bóng ở mức thấp (59 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,90). Độ dao động tốc độ người gần bóng ở mức cao (6,1 ft/s) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,56). | "Dịch chuyển dọc sân **thấp** làm tăng fast break" đúng với facts nhưng ngược trực giác: người xem có hiểu sai không? Xác suất 0,38 thấp |
| P7 | `aed23874743c…` | `0021500028_0135` | motion offense (0,88); luật có nhãn | Số lần đổi người gần bóng: cao, 7, +1,79; Quãng đường bóng đi: cao, 186, +0,42; Tốc độ trung bình của người gần bóng: thấp, 5,8, +0,33; Độ dao động tốc độ bóng: cao, 13,2, +0,25; Quãng dịch chuyển dọc sân: trung bình, 73, +0,19 | Pha này được model phân loại là motion offense, với xác suất 0,88. Số lần đổi người gần bóng ở mức cao (7 lần) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,79). Quãng đường bóng đi ở mức cao (186 ft) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,42). | Có cần nói "đổi người gần bóng" gần với số đường chuyền không? |
| P8 | `cd74103feff2…` | `0021500491_0195` (tuning) | fast break (0,69); luật bỏ trống | Tốc độ bóng trung bình: cao, 16,1, +1,18; Tốc độ trung bình của người gần bóng: cao, 12,0, +0,75; Tốc độ lớn nhất của người gần bóng: cao, 18,3, +0,57; Độ dao động diện tích đội hình tấn công: thấp, 104 ft², +0,51; Khoảng cách tới hậu vệ gần nhất (trung bình): cao, 9,9, +0,28 | Pha này được model phân loại là fast break, với xác suất 0,69. Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Tốc độ bóng trung bình ở mức cao (16,1 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,18). Tốc độ trung bình của người gần bóng ở mức cao (12,0 ft/s) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,75). | Như P1 |
| P9 | `d1b4a7940e6c…` | `0021500498_0169` (tuning) | isolation (0,68); luật bỏ trống; cảnh báo lớp | Tốc độ bóng trung bình: thấp, 7,7, +1,28; Tốc độ trung bình của người gần bóng: thấp, 3,3, +1,01; Quãng dịch chuyển dọc sân: thấp, 38, +0,89; Số lần đổi người gần bóng: thấp, 2, +0,69; Độ dao động tốc độ người gần bóng: thấp, 2,5, +0,34 | Pha này được model phân loại là isolation, với xác suất 0,68. Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model. Tốc độ bóng trung bình ở mức thấp (7,7 ft/s) làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,28). Tốc độ trung bình của người gần bóng ở mức thấp (3,3 ft/s) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +1,01). Lưu ý: Isolation là lớp yếu nhất trên nhãn người. | Như P4 |
| P10 | `d757a7af83fd…` | `0021500490_0054` | pick-and-roll (0,42); luật có nhãn; cảnh báo lớp | Khoảng cách gần nhất giữa hai cầu thủ tấn công (nhỏ nhất): trung bình, 3,3, +0,36; Độ dao động khoảng cách cặp tấn công gần nhất: cao, 4,8, +0,29; Độ dao động khoảng cách tới hậu vệ: thấp, 3,1, −0,24; Khoảng cách tới hậu vệ gần nhất (trung bình): thấp, 6,1, +0,19; Độ dao động tốc độ bóng: cao, 8,9, −0,17 | Pha này được model phân loại là pick-and-roll, với xác suất 0,42. Khoảng cách gần nhất giữa hai cầu thủ tấn công (nhỏ nhất) ở mức trung bình (3,3 ft) làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,36). Độ dao động khoảng cách cặp tấn công gần nhất ở mức cao (4,8 ft) cũng làm tăng khả năng model chọn lớp này (đóng góp SHAP +0,29). Lưu ý: Precision lớp pick-and-roll của M4 trên nhãn người thấp (0,383): nhiều pha motion offense bị phân loại thành pick-and-roll. | "Khoảng cách … ở mức **trung bình** (3,3 ft)" là mức so với tập test weak: người xem có hiểu "trung bình" theo nghĩa đó không? |

Máy đã so sơ bộ trong lần rà này: ở cả 10 câu pha bóng, dấu, mức, giá trị và SHAP được nhắc đều khớp facts; không câu nào nhắc đặc trưng có SHAP âm. Phần còn lại là việc của người đọc.

---

## Phụ lục 2: 15 dòng sổ số liệu cần tính lại bằng tay

**Quy tắc rút mẫu.** Sắp các dòng theo `sha256(id + "human-check-v1")` tăng dần (hex). Lấy 10 dòng đầu trong nhóm `dashboard_numbers-*` (29 dòng, là số trên dashboard). Bản thảo không có trong repo, nên ưu tiên số trên dashboard. Lấy thêm 5 dòng đầu trong nhóm bảng bài báo và báo cáo kết quả: `table_human_eval`, `table_3d2_context_usage`, `table_35c_exploratory`, `shap_report`, `3d-0_join4_report`, `review_v2_report`, `table_3d0_join4_selection`.

**Môi trường.** Mọi lệnh chạy ở gốc `smartcoach-model`, sau khi chạy `source .venv/Scripts/activate` và `export PYTHONIOENCODING=utf-8`. Lệnh đọc `outputs/3.5b/private/joined_predictions_labels.parquet`, tức file có nhãn người (local). Lệnh **chỉ in số tổng hợp**, không in nhãn từng pha. Chỉ chủ nhiệm chạy.

### A. 15 dòng

| # | id | Giá trị | File nguồn | Locator | Ý nghĩa | Lệnh tính lại |
|---|---|---|---|---|---|---|
| R1 | `dashboard_numbers-1709` | 119 | `reports/3.5c/run1/1a_paired.csv` | row=2; col=n | số pha E-main mà M3 có quyết định | Khối 1, dòng `R1` |
| R2 | `dashboard_numbers-1703` | 0,014 | `reports/3.5b/metrics/summary.csv` | row=21; col=macro_f1_sd | độ lệch chuẩn qua 3 seed của macro-F1 M4 trên E-main | Khối 1, dòng `K1` |
| R3 | `dashboard_numbers-1721` | 0,34 | `reports/3.5c/run1/info.json` | spearman_1c.without_M1.spearman | Spearman weak test với E-main, bỏ M1 | Khối 1, dòng `K2/R3` (cột E-main tính lại từ dự đoán) |
| R4 | `dashboard_numbers-1722` | −0,28 | như trên | …ci_lo | cận dưới CI | Khối 3 (gần đúng ±0,03) |
| R5 | `dashboard_numbers-1719` | 66,7% | `reports/shap/3c_shares.csv` | row=0; col=equal_split_share | 14/21 | Khối 1, dòng `R5` |
| R6 | `dashboard_numbers-1707` | 98 | `reports/3.5b/metrics/metrics.csv` | row=39; col=n_pred_outside | số pha E-main M3 trả ambiguous | Khối 1, dòng `R6` |
| R7 | `dashboard_numbers-1728` | −11,26 | `reports/3d2/comparisons.csv` | row=2; col=holm_ci_lo | cận dưới CI Holm, C1 motion offense | Khối 4 (script gốc) |
| R8 | `dashboard_numbers-1716` | 0,043 | `reports/3.5b/metrics/paired.csv` | row=15; col=ci_lo | cận dưới CI của M4 − M5 trên E-main | Khối 2, dòng `K3 CI` (gần đúng) |
| R9 | `dashboard_numbers-1713` | 0,530 | `reports/3.5c/run1/1a_summary.csv` | row=9; col=macro_f1_forced_mean | macro-F1 của M4 ép chọn 4 lớp | Khối 1, dòng `R9` |
| R10 | `dashboard_numbers-1715` | +0,126 | `reports/3.5b/metrics/paired.csv` | row=15; col=diff | M4 − M5 trên E-main | Khối 1, dòng `K3` |
| R11 | `review_v2_report-1309` | 0,003 | `reports/review_v2/metrics/paired.csv` | row=1; col=ci_lo | cận dưới CI của M4 − M3 trên E-annA, v1 | Khối 2, dòng `R11`. **Máy chạy lại ra −0,001: cận nhạy với cách bootstrap** |
| R12 | `table_3d2_context_usage-0055` | 10,7 | `reports/3d2/usage_by_dimension.csv` | row=27; col=ci_a_lo | cận dưới CI tỉ lệ fast break ép chọn, ô còn trên 6 phút | Khối 4 |
| R13 | `table_35c_exploratory-1142` | 2 | `reports/3.5c/run1/1c_points.csv` | row=15; col=rank_emain | hạng E-main của xgboost circular14 seed 42 | Khối 1, dòng `R13` |
| R14 | `table_35c_exploratory-1097` | 0.106 | `reports/3.5c/run1/1b_gaps.csv` | row=2; col=ci_lo | cận dưới CI của M4 − M5 trên E-annA | Khối 2, dòng `R14` (gần đúng) |
| R15 | `shap_report-1427` | 2,7% | `reports/shap/3a_global.csv` | row=15; col=gain_share_mean | tỉ phần gain của `offense_hull_area_max` | Khối 1, dòng `R15` (đọc `model.pkl` đã khóa) |

### B. Số chủ chốt

| Mã | Số | Lệnh |
|---|---|---|
| K1 | 0,491 ± 0,014; M3 0,331; M4 − M3 +0,159 | Khối 1 |
| K1-CI | [0,070; 0,239] | Khối 2 |
| K2 | 0,34 [−0,28; 0,67] | Khối 1 + Khối 3 |
| K3 | 0,126 [0,043; 0,212] | Khối 1 + Khối 2 |
| K4 | 77,0% | Khối 1 |
| K5 | 92,93% và −13,63 | Khối 1 |
| K6 | +4,85 và −7,68 | Khối 1 (điểm); CI Holm ở Khối 4 |
| K7 | 36/43 (đạt validator ở lần gọi đầu), 4/43 (câu mẫu) | Khối 1, chỉ in số đếm |
| K7 | 2/43 (qua validator nhưng sai nghĩa) | không có lệnh: đọc C1, C2 ở Phụ lục 1 (P1-01) |

**Khối 1** (máy chạy thử: khoảng 4 giây, mọi số khớp):

```bash
python - <<'EOF'
import pandas as pd, numpy as np, yaml, pickle, json, glob
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
T4 = ['pick_and_roll', 'isolation', 'motion_offense', 'fast_break']
J = pd.read_parquet('outputs/3.5b/private/joined_predictions_labels.parquet')
E = J[J['in_E-main']].reset_index(drop=True)
S = lambda m: [f'{m}_s{s}' for s in (42, 43, 44)]
f1 = lambda d, c: f1_score(d.final_label, d[c], labels=T4, average='macro', zero_division=0)
mf = lambda d, cols: np.mean([f1(d, c) for c in cols])
m4 = [f1(E, c) for c in S('M4_xgboost_all21')]
print('K1  0,491 ±0,014 :', round(np.mean(m4), 3), round(np.std(m4, ddof=1), 3), '| R2 0,014')
print('K1  M3 0,331     :', round(f1(E, 'M3_weak_rule'), 3))
print('K1  +0,159       :', round(np.mean(m4) - f1(E, 'M3_weak_rule'), 3))
print('K3  +0,126 (R10) :', round(np.mean(m4) - mf(E, S('M5_xgboost_noncircular7')), 3))
print('R1  119          :', int((E.M3_weak_rule != 'ambiguous').sum()))
print('R6  98           :', int((E.M3_weak_rule == 'ambiguous').sum()))
forced = []
for s in (42, 43, 44):
    p = pd.read_parquet(f'outputs/3.5b/preds/M4_xgboost_all21_s{s}.parquet')
    m = E[['pipe_id', 'final_label']].merge(p, on='pipe_id')
    fp = np.array(T4)[m[[f'prob_{c}' for c in T4]].to_numpy().argmax(1)]
    forced.append(f1_score(m.final_label, fp, labels=T4, average='macro'))
print('R9  0,530        :', round(np.mean(forced), 3))
pts = pd.read_csv('reports/3.5c/run1/1c_points.csv')
pts['em'] = [f1(E, f'{r.model}_s{r.seed}') for r in pts.itertuples()]
print('    (cột emain_macro_f1 của 1c_points, lệch lớn nhất:', float((pts.em - pts.emain_macro_f1).abs().max()), ')')
w = pts[pts.model != 'M1_majority']
print('K2/R3 0,34       :', round(spearmanr(w.weak_test_macro_f1, w.em)[0], 2))
rk = pts.em.rank(ascending=False, method='min')
print('R13 2            :', int(rk[(pts.model == 'X_xgboost_circular14') & (pts.seed == 42)].iloc[0]))
fd = yaml.safe_load(open('configs/feature_dictionary_vi.yaml', encoding='utf-8'))['features']
F = list(fd); C = [k for k, v in fd.items() if v['group'] == 'circular14']
print('R5  66,7%        :', round(100 * len(C) / len(F), 1))
sh = []
for s in (42, 43, 44):
    a = pd.read_parquet(f'outputs/shap/run2/shap_a_s{s}.parquet')[F].abs()
    sh.append(a[C].sum().sum() / a.sum().sum())
print('K4  77,0%        :', round(100 * np.mean(sh), 1))
g = []
for s in (42, 43, 44):
    b = pickle.load(open(f'runs/weak_baselines_35b_B0/runs/C5_xgboost_all21_s{s}/model.pkl', 'rb')).booster
    sc = b.get_score(importance_type='gain'); k = 'offense_hull_area_max' if 'offense_hull_area_max' in sc else f"f{F.index('offense_hull_area_max')}"
    g.append(sc.get(k, 0) / sum(sc.values()))
print('R15 2,7%         :', round(100 * np.mean(g), 1))
R = pd.read_csv('outputs/3d0/run4/runs_joined_v4.csv', usecols=['possession_id', 'drop_reason', 'match', 'efficiency_eligible', 'game_clock_start'])
P = R[R.drop_reason.isna()]
print('K5  92,93%       :', round(100 * (P.match == 'ending').mean(), 2))
O = pd.read_parquet('outputs/3d/tactic_oof.parquet')[['possession_id', 'tactic']]
M = P.merge(O, on='possession_id')
sh2 = M.groupby('efficiency_eligible').tactic.value_counts(normalize=True).unstack() * 100
print('K5  −13,63       :', round((sh2.loc[True] - sh2.loc[False])['isolation'], 2))
x, r = M[M.game_clock_start < 120], M[M.game_clock_start > 360]
d = (x.tactic.value_counts(normalize=True) - r.tactic.value_counts(normalize=True)) * 100
print('K6  +4,85 / −7,68:', round(d['isolation'], 2), round(d['motion_offense'], 2), '| n', len(x), len(r))
n = fp1 = tpl = 0
for f in glob.glob('outputs/llm/cache/*.json'):
    c = json.load(open(f, encoding='utf-8')); n += 1
    fp1 += bool(c['attempts'] and c['attempts'][0].get('validator', {}).get('ok'))
    tpl += c.get('source') != 'LLM'
print('K7  36/43, 4/43  :', f'{fp1}/{n}', f'{tpl}/{n}')
EOF
```

Ghi chú cho Khối 1:
- Spearman của R3 dùng cột `weak_test_macro_f1` đã lưu (đọc từ `test_metrics.json` của run B0). Cột E-main thì tính lại từ dự đoán đã khóa.
- K5 tính lại từ bảng nối đã khóa `outputs/3d0/run4/runs_joined_v4.csv` cộng OOF, không tính lại phép nối. Nối lại mất khoảng 30 giây: `python scripts/join_pbp_3d0_v4.py --out outputs/3d0/<thư mục mới>`, cần cây sạch, và ghi vào `outputs/` (gitignore).

**Khối 2** (CI bootstrap theo trận, độc lập với script gốc, 500 lần lặp; so gần đúng ±0,01; mỗi dòng khoảng 17–20 giây; máy chạy thử 3 dòng R8, R11, R14 mất 51 giây):

```bash
python - <<'EOF'
import pandas as pd, numpy as np, sys
from sklearn.metrics import f1_score
T4 = ['pick_and_roll', 'isolation', 'motion_offense', 'fast_break']
J = pd.read_parquet('outputs/3.5b/private/joined_predictions_labels.parquet')
E = J[J['in_E-main']].reset_index(drop=True); A = E[E.row_order <= 150]
S = lambda m: [f'{m}_s{s}' for s in (42, 43, 44)]
mf = lambda d, cols: np.mean([f1_score(d.final_label, d[c], labels=T4, average='macro', zero_division=0) for c in cols])
def boot(d, X, Y, n=500):
    g = d.game_id.unique(); ix = {k: np.flatnonzero(d.game_id == k) for k in g}; r = np.random.default_rng(1); v = []
    for _ in range(n):
        b = d.iloc[np.concatenate([ix[k] for k in r.choice(g, len(g))])]; v.append(mf(b, X) - mf(b, Y))
    return np.percentile(v, [2.5, 97.5]).round(3)
print('K1-CI [0,070; 0,239]:', boot(E, S('M4_xgboost_all21'), ['M3_weak_rule']))
print('K3 CI [0,043; 0,212]:', boot(E, S('M4_xgboost_all21'), S('M5_xgboost_noncircular7')))
print('R11   [0,003; …]    :', boot(A, S('M4_xgboost_all21'), ['M3_weak_rule']))
print('R14   [0.106; …]    :', boot(A, S('M4_xgboost_all21'), S('M5_xgboost_noncircular7')))
EOF
```

Khối 2 có 4 dòng, tổng khoảng 70 giây. Muốn mỗi lần chạy dưới 1 phút thì xóa bớt dòng `print` và chạy hai lần.

**Khối 3** (CI Spearman, khoảng 4 giây; máy chạy thử ra [−0,26; 0,67], so gần đúng ±0,03):

```bash
python - <<'EOF'
import pandas as pd, numpy as np
from scipy.stats import spearmanr
d = pd.read_csv('reports/3.5c/run1/1c_points.csv'); d = d[d.model != 'M1_majority'].reset_index(drop=True)
r = np.random.default_rng(0); v = []
for _ in range(2000):
    b = d.iloc[r.integers(0, len(d), len(d))]
    if b.weak_test_macro_f1.nunique() > 1 and b.emain_macro_f1.nunique() > 1:
        v.append(spearmanr(b.weak_test_macro_f1, b.emain_macro_f1)[0])
print('K2 CI [−0,28; 0,67]:', np.percentile(v, [2.5, 97.5]).round(2))
EOF
```

**Khối 4** (CI Holm của 3d-2 và R12; dùng **script gốc**, không độc lập; khoảng 10 giây theo README; chỉ ghi vào `repro/`). Lần rà này không chạy khối này.

```bash
bash scripts/reproduce.sh table_3d2      # in KHỚP / LỆCH so với bảng đã khóa
```

Sau khi chạy, so `holm_ci_lo`, `holm_ci_hi` của C1 (isolation, motion_offense) trong thư mục `repro/table_3d2/<thời điểm>/` với `reports/3d2/comparisons.csv`, và `ci_a_lo` của ô `time_left gt6 fast_break` với `reports/3d2/usage_by_dimension.csv` (R12).

---

## Phụ lục 3: các quyết định Claude Code tự chọn, chưa thấy người duyệt

| # | Quyết định | Ở đâu ghi | Ảnh hưởng |
|---|---|---|---|
| Q1 | Thêm token màu `defense` `#5B6680` cho người phòng thủ (prompt không có) | `reports/4b_ui_changes.md` mục 2 | màu sân |
| Q2 | Vẽ cả sân 94×50, không cắt nửa sân như mockup (khoảng 1/5 số frame demo có cầu thủ ở nửa sân sau) | mục 3 | hoạt cảnh |
| Q3 | "Xác suất theo lớp" hiện 5 lớp, cả ambiguous, không phải 4 | mục 3 | nội dung hiển thị |
| Q4 | Wordmark chữ "SMARTCOACH" và dòng phụ "Phân loại pha tấn công" thay logo | mục 3 | nhận diện |
| Q5 | Nhãn hero "Được model phân loại là" (CSS viết hoa) thay "MODEL PHÂN LOẠI LÀ" của prompt | mục 3 | câu chữ |
| Q6 | Màu SHAP: tăng là cam (`accent`), giảm là xanh (`player`), không dùng đỏ/xanh lá | mục 3 | đọc hình SHAP |
| Q7 | Tải font Barlow từ kho google/fonts, phục vụ tại chỗ (OFL) | mục 6 | giấy phép |
| Q8 | Chuỗi chữ giao diện mới (`BRAND_SUB`, `HOME_MORE`, `POSS_*`, `CTX_*`, …) và chữ mới của `LEGEND_NOTE` | mục 4; `text.py:97-98`, `:148-169` | câu chữ |
| Q9 | Miễn trừ test từ cấm cho hai cụm "không gợi ý chiến thuật" và "nhãn gợi ý" | mục 7 | test |
| Q10 | Khối giải thích của ô bối cảnh giữ tên "Giải thích bằng lời", không phải "AI giải thích" | mục 3 | câu chữ |
| Q11 | Hình bài báo trên trang Mô hình giữ nền trắng trên theme tối (không vẽ lại) | mục 3 | trình bày |
| Q12 | Người phòng thủ vẽ vòng rỗng, không số (4B-UI-FIX) | mục 8 | hoạt cảnh |
| Q13 | Chia file khai báo thành runtime và build-time: lệch runtime chỉ hiện dải cảnh báo, trang vẫn chạy; lệch build-time chỉ `check_demo` báo, giao diện không báo | D50; `view.py` | hành vi khi lệch sha |
| Q14 | Không thêm câu "Các ô ở trang Bối cảnh dùng câu mẫu" vào Hạn chế; ý 7 không đưa vào facts AI (để giữ khóa cache) | D51 | nội dung Hạn chế, facts |
| Q15 | Mức đặc trưng "thấp / trung bình / cao" theo tam phân vị của tập test weak | `text.py:137`; `view.py:199-207`; commit `89b33a4` | câu AI và bảng SHAP (xem P3, P6, P10 ở Phụ lục 1) |
| Q16 | Những điểm prompt chưa nói rõ, Claude tự định nghĩa trong prereg | D11 (lần nối 2), D15 (prereg v1.4), D19 (3d-2), D20 và D21 (3d-2b) | phương pháp |
| Q17 | Bảng mô tả post-hoc sau khi kiểm chứng lần nối 3 không đạt | D17 | báo cáo |
| Q18 | Giữ ảnh "trước" chụp bằng hai cách khác nhau (Edge theme tối, Playwright theme sáng), không chụp lại cho đồng nhất | `4b_ui_changes.md:22` | ảnh trong báo cáo |

Không đưa vào bảng các quyết định đã có ghi người dùng hoặc người duyệt quyết (D41, D43–D46, D48, D49, phiếu duyệt Stage 4 ngày 06/12 trong `docs/stage4_plan.md` mục 6). Tuy vậy, các mục đó cũng chưa ghi tên người duyệt (P1-04).

---

## Phụ lục 4: chữ cố định trên giao diện (đọc một lượt)

Đọc từng chuỗi và trả lời ba câu: (1) đúng với kết quả không; (2) có gợi ý nhân quả hay đề xuất không; (3) tiếng Việt có tự nhiên không. `{…}` là số lấy từ sổ số liệu. Gợi ý ở cột cuối là điều máy thấy, không phải kết luận.

**a. Home** (`text.py`)

| Dòng | Chuỗi | Gợi ý xem |
|---|---|---|
| 9–13 | BANNER: "**Khám phá.** Nhãn trên dashboard là nhãn do model phân loại (macro-F1 trên nhãn người: {r3_m4_macro_f1}, tạm thời, chưa có kappa), không khẳng định chiến thuật thật. Chỉ mô tả: không có dữ liệu kết quả pha bóng, không gợi ý chiến thuật." | |
| 36–38 | "Model hơn luật weak trên nhãn người, nhờ các pha luật bỏ trống" / "Trên nhãn người, M4 hơn luật weak {…} macro-F1. Trên các pha luật có quyết định, hai bên ngang nhau ({…}); lợi thế nằm ở các pha luật bỏ trống." | chữ "nhờ" |
| 39–41 | "Test trên nhãn weak xếp hạng model sai" / "Thứ hạng … chỉ tương quan Spearman {…}; bỏ M1 còn {…}. Vì vậy phải đánh giá trên nhãn người." | "sai" so với CI chứa 0 |
| 42–43 | "Circularity đo được hai lần, nhỏ đi nhưng vẫn còn" / "Khoảng cách all21 − noncircular7 là {…} trên test weak và {…} trên nhãn người." | thuật ngữ "all21", "noncircular7" với HLV |
| 45–58 | 4 thẻ R3, R4, R5, R6 | "Ép M4 chọn một trong bốn lớp" |
| 59–63 | Thẻ bối cảnh: "… Chỉ là hiệu giữa hai bối cảnh, không phải số đo thực tế về mức sử dụng." | |
| 65–79 | 7 ý Hạn chế (P0-05) | |

**b. Possession** (`text.py:83-98`; `view.py:229-232`; `compose.py:13`)
- "Được model phân loại là **{cls}**"; "Nguồn dự đoán: {source}"
- "Đây là nhãn model phân loại, không khẳng định đội thật sự chạy chiến thuật này."
- "Nếu ép chọn một trong bốn lớp chiến thuật: {cls}"
- "Hướng tấn công đã chuẩn hóa (đội tấn công luôn đánh sang phải)."
- "Tỉ lệ frame nội suy của pha này: {pct}"
- "Nhãn người (tạm thời, chưa có kappa): **{cls}** — {verdict} với nhãn model phân loại."
- "Luật weak bỏ trống pha này (nhãn weak = ambiguous)."; "Pha đã gửi gán tay, bị loại khỏi dữ liệu huấn luyện ở mọi fold."
- SHAP: "SHAP của lớp {cls} (log-odds, trung bình ba seed)"; "SHAP giải thích cách M4 bắt chước luật weak, không nhân quả, không phải chiến thuật thật."; "Không có SHAP cho pha này."
- Chú thích sân: "Chấm xanh đặc có số: tấn công; vòng rỗng xám, không số: phòng thủ; chấm cam viền trắng: bóng; vòng cam lớn quanh một người tấn công: người cầm bóng (ước lượng từ quỹ đạo); nét đứt: đường di chuyển."
- Cảnh báo lớp: "Precision lớp pick-and-roll của M4 trên nhãn người thấp ({…}): nhiều pha motion offense bị phân loại thành pick-and-roll."; "Isolation là lớp yếu nhất trên nhãn người." Gợi ý xem: chỉ 2 lớp có cảnh báo; "Precision" để tiếng Anh.
- Câu đầu do code viết: "Luật gán nhãn tự động không đưa ra nhãn cho pha này, nên nhãn hoàn toàn do model." Gợi ý xem: "hoàn toàn do model" có đúng không, khi model vẫn học từ luật?

**c. Bối cảnh** (`text.py:101-105`; `context.py:19-77`)
- "Chỉ hiện hiệu của các phép so sánh đã đăng ký trước ở 3d-2 (điểm %, CI Holm). Không hiện tỉ lệ tuyệt đối: tỉ lệ theo model không phải số đo thực tế về mức sử dụng."
- "Ô này là {side} của phép {cid}: {x} so với {ref}."; "Không có phép so sánh đã đăng ký cho ô này."
- Trạng thái: "Đạt quy tắc kết luận"; "CI không chứa 0 nhưng không đạt quy tắc kết luận (kiểm tra dấu với nhãn weak thất bại)"; "Không đủ bằng chứng".
- Nhãn ô: "Thời gian còn lại của hiệp", "còn trên 6 phút", "còn 2–6 phút", "còn dưới 2 phút", "Hiệp", "Nửa trận".
- Câu mẫu của ô (`templates.py:34-44`): "Phép {C} so {x} với {ref} ({chiều}). Đạt quy tắc kết luận: … Các lớp còn lại chưa đạt quy tắc kết luận. Hiệu là chênh lệch tỉ lệ possession được model phân loại là từng lớp, chỉ mô tả, không phải số đo thực tế về mức sử dụng."

**d. Mô hình** (`text.py:108-117`)
- "Về mô hình"; "Circularity: ba bằng chứng"; "Test weak xếp hạng model sai"; "Lớp yếu nhất: isolation".
- "Ma trận nhầm lẫn của M4 trên E-main trừ gói mù (ép chọn bốn lớp)"; "Ma trận chỉ để minh họa. Hiệu chỉnh tỉ lệ bằng ma trận này cho CI rất rộng, không xác định được, nên không dùng."
- "Hình của bài báo: E-main đủ {…} pha (chưa trừ gói mù), có thêm cột ambiguous; bảng phía trên là phần đã trừ gói mù."
- "SHAP toàn cục (khám phá, không nhân quả)".

**e. Ghi chú lớp LLM** (`text.py:119-146`)
- "Văn bản sinh từ facts của bundle và đã qua bộ kiểm tra (số, từ cấm, độ dài, tên lớp). Tái lập dựa trên cache theo hash; sinh lại có thể ra câu khác. Khám phá, không khẳng định chiến thuật thật."
- "Câu mẫu tất định: ô bối cảnh không dùng AI, vì câu AI viết cho ô này từng sai dấu và sai trạng thái so với số liệu."
- "Câu mẫu tự động: AI không trả lời được hoặc câu trả lời không qua kiểm tra."
- "Văn bản do AI viết từ số liệu ở trên, đã kiểm tra tự động". Gợi ý xem: thiếu "không kiểm nghĩa" như ý 7 của Hạn chế.
- "Câu đầu (lớp, xác suất, luật gán nhãn) và câu cuối (Lưu ý) do hệ thống tạo từ số liệu; AI chỉ viết phần đặc trưng ở giữa."
- "Mức so với các pha trong tập test weak: thấp, trung bình hoặc cao (chia theo tam phân vị)."
- Câu mẫu pha bóng (`templates.py:29-30`): "{Tên} ở mức {mức} ({giá trị}) {làm tăng / làm giảm} khả năng model chọn lớp này (đóng góp SHAP {…})."

---

## Phụ lục 5: luật weak 3.4c viết bằng lời (cho P0-08)

Quỹ đạo 5 hình/giây, đơn vị feet, đội tấn công luôn đánh sang phải, rổ cách đường biên ngang 5,25 ft. **Người cầm bóng** là cầu thủ tấn công gần bóng nhất, trong 4,0 ft, giữ ít nhất 0,6 s (ngắn hơn coi là nhiễu). **Đổi người cầm bóng** được coi là một đường chuyền. Độ dài pha **không** phải đầu vào của luật.

1. **Fast break.** Bóng bắt đầu pha ở nửa sân sau và qua vạch giữa sân trong vòng **4,0 s** kể từ đầu pha. Tại lúc qua giữa sân, ghép từng người tấn công với một người phòng thủ (tổng khoảng cách nhỏ nhất); cần ít nhất **2 người tấn công gần rổ hơn người phòng thủ được ghép với mình**. Luật **không** xét hàng thủ đã về đủ hay chưa, và "đầu pha" là điểm cắt possession của pipeline, có thể sau một tình huống bóng chết.
2. **Pick-and-roll.** Một **màn chắn** là đoạn dài ít nhất **0,6 s**, cùng một người cầm bóng, trong đó: người phòng thủ gần người cầm bóng nhất ở trong **6 ft**, và một cầu thủ tấn công không bóng đứng cách người cầm bóng ≤ **6 ft** và cách người phòng thủ đó ≤ **5 ft**. Một đường chuyền kết thúc màn chắn. Trong **2,0 s** sau khi màn chắn kết thúc, người chắn phải tiến gần rổ thêm ít nhất **4 ft** (roll). **Pop không tính** (`allow_pop: false`). Luật không xét người cầm bóng có thật sự đi qua màn chắn hay không.
3. **Isolation.** Một người giữ bóng liên tục ít nhất **50%** thời lượng pha; trong ít nhất **70%** thời gian giữ đó, mọi đồng đội cách người này ≥ **12 ft**; tốc độ trung bình của 4 đồng đội lúc đó dưới **5 ft/s**; và **không có màn chắn nào** theo định nghĩa ở mục 2.
4. **Motion offense.** Ít nhất **3** lần đổi người cầm bóng **và** ít nhất **3** cầu thủ có tốc độ trung bình khi không cầm bóng ≥ **5 ft/s**. Luật này **chỉ xét khi ba luật trên đều không kích hoạt**, nên một pha motion có một pick-and-roll sẽ thành pick-and-roll.
5. **Quyết định.** Mỗi luật kích hoạt cho điểm 0,5–1,0 theo độ mạnh. Lớp điểm cao nhất thắng nếu hơn lớp thứ hai ít nhất **0,1**. Không luật nào kích hoạt, hòa, hoặc chênh dưới 0,1 thì là **ambiguous**. Trên dữ liệu thật, ambiguous chiếm 44,99%, gần như toàn bộ do không luật nào kích hoạt.

**Câu hỏi cho người hiểu bóng rổ:**
- 4 s và "2 người vượt lên" có đúng là fast break không, hay bắt cả early offense?
- 12 ft và 5 ft/s có đúng là "đồng đội đứng giãn, gần như đứng yên" không?
- Màn chắn 6 ft / 5 ft / 0,6 s có bắt nhầm hai người đứng gần nhau khi không chắn không?
- Roll 4 ft trong 2 s có hợp lý không? Bỏ pop có làm sót nhiều pick-and-roll của NBA 2015-16 không?
- "3 đường chuyền" có lẫn handoff hay giành bóng không?

---

## Máy đã tự kiểm, không cần người kiểm lại

- **pytest:** đạt ở mỗi mốc 4B (quy tắc trong `CLAUDE.md`). Lần rà này **không chạy lại**, để không ghi file. Các test bị skip trên bản clone mới: xem P1-08.
- **`scripts/check_numbers.py`:** exit 0 ở mỗi mốc (quy tắc trong `CLAUDE.md`). Sổ có 1808 dòng. File kết quả đã commit là bản cũ (P2-05). Lần rà này không chạy lại vì script ghi file kết quả.
- **`scripts/check_demo.py --fresh-clone`:** đạt ở `6f8d0a2` (`outputs/fresh_clone_check/6f8d0a2/fresh_clone.json`, `passed: true`; 4 trang, 40/40 pha, 26,7 s; venv mới cài từ file khóa; `clone_w_crlf: 0`). HEAD chỉ khác ở `.gitignore` và `reports/deviations.md`.
- **`scripts/check_no_sensitive.py`** (repo cha, nhánh `main`): chặn nhãn người, khóa gói mù, khóa API, email, đường dẫn cá nhân và file trên 50 MB trước commit.
- **Kiểm sha:** manifest bundle khai báo 47 input (15 local-only) và 45 output. File runtime lệch thì hiện dải cảnh báo; file build-time lệch thì `check_demo` báo FAIL (D50). Bundle dựng lại ở `cd24a41`: mọi output dữ liệu giống từng byte với bản cũ (`reports/4b_ui_fix_bundle_rebuild.md`).
- **Cache LLM:** 43/43 mục khớp khóa và `prompt_sha256 eb126907…` (`tests/test_dashboard_ui.py`).
- **Test nội dung:** quét từ cấm và token số trên text đã render của 4 trang; mọi số hiển thị nằm trong `numbers.json` hoặc artifact có khai báo; không có URL mạng; escape HTML; thứ tự thanh của trang Bối cảnh theo thứ tự đăng ký; đúng 2 phép "Đạt quy tắc kết luận".
- **Gói mù:** không có id gói mù trong bundle hay tập demo (`blind_pack_excluded_sha256` trong manifest).
- **Lần rà này đã kiểm thêm (chỉ đọc):**
  - mọi số điểm của K1–K7 và 12/15 dòng của Phụ lục 2 tính lại từ dữ liệu thô hơn đều khớp; các CI bootstrap độc lập khớp gần đúng, trừ cận dưới của R11 (P1-03);
  - thứ tự commit prereg so với kết quả (P1-05);
  - 2 pha trong kịch bản demo có thật trong tập demo và đúng lớp;
  - `sheet.csv` của gói mù còn trống và `HUONG_DAN.md` không lộ nhãn;
  - dấu, mức và giá trị của 10 câu pha bóng ngoài mẫu khớp facts.
