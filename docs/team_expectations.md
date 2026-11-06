# Kỳ vọng cấp đội, đăng ký trước (Phase 3.5a, Bước 3)

*06/11/2026. Viết và commit **trước khi** tính bất kỳ tỉ lệ nhãn nào theo đội. Nguồn duy nhất: `docs/external/i TECH _ NBA 2015-16 Top8 offense defense tactics.xlsx` (sheet `Offense`, `Defense`). Ô được ghi theo dạng `Offense!J3`.*

**WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.** Đây là phép kiểm tra giá trị cấu trúc (construct validity) ở cấp đội: nhãn weak có xếp các đội theo hướng mà tài liệu mô tả không. Kết quả không phải độ chính xác, không dùng làm nhãn hay đặc trưng, và `team_id` không được đưa vào model nào.

## Giới hạn biết trước khi tính

- **File xlsx không có danh sách nguồn.** Các mốc `[1]`, `[2]`... ở sheet `Defense` không trỏ tới tài liệu nào trong file. "Có nguồn" dưới đây nghĩa là ô nêu một khẳng định cụ thể về mùa 2015-16, không phải là nguồn đã được kiểm.
- **Cửa sổ thời gian khác nhau.** 60 trận của pipeline nằm trong khoảng 10/2015–01/2016. Ô nói về playoffs/Finals, giai đoạn sau 22/01/2016 (Lue thay Blatt ở CLE), sau All-Star hay từ tháng 2–3/2016 không mô tả đúng giai đoạn này, nên mức tin cậy bị hạ.
- **Mỗi đội chỉ có khoảng 4 trận**, nên CI bootstrap theo trận sẽ rộng; 8 đội cho Spearman rất ít điểm. Mọi kết luận chỉ mang tính định tính.
- **Nhãn quan sát là nhãn weak 3.4c**, với `ambiguous` 44,99%. Đơn vị possession là phương án A (đoạn live liên tục), không phải possession của box score.

## Mức tin cậy

| Mức | Khi nào |
|---|---|
| cao | Ô nêu đặc điểm hệ thống của mùa 2015-16, kèm số liệu cả mùa hoặc mô tả trực tiếp |
| trung bình | Mô tả hệ thống không kèm số liệu, hoặc số liệu chỉ tính đến một mốc giữa mùa |
| thấp | Snapshot đầu mùa, mẫu một phần mùa, preview mùa khác, playoffs/Finals, hoặc giai đoạn ngoài 10/2015–01/2016 |
| không tạo | Ô ghi "Not verified", hoặc không có thông tin |

## Kỳ vọng định hướng

Mỗi kỳ vọng cho mỗi đội một giá trị: +1 (cao), −1 (thấp), 0 (không có kỳ vọng). Đội không được nhắc có giá trị 0.

### K1. `fast_break`: tỉ lệ trên possession đội đó tấn công

| Đội | Hướng | Ô nguồn | Mức tin cậy | Ghi chú |
|---|---|---|---|---|
| GSW | +1 | `Offense!L3`, `Offense!I3` | trung bình | L3: top 9 về tần suất transition ở mỗi mùa 2015-16 đến 2020-21 (số nhiều mùa). I3 là snapshot đầu mùa nên tin cậy thấp |
| SAS | −1 | `Offense!I4`, `Offense!L4` | cao | Transition 10,7% possession, hạng 27; "deliberately low" |
| CLE | +1 | `Offense!I7` | trung bình | "Slightly above league average in transition frequency" |
| OKC | 0 | `Offense!I5`, `Offense!L5` | thấp, không tính | Snapshot 10/11/2015; L5 là bình luận theo loạt playoffs |
| ATL | 0 | `Offense!I10` | thấp, không tính | Quote từ preview 10/2016 (mùa khác) |
| LAC, TOR, MIA | 0 | `Offense!L6`, `L8`, `L9` | không tạo | "Not verified" |

### K2. Tempo: trung vị độ dài possession tấn công (giây); +1 nghĩa là chậm, tức T dài

Đây là proxy: possession dài hơn ⇒ tempo chậm hơn. Proxy này không phải pace (possession/48 phút).

| Đội | Hướng | Ô nguồn | Mức tin cậy | Ghi chú |
|---|---|---|---|---|
| TOR | +1 | `Offense!I8`, `Offense!M8` | trung bình | Pace chậm thứ hai (95,41) tính đến 10/3/2016 |
| SAS | +1 | `Offense!I4`, `Offense!L4` | trung bình | "Slow"; transition thấp |
| GSW | −1 | `Offense!I3` | thấp | Snapshot đầu mùa: 10,9 s tới cú ném đầu sau rebound phòng thủ |
| MIA | 0 | `Offense!I9` | thấp, không tính | Snapshot 10/11/2015 |
| OKC | 0 | `Offense!I5` | thấp, không tính | Snapshot 10/11/2015 |
| ATL | 0 | `Offense!I10` | thấp, không tính | Preview mùa khác |
| LAC, CLE | 0 | `Offense!I6`, `Offense!I7` | không tạo | I6 "No full-season pace"; I7 chỉ có số 3 điểm |

### K3. `pick_and_roll`: tỉ lệ trên possession tấn công

| Đội | Hướng | Ô nguồn | Mức tin cậy | Ghi chú |
|---|---|---|---|---|
| LAC | +1 | `Offense!J6`, `Offense!M6` | trung bình | Hệ thống lõi Paul–Jordan; số liệu roll man chỉ là mẫu một phần mùa |
| MIA | +1 | `Offense!J9`, `Offense!M9` | trung bình | Dragic–Whiteside là hệ thống lõi; Bosh pick-and-pop (K9) có thể rơi vào lớp khác |
| OKC | +1 | `Offense!J5`, `Offense!M5` | trung bình | "Star-driven pick-and-roll and isolation" |
| TOR | +1 | `Offense!K8` | thấp | Câu "Guard-led pick-and-roll and isolation sets" gắn với số liệu 02–03/2016; J8 là preview |
| CLE | +1 | `Offense!J7`, `Offense!K7` | thấp | Các set kể ra là thời Lue (sau 22/01/2016) và Finals, ngoài cửa sổ dữ liệu |
| GSW | −1 | `Offense!J3`, `Offense!K3` | trung bình | Motion offense; chạy off-ball "instead of isolations"; không nêu pick-and-roll là lõi |
| ATL | 0 | `Offense!K10` | không tính | Có pick-and-roll của Teague, nhưng hệ thống lõi là ball movement (J10): hai hướng ngược nhau |
| SAS | 0 | `Offense!K4` | không tính | Tỉ lệ pick-and-roll của Leonard tăng (13,7%) nhưng hệ thống lõi là ball movement |

### K4. `motion_offense`: tỉ lệ trên possession tấn công

| Đội | Hướng | Ô nguồn | Mức tin cậy | Ghi chú |
|---|---|---|---|---|
| GSW | +1 | `Offense!J3`, `Offense!K3`, `Offense!M3` | cao | Motion offense của Kerr |
| SAS | +1 | `Offense!J4`, `Offense!M4` | cao | Spacing, ball movement, off-ball movement |
| ATL | +1 | `Offense!J10`, `Offense!M10` | trung bình | Hệ thống kiểu Spurs; không có số liệu |
| OKC | −1 | `Offense!J5`, `Offense!N5` | trung bình | Dựa vào hai ngôi sao; N5 (hero ball) là playoffs |
| TOR | −1 | `Offense!J8`, `Offense!M8` | thấp | Hai guard cầm bóng nhiều; J8 là preview dựa trên hai mùa trước |
| LAC, CLE, MIA | 0 | | không tạo | Không có mô tả về ball movement |

### K5. `isolation`: tỉ lệ trên possession tấn công

| Đội | Hướng | Ô nguồn | Mức tin cậy | Ghi chú |
|---|---|---|---|---|
| OKC | +1 | `Offense!J5` | trung bình | "Star-driven pick-and-roll and isolation" |
| TOR | +1 | `Offense!K8`, `Offense!J8` | thấp | "Guard-led ... isolation sets" (02–03/2016); J8 là preview |
| GSW | −1 | `Offense!K3` | trung bình | "instead of isolations" |
| còn lại | 0 | | không tạo | |

Lưu ý: `isolation` chỉ chiếm 2,86% nhãn weak, nên mỗi đội có khoảng 10–20 possession. K5 gần như chắc chắn không phân biệt được các đội.

### K6. `ambiguous`

Không có kỳ vọng. Chỉ báo để biết phần không gán được của từng đội.

## Phân tích phòng thủ (EXPLORATORY, chỉ mô tả)

Tỉ lệ `pick_and_roll` và `ambiguous` trên possession mà đội đó **phòng thủ**, gộp theo sơ đồ:
- switch-heavy: GSW (`Defense!H3`), ATL (`Defense!H10`)
- hedge/funnel/drop: MIA (`Defense!H9`, hedge là dự kiến trước mùa), TOR (`Defense!H8`, funnel), LAC (`Defense!H6`, drop từ 01/2016)
- Không xếp nhóm: SAS (`Defense!H4`: tag, stunt, switch muộn), OKC (`Defense!H5`: length, switch không đều), CLE (`Defense!H7`: switch và trap là ở playoffs).

Không có kỳ vọng định hướng và không kết luận. Luật weak không đo cách phòng thủ.

## Phương pháp tính (cố định trước)

1. Ánh xạ `offense_team` (team id ở `data/real/possessions_index.csv`) sang viết tắt bằng thông tin `home`/`visitor` trong file JSON SportVU của từng trận. Đội phòng thủ là đội còn lại của trận. Có test.
2. Dùng toàn bộ 12089 possession có nhãn weak của 60 trận, không loại possession đã đưa đi gán: đây không phải đánh giá model, và không có nhãn tay nào được đọc.
3. Mỗi đội: tỉ lệ từng nhãn weak (5 giá trị gồm `ambiguous`) và trung vị độ dài (giây) trên possession đội đó tấn công. CI 95% bootstrap theo trận: lấy lại các trận của đội có hoàn lại, 2000 lần, seed 0, khoảng phân vị.
4. Mỗi kỳ vọng K1–K5: Spearman giữa vector hướng (+1/0/−1, 8 đội) và giá trị quan sát. Báo thêm số cặp đội (+1, −1) xếp đúng thứ tự trên tổng số cặp. Không dùng p-value để kết luận.
5. Không đổi kỳ vọng, mức tin cậy hay phương pháp sau khi thấy số liệu. Mọi sai lệch so với văn bản này phải được ghi là sai lệch.
