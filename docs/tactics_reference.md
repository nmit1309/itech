# Tham chiếu chiến thuật 8 đội hạt giống đầu 2015-16

*06/11/2026, sinh từ `docs/external/i TECH _ NBA 2015-16 Top8 offense defense tactics.xlsx` (sheet `Offense`, `Defense`). Tài liệu này chỉ dùng cho error analysis ở 3.5b và cho bài báo. **Không đổi định nghĩa nhãn**: `docs/label_definitions.md`, `docs/annotation_guide.md` và `configs/labeling.yaml` giữ nguyên.*

**Mức tin cậy:**
- **có nguồn**: ô nêu khẳng định cụ thể về mùa 2015-16. File không kèm danh sách nguồn cho các mốc `[n]`, nên chưa kiểm được nguồn gốc.
- **Not verified**: ô ghi rõ không tìm được nguồn.
- **mẫu một phần**: snapshot, số liệu tính đến giữa mùa, hoặc sample một phần mùa.
- **mùa khác / playoffs**: preview mùa khác, playoffs/Finals, hoặc giai đoạn sau 01/2016.

Dữ liệu pipeline chỉ phủ 10/2015–01/2016, mỗi đội khoảng 4 trận. Mục có tin cậy "mùa khác / playoffs" vì vậy có thể không xuất hiện trong dữ liệu.

## 1. Hành động theo đội

| Đội | Hành động | Ô nguồn | Mức tin cậy |
|---|---|---|---|
| GSW | Motion offense: screen, cut, chuyền liên tục; Green làm quarterback ở high post | `Offense!J3` | có nguồn |
| GSW | Curry/Thompson di chuyển không bóng qua screen, cut, handoff nhanh; không isolation | `Offense!K3` | có nguồn |
| GSW | Fast break từ rebound và turnover; người bắt rebound tự dẫn bóng | `Offense!L3` | có nguồn (xếp hạng gộp nhiều mùa) |
| GSW | Nhanh sau rebound phòng thủ (10,9 s tới cú ném đầu); 31,6 quả 3 điểm/trận | `Offense!I3` | mẫu một phần (snapshot đầu mùa, riêng số 3 điểm là cả mùa) |
| GSW | Death Lineup (Green đá center) | `Offense!K3`, `Defense!I3` | có nguồn |
| GSW | Phòng thủ switch-heavy | `Defense!H3` | mùa khác / playoffs (ví dụ lấy từ Finals) |
| SAS | Spacing, ball movement, off-ball movement | `Offense!J4` | có nguồn |
| SAS | Pick-and-roll của Leonard (tỉ lệ 13,7%) | `Offense!K4` | có nguồn |
| SAS | Ít transition (10,7%, hạng 27) | `Offense!I4`, `Offense!L4` | có nguồn |
| SAS | Phòng thủ: chặn đường chuyền, tag roll man, stunt big pop, switch muộn | `Defense!H4` | có nguồn |
| OKC | Pick-and-roll và isolation do Westbrook/Durant cầm bóng | `Offense!J5` | có nguồn |
| OKC | Adams bắt rebound tấn công; Adams finish pick-and-roll nhờ pocket pass của Durant | `Offense!K5` | có nguồn |
| OKC | Durant ném 3 điểm sau dẫn bóng | `Offense!K5` | có nguồn |
| OKC | Transition từ rebound | `Offense!L5` | mùa khác / playoffs |
| OKC | Pace nhanh | `Offense!I5` | mẫu một phần (snapshot 10/11/2015) |
| OKC | Phòng thủ dựa vào sải tay, switch không đều | `Defense!H5` | có nguồn; phần switch là playoffs |
| LAC | Pick-and-roll Paul–Jordan (roll man 1,53 PPP) | `Offense!J6` | mẫu một phần |
| LAC | Set "High Split": Jordan screen cao cho Paul, Redick cut lên vạch 3 điểm, guard phía screener đứng cao để chặn help; tạo lob và layup | `Offense!K6` | có nguồn (set cuối trận) |
| LAC | Transition | `Offense!L6` | Not verified |
| LAC | Phòng thủ: Jordan đứng gần rổ (drop) thay vì show ra từ 01/2016 | `Defense!H6` | có nguồn |
| CLE | Love ở elbow handoff cho LeBron, rồi vào pick-and-roll của Irving | `Offense!K7` | mùa khác / playoffs (thời Lue, sau 22/01/2016) |
| CLE | High pick-and-roll, LeBron làm screener | `Offense!J7` | mùa khác / playoffs (thời Lue) |
| CLE | 1-5 high pick-and-roll cho Irving, Thompson screen thêm | `Offense!K7` | mùa khác / playoffs (Finals) |
| CLE | LeBron đẩy nhịp; transition hơi trên trung bình | `Offense!I7`, `Offense!L7` | có nguồn (I7); L7 là Finals |
| CLE | Phòng thủ: switch, trap pick-and-roll | `Defense!H7` | mùa khác / playoffs |
| TOR | Lowry/DeRozan cầm bóng; DeRozan ném tầm trung, ném phạt | `Offense!J8` | mùa khác (preview dựa trên hai mùa trước) |
| TOR | Valanciunas post-up và pick-and-roll | `Offense!J8` | mùa khác (preview) |
| TOR | Pick-and-roll và isolation do guard cầm | `Offense!K8` | mẫu một phần (02–03/2016) |
| TOR | Pace chậm thứ hai | `Offense!I8` | mẫu một phần (tính đến 10/3/2016) |
| TOR | Transition | `Offense!L8` | Not verified |
| TOR | Phòng thủ: ép ball handler ra biên/baseline (funnel), không hedge | `Defense!H8` | có nguồn |
| MIA | Pick-and-roll Dragic–Whiteside | `Offense!J9` | có nguồn |
| MIA | Drive-and-kick của Dragic, Whiteside dive | `Offense!M9`, `Offense!K9` | có nguồn |
| MIA | Bosh ở elbow, pick-and-pop | `Offense!K9` | có nguồn (Bosh nghỉ nhiều trận) |
| MIA | Pace chậm | `Offense!I9` | mẫu một phần (snapshot) |
| MIA | Transition | `Offense!L9` | Not verified |
| MIA | Phòng thủ: Bosh hedge mạnh, Whiteside bảo vệ rổ | `Defense!H9` | mùa khác (dự kiến trước mùa) |
| ATL | Ball movement kiểu Spurs, nối nhiều hành động; không post-up theo set | `Offense!J10` | có nguồn |
| ATL | Horford/Millsap face-up và ném | `Offense!J10` | có nguồn |
| ATL | Pick-and-roll của Teague, drive-and-kick, Korver kéo giãn phòng thủ | `Offense!K10` | có nguồn |
| ATL | Đẩy nhịp, nhiều possession | `Offense!I10` | mùa khác (preview 10/2016) |
| ATL | Transition | `Offense!L10` | Not verified |
| ATL | Phòng thủ: pick-and-roll có switch | `Defense!H10` | có nguồn (03/2016) |

## 2. Hành động ngoài 4 lớp

Định nghĩa nhãn giữ nguyên. Cột "Nhãn người gán có thể chọn" chỉ là **phỏng đoán** về cách người gán xử lý theo `docs/annotation_guide.md`, chưa được kiểm trên nhãn tay. Mục đích là để 3.5b đọc lỗi cho đúng.

| Hành động | Đội/ô liên quan | Nhãn người gán có thể chọn (phỏng đoán) | Luật weak 3.4c có thể cho |
|---|---|---|---|
| Dribble handoff | GSW `Offense!K3`; CLE `Offense!K7` | `motion_offense` nếu nằm trong chuỗi chuyền; `pick_and_roll` nếu người trao bóng chắn tiếp | `ambiguous` hoặc `motion_offense` (handoff tính là một lần đổi người giữ bóng) |
| Pick-and-pop | MIA `Offense!K9` (Bosh); SAS `Defense!H4` | `pick_and_roll` (nhiều người gán coi là biến thể) | `ambiguous` theo phương án A (`allow_pop: false`) |
| Post-up | TOR `Offense!J8` (Valanciunas); ATL `Offense!J10` (tránh post-up) | `isolation` hoặc `other` | `isolation` nếu đồng đội đứng xa đủ lâu; nếu không thì `ambiguous` |
| Off-ball screen / "High Split" | LAC `Offense!K6`; GSW `Offense!K3` | `motion_offense`; với High Split có thể là `pick_and_roll` vì có screen cho người cầm bóng | `pick_and_roll` nếu screener lăn vào rổ; nếu không thì `motion_offense`/`ambiguous` |
| Lob / dive của roll man | LAC `Offense!J6`, `K6`; MIA `Offense!M9` | `pick_and_roll` | `pick_and_roll` (roll ≥ 4 ft) |
| Elbow action (handoff/catch ở elbow) | CLE `Offense!J7`, `K7`; MIA `Offense!K9` | `motion_offense` hoặc `pick_and_roll` tùy hành động tiếp theo | `ambiguous` hoặc `motion_offense` |
| Drive-and-kick | MIA `Offense!M9`; ATL `Offense!K10` | `isolation` (nếu dẫn bóng một mình) hoặc `motion_offense` (nếu chuyền tiếp) | `ambiguous` (thường ít chuyền, đồng đội không xa) |
| Putback sau rebound tấn công | OKC `Offense!K5`; CLE `Offense!M7` | `other` hoặc giữ nhãn của pha trước | Pipeline cắt possession khi shot clock reset nên phần putback là đoạn ngắn riêng: thường `ambiguous` hoặc bị loại vì quá ngắn |
| Transition sau rebound/turnover | GSW `Offense!L3`; OKC `Offense!L5` | `fast_break` | `fast_break` nếu bóng qua nửa sân trong 4 s |
| Mismatch hunting sau switch | CLE `Offense!N7`; GSW `Defense!H3` | `isolation` | `isolation` hoặc `ambiguous` |

## 3. Cách dùng ở 3.5b

- Khi nhãn tay khác nhãn weak, tra cột "Luật weak 3.4c có thể cho" để phân loại lỗi: do định nghĩa (pick-and-pop, handoff, post-up) hay do luật/ngưỡng.
- Không dùng tài liệu này để tạo nhãn, đặc trưng hay kỳ vọng mới cho model. Kỳ vọng cấp đội đã chốt ở `docs/team_expectations.md`.
