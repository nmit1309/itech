# Báo cáo 3d-0, lần nối 4 (Sửa đổi 4, prereg v1.5). KHÁM PHÁ. LẦN NỐI CUỐI CÙNG

**Trạng thái: CỔNG KHÔNG ĐẠT** (kiểm tra lệch chọn: isolation −13,63 điểm %, ngưỡng 5). G1, G2, G3, G4a, G4b đều đạt. Theo prereg, **phần nối play-by-play đóng hẳn**. Không có lần nối thứ 5. Không chạy 3d-1, không tính PPP.

Đây là lần nối thứ tư. Prereg v1.4 ghi "No fourth join"; lần này là sai lệch D39 (`reports/deviations.md`), làm sau khi người duyệt xem chẩn đoán. Phương pháp chọn sau khi đã thấy dữ liệu của lần 1–3 và số chẩn đoán, nên mọi số dưới đây là khám phá. Ngưỡng G1, G2, G3 và quy tắc lệch chọn giữ nguyên.

## Truy vết

| Bước | Commit / file |
|---|---|
| Script chẩn đoán (chỉ đọc output đã khóa của lần 2, PBP, bảng kiểm chứng lần 3) | `d7a1a35`, `scripts/diag_join4_3d0.py` |
| Chạy chẩn đoán từ cây sạch `d7a1a35` | `outputs/3d0/diag4_run1/`; bảng thô `reports/3d0/diag4/` |
| Prereg v1.5 (`join_v4`), D39, module quy tắc, test dữ liệu giả; commit **trước** khi chạy | `3b4d8c7`; `src/smartcoach/data/pbp_join4.py`, `tests/test_pbp_join4.py` |
| Script nối lần 4 | `5e8dba1`, `scripts/join_pbp_3d0_v4.py` |
| Lần chạy duy nhất, từ cây sạch `5e8dba1`, 27,9 s | `outputs/3d0/run4/`; bảng thô `reports/3d0/run4/` (sha256 ở `output_sha256.txt`) |

Lệnh: `python scripts/join_pbp_3d0_v4.py --out outputs/3d0/<run>`.

Trong lúc thiết kế, tôi chỉ nhìn PBP, đồng hồ, eventId, các bảng của lần 2 và bảng kiểm chứng của lần 3. Không nhìn PPP, điểm theo chiến thuật, nhãn tay hay kết quả 3d-2. `tactic_oof.parquet` chỉ được đọc trong lần chạy, cho kiểm tra lệch chọn đã đăng ký.

## Bước 1: chẩn đoán 1926 run chưa nối của lần 2

1926/12089 run dùng được chưa nối ở lần 2: 894 `ambiguous_match` và 1032 `unmatched`.

| Nhóm | Nguyên nhân | n |
|---|---|---|
| A1 | Mơ hồ: chỉ một chance ứng viên có sự kiện kết thúc chance trong cửa sổ; các chance còn lại chỉ có sự kiện mở đầu | 504 |
| A2 | Mơ hồ: hai sự kiện kết thúc của cùng một đội (chuỗi rebound tấn công) | 288 |
| A3 | Mơ hồ: hai sự kiện kết thúc của hai đội | 99 |
| A0 | Mơ hồ: một chance, đội suy ra mâu thuẫn | 3 |
| U1 | Lệch đồng hồ có hệ thống: dời cửa sổ về trung vị lệch của trận × hiệp thì ra đúng một chance | 177 |
| U2 | Sự kiện nằm ngay ngoài mép cửa sổ | 356 |
| U3 | Gần đó chỉ có thay người hoặc rebound | 31 |
| U4 | Tracking thấy cú ném, PBP không có FGA trong suốt run | 17 |
| U5 | Không có sự kiện PBP nào gần cuối run | 450 |
| U0 | Có ứng viên nhưng nằm ngoài mọi chance | 1 |

- **Lệch đồng hồ:** trung vị theo trận từ −1,43 đến −0,37 s; theo trận × hiệp từ −1,815 đến −0,07 s. Trận có IQR lớn có nhiều `unmatched` hơn (Spearman 0,714).
- **Sát timeout hoặc thay người:** 618 run (cờ chồng lấn), phần lớn ở A1 (377/504). Sát ranh giới hiệp: 21 run.
- **Sự kiện thiếu trong PBP:** G2 đạt 60/60, nên mọi sự kiện ghi điểm đều có; sự kiện thiếu chỉ có thể là sự kiện không ghi điểm (U3, U4, U5).
- **Lần 3 sai ở đâu:** 22/123 run được giải là đúng. Trong các run sai, 97 run chọn chance **sau** đáp án (số ít còn lại chọn chance trước), ở cả A1, A2 và A3.

## Quy tắc lần 4 (chi tiết ở `configs/3d_prereg.yaml`, mục `join_v4`)

Chỉ áp cho run chưa nối ở lần 2. Run đã nối ở lần 2 được chép nguyên (script kiểm: 12134/12134 dòng không đổi).

1. **Run mơ hồ (A0–A3):** lấy chance có sự kiện kết thúc chance **sớm nhất** theo thời gian. Cơ chế: run bị cắt ở lúc reset shot clock, nên sự kiện kết thúc đầu tiên là điểm cuối của run; các ứng viên sau thuộc chance kế tiếp.
2. **Run `unmatched` (U1):** dời cửa sổ về trung vị lệch đồng hồ của trận × hiệp (lấy từ bảng lần 2 đã khóa), giữ nguyên độ rộng. Đúng một chance thì nối theo quy tắc lần 2; không có hoặc từ hai chance trở lên thì giữ `unmatched`.
3. **Không dùng** cửa sổ dự phòng ±1,2 s (U2): tham số chọn sau khi xem histogram, và dự kiến khoảng 211 lần nối là sự kiện không liên quan (ước lượng từ mật độ sự kiện nền).

## Kết quả nối (12089 run dùng được)

| | Số run |
|---|---|
| `ending` | **11234** (lần 2: 10163) |
| mới nối theo quy tắc 1 | 894 |
| mới nối theo quy tắc 2 | 177 |
| còn `unmatched` | 855 |
| còn `ambiguous_match` | 0 |
| trong đó `ending` nhưng không biết đội | 162 (mới nối: 0) |
| **Dùng được cho phân tích hiệu quả** | **11072** |

- Kết quả của 1071 run mới nối: FG2 trượt 438, FG2 trúng 218, mất bóng 162, FG3 trượt 159, FG3 trúng 75; phần còn lại là lỗi khi ném, nhảy tranh bóng và lỗi khác.
- Tỉ lệ loại theo trận: thấp nhất 3,38%, trung vị 7,54%, cao nhất 28,73%. 50/60 trận có tỉ lệ nối ≥ 90%.

## Cổng chất lượng

| Điều kiện | Ngưỡng | Số thô | Kết quả |
|---|---|---|---|
| G1: possession nối được với sự kiện kết thúc | ≥ 90% | 11234/12089 = **92,93%** | ĐẠT |
| G2: số trận cả hai đội khớp tỉ số cuối | ≥ 57/60 | **60/60** | ĐẠT |
| G3: lệch đội tấn công, pipeline so với PBP | ≤ 2% | 51/11072 = **0,46%** | ĐẠT |
| Kiểm tra lệch chọn (isolation, fast_break; giữ − loại) | \|chênh\| ≤ 5 điểm % | isolation **−13,63**; fast_break −1,02 | **KHÔNG ĐẠT** |
| G4a: run mới nối mà tracking thấy cú ném, sự kiện được chọn là FGA hoặc lỗi khi ném | ≥ 90% | 870/934 = **93,15%** | ĐẠT |
| G4b: run mới nối có đáp án eventId, cùng chance | ≥ 85% | 406/462 = **87,88%** | ĐẠT |

**Cổng không đạt. Đóng hẳn phần nối play-by-play.**

G4a và G4b được đặt **sau** khi đã thấy số chẩn đoán trên nhóm mơ hồ (G4a: 704 run khớp, 29 không khớp; G4b: 89,69%), nên chỉ là cổng chặn dưới, không phải bằng chứng xác nhận. Đáp án eventId cũng nghiêng về chance sớm hơn.

### Lệch chọn

Nhóm giữ có 11072 run, nhóm loại 1017 (855 `unmatched`, 162 không biết đội). Tỉ lệ ép chọn của dự đoán ngoài fold M4 (`reports/3d0/run4/selection_tactic_share.csv`):

| Chiến thuật | Giữ | Loại | Chênh (giữ − loại, điểm %) |
|---|---|---|---|
| pick_and_roll | 43,27% | 37,56% | +5,71 |
| isolation | 11,93% | 25,57% | **−13,63** |
| motion_offense | 33,43% | 24,48% | +8,94 |
| fast_break | 11,37% | 12,39% | −1,02 |

- Nhóm loại nhỏ hơn lần 2 (1017 so với 2088), nhưng **lệch hơn**: chênh isolation −13,63 so với −7,29 ở 3d-1.
- Isolation tập trung ở run không biết đội (38,27%) và run còn `unmatched` (23,16%).
- Đọc: các run khó nối là phần còn lại có hệ thống, không phải mẫu ngẫu nhiên. Nối thêm run dễ làm nhóm loại càng khác nhóm giữ.

### Ghi thêm (không có cổng)

- G3 chỉ trên 1071 run mới nối: 26/1071 = 2,43%, cao hơn mức chung 0,46%. Các run mới nối có lỗi suy đội nhiều hơn các run nối được ngay từ lần 2.
- Phép kiểm "run 2 giữ cùng sự kiện kết thúc" không tính, vì luôn đạt theo cấu trúc (các dòng này được chép nguyên).

## Hạn chế

- **4 lần nối, tốt nhất G1 = 92,93% (lần 4), nhưng lần 4 không đạt kiểm tra lệch chọn.** Lần 1: G1 38,9%. Lần 2: G1 84,07%. Lần 3: kiểm chứng tie-break 17,89%, không áp dụng. Lần 4: G1 92,93%, lệch chọn isolation −13,63 điểm %.
- Cả 4 phương pháp nối đều được chọn sau khi đã thấy dữ liệu của lần trước; mọi kết quả là khám phá.
- 855 run còn `unmatched` kết thúc ở những pha dừng mà PBP không ghi, hoặc sự kiện nằm ngoài cửa sổ (U2–U5). Đây là giới hạn của dữ liệu.
- Không ước lượng hiệu quả theo chiến thuật. Việc này cần nguồn khác ghi kết quả cho từng pha dừng.
