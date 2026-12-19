# Ứng dụng thuật toán A* và Artificial Bee Colony cho bài toán người du lịch (TSP)

Đồ án môn Trí tuệ nhân tạo, Đại học Kinh tế TP.HCM (UEH). Giảng viên: thầy Đặng Hoàng Thành.
Nhóm 2: Nguyễn Ngọc Bích Trân, Trần Thị Ngọc Lan, Phạm Minh Thư, Nguyễn Thị Bảo Trân, Trịnh Minh Đạt.

Chương trình giải bài toán người du lịch (Traveling Salesman Problem, TSP) bằng hai thuật toán,
cả hai đều được cài đặt lại từ đầu:

- **A\*** (tìm kiếm có thông tin, Chương 4): tìm tuyến **tối ưu đã chứng minh** khi số thành phố nhỏ.
- **Artificial Bee Colony (ABC)** giữ trình tự các pha của mã seminar và tìm tuyến **gần tối ưu** cho số thành phố lớn.

Có giao diện Tkinter để chạy, dừng và so sánh hai thuật toán, và một chương trình thực nghiệm chạy bằng dòng lệnh.

## 1. Cấu trúc thư mục

```
DoAnAI/
├── main.py             Điểm khởi chạy: mở giao diện
├── gui.py              Giao diện Tkinter + Matplotlib (không chứa thuật toán)
├── astar_tsp.py        A*: 3 heuristic, chạy từng bước, cận dưới khi dừng giữa chừng
├── abc_tsp.py          ABC: toán tử mượn cạnh và 3 biến thể, ba pha ong
├── tsp.py              Hàm dùng chung: ma trận khoảng cách, độ dài tuyến, kiểm tra tuyến, độ lệch %
├── data.py             Sinh dữ liệu (đều, theo cụm, vòng tròn), đọc/ghi CSV
├── experiments.py      4 tình huống thực nghiệm, ghi CSV và vẽ hình
├── plots.py            Vẽ tuyến, đường hội tụ, hình thực nghiệm
├── tests/              Kiểm thử bằng unittest
├── requirements.txt
└── README.md
```

Các module dùng chung quy ước về tên hàm, tham số, kiểu trả về, trạng thái dừng và cấu trúc kết quả.

## 2. Cài đặt

1. Python 3.8 trở lên.
2. Tkinter: có sẵn trong bản Python cài từ python.org trên Windows và macOS.
   Trên Ubuntu cần cài thêm: `sudo apt install python3-tk`.
3. Matplotlib:

```bash
pip install -r requirements.txt
```

Kiểm tra nhanh: `python -c "import tkinter, matplotlib; print('OK')"`.

Các module thuật toán (`data.py`, `tsp.py`, `astar_tsp.py`, `abc_tsp.py`) chỉ dùng thư viện chuẩn của Python.

## 3. Chạy giao diện

```bash
python main.py
```

1. **Dữ liệu**: chọn số thành phố n (4–200), kiểu phân bố, seed, rồi bấm *Sinh dữ liệu*.
   Có thể *Tải CSV* (mỗi dòng `x,y`, được có dòng tiêu đề `x,y`) hoặc *Lưu dữ liệu*.
   Tọa độ phải hữu hạn. Nhiều thành phố có thể cùng tọa độ.
2. **Thuật toán**: chọn A\* hoặc ABC và đặt tham số.
   - A\*: heuristic (mặc định h_min), số nút mở rộng tối đa (mặc định 200.000), thời gian tối đa (mặc định 30 giây).
     Thời gian tối đa phải là số dương hữu hạn. Lấy nút đích khỏi hàng đợi không tính là mở rộng nút.
     Giao diện chỉ cho chạy A\* khi n ≤ 20, vì số trạng thái tăng theo 2^n.
   - ABC: toán tử (mặc định mượn cạnh), SN = 20, limit = 100, MCN = 1000 (đổi được từ 1 đến 5000), seed.
3. **Chạy**: thuật toán chạy từng lát khoảng 0,05 giây. Nhãn *Tiến độ* cập nhật liên tục,
   và nút **Dừng** dùng được bất kỳ lúc nào.
4. **So sánh A\* và ABC**: chạy A\* rồi ABC trên cùng dữ liệu, kết quả hiện ở tab *So sánh*.
5. **Lưu kết quả**: ghi bảng kết quả CSV, dữ liệu và hai hình vào thư mục bạn chọn.

Cách đọc kết quả:

| Trường hợp | Chương trình hiển thị |
| --- | --- |
| A\* đạt trạng thái `toi_uu` | Tuyến và độ dài, ghi rõ "tối ưu (đã chứng minh)" |
| A\* dừng vì vượt giới hạn hoặc bị dừng | **Không vẽ tuyến**. Hiện lý do dừng, số nút, thời gian và **cận dưới LB** đã chứng minh |
| ABC khi đã có mốc tối ưu dương từ A\* | Độ lệch = (L_ABC − L\*) / L\* × 100% |
| ABC khi mốc tối ưu bằng 0 | Hiện hai tuyến cùng dài 0 khi ABC đạt độ dài 0. Ô phần trăm trong CSV để trống |
| ABC khi A\* chỉ có cận dưới LB > 0 | **Cận trên của độ lệch** = (L_ABC − LB) / LB × 100%. Độ lệch thật nhỏ hơn hoặc bằng số này |
| ABC khi chưa có kết quả A\* | "Không đủ căn cứ để tính độ lệch" |

ABC không bao giờ được ghi là tối ưu.
Giao diện giữ nghiệm tối ưu đã chứng minh hoặc cận dưới chặt nhất trong các lượt A\* trên dữ liệu hiện tại.
Đổi dữ liệu sẽ xóa mốc và lịch sử so sánh.

## 4. Chạy thực nghiệm

Thực nghiệm chạy bằng dòng lệnh, không mở giao diện, để thời gian đo không bị ảnh hưởng bởi Tkinter.

```bash
python experiments.py --case all --runs 30 --mcn 1000 --out results/chinh_thuc
python experiments.py --case 2 --out results/chi_tinh_huong_2
python experiments.py --case all --quick --out results/kiem_tra_nhanh
```

| Tình huống | Nội dung |
| --- | --- |
| 1. Số thành phố nhỏ | n = 8, 10, 12, 14 với cả ba heuristic để kiểm tra chéo. Thêm n = 20 và 25 với h_MST. Mỗi n có 5 bộ dữ liệu và ABC chạy 30 seed trên mỗi bộ |
| 2. Số thành phố tăng dần | Ba seed dữ liệu cho mỗi n trong bản chạy đầy đủ. Với từng seed, mỗi heuristic A\* dừng tăng n khi gặp giới hạn. ABC chạy từ n = 8 tới 200 và luôn ghi cận dưới MST. Khi thiếu nghiệm tối ưu, ghi thêm cận tốt nhất giữa A\* và MST |
| 3. Kiểu phân bố | Đều, theo cụm và vòng tròn. Dùng A\* h_min ở n = 12 và h_MST ở n = 20. Ở n = 50, dữ liệu vòng tròn có tối ưu 2·n·R·sin(π/n) |
| 4. Heuristic và tham số | So sánh ba heuristic và bốn toán tử ABC. Quét riêng SN, limit (có cấu hình tắt trinh sát) và MCN trên dữ liệu đều và vòng tròn. Dữ liệu vòng tròn có mốc tối ưu để tính độ lệch |

Tình huống 2 bản đầy đủ có thể mất vài phút. Có thể mở các hình đã lưu trong `results/chinh_thuc/figures/` khi trình chiếu.

- `caseN.csv` ghi mỗi lần chạy một dòng. Ở tình huống 2, `bound_source` ghi nguồn của cận tốt nhất (`astar` hoặc `mst`) khi chưa biết tối ưu. `lb_mst` và `gap_upper_mst_pct` lần lượt ghi cận dưới MST và cận trên tương ứng của độ lệch cho mọi lượt ABC.
- `caseN_summary.csv` ghi trung bình, độ lệch chuẩn, nhỏ nhất và lớn nhất theo cấu hình. Tình huống 2 gom nhóm thêm theo `bound_source`. `hit_rate` là tỉ lệ chạm tối ưu trong số lượt có mốc tối ưu.
- `case4_convergence.csv`: đường hội tụ trung bình của từng toán tử.
- `figures/*.png`: hình vẽ đọc lại từ CSV.
- `run_info.txt` ghi môi trường, thời điểm, tham số đầu vào, `quick`, `effective_runs`, `effective_mcn` và cấu hình ghi đè theo từng tình huống. `effective_mcn` là MCN mặc định thực dùng. Các giá trị trong phép quét MCN của tình huống 4 được ghi trong `case_options` khi chạy nhanh và trong cột `mcn_set` của CSV ở cả hai chế độ.

Các seed được cố định theo từng tình huống. Kết quả có thể thay đổi khi A\* chạm giới hạn thời gian.
Xóa một cạnh của chu trình TSP tạo thành cây khung, nên trọng số MST là cận dưới của độ dài tối ưu.
`gap_pct` là độ lệch khi biết tối ưu. `gap_upper_pct` là cận trên của độ lệch khi có cận dưới dương.
Trong hình tình huống 2, đường theo MST dùng cùng một mốc ở mọi kích thước. Các điểm theo A\* xuất hiện khi A\* cho cận dưới tốt nhất và chưa chứng minh được tối ưu. Độ lệch thực nằm từ 0% đến cận trên tương ứng. Trong bản chạy đầy đủ, cận trên trung bình theo MST nằm trong khoảng 25,63–85,88% ở các kích thước từ `n = 40` đến `n = 200`.

Hình tình huống 3 dùng cột nhóm trên thang log để so sánh các kiểu phân bố trong từng cấu hình A\*.
Tình huống 4 so sánh ba heuristic trên cùng kích thước dữ liệu.

Trong phép quét `limit` với dữ liệu đều `n = 50`, trung bình 30 lượt là 647,64 khi tắt trinh sát và 659,19 với `limit = 100`. Ở cấu hình `limit = 100`, trinh sát khởi tạo lại trung bình 44,93 nguồn mỗi lượt. Ngưỡng `limit` thấp dẫn tới nhiều lần khởi tạo lại, làm giảm số lượt tiếp tục tìm quanh các tuyến hiện có. Kết quả phụ thuộc vào kiểu dữ liệu. Trên dữ liệu vòng tròn, `limit = 100` chạm tối ưu 30/30 lượt, còn tắt trinh sát chạm tối ưu 29/30 lượt.

Số nút mở rộng và số lần đánh giá hàm mục tiêu có đơn vị riêng. Dùng thời gian và chất lượng tuyến để đối chiếu hai thuật toán.

## 5. Chạy kiểm thử

```bash
python -m unittest discover tests -v
```

| File | Kiểm tra |
| --- | --- |
| `test_tsp.py` | Ví dụ 5 thành phố (19,21 và 15,66), D đối xứng, tuyến hợp lệ, độ lệch %, sinh dữ liệu theo seed, đọc/ghi CSV |
| `test_astar.py` | Bằng duyệt hết với n ≤ 8 cho cả 3 heuristic; h ≤ h\* và tính kiên định trên toàn bộ 2.694 trạng thái của 6 bộ dữ liệu 8 thành phố; không mở lại trạng thái đã đóng; chạy từng bước cho cùng kết quả; cận dưới không vượt tối ưu và không giảm; Dừng; vượt giới hạn |
| `test_abc.py` | 4 toán tử luôn cho tuyến hợp lệ; mượn cạnh đưa đúng cạnh a–b vào tuyến và là một bước 2-opt; ba trường hợp trial và evals; mỗi step() là một chu kỳ đủ 2·SN lần thử; cùng seed cho cùng kết quả; Dừng |
| `test_gui.py` | Tải CSV, so sánh khi mọi điểm trùng nhau, giữ mốc A\*, báo lỗi ghi file, dừng và đóng cửa sổ |
| `test_experiments.py` | Chạy lại ra đúng CSV, độ lệch và cận trên của độ lệch tính đúng chỗ, thống kê đúng |

Giao diện được kiểm tra bằng tay: nhập sai, nút Dừng, đổi thuật toán, So sánh, Lưu, đóng cửa sổ khi đang chạy.

## 6. Thuật toán

### 6.1. Bài toán tìm kiếm (cho A\*)

- **Trạng thái**: (c, V), c là thành phố hiện tại, V là tập thành phố đã đi.
- **Trạng thái đầu**: (start, {start}).
- **Hành động**: đi tới thành phố x chưa có trong V, chi phí d(c, x). Khi đã đi đủ n thành phố, hành động duy nhất là quay về start.
- **Kiểm tra đích**: đã đi đủ n thành phố và đã quay về start.
- **Số trạng thái**: (n − 1)·2^(n−2) + 1. Đây là cận trên của số nút A\* mở rộng.

### 6.2. A\*

- Khung giải thuật bám mã giả UCS của thầy (`fringe`, `closed`, lấy phần tử có chi phí nhỏ nhất), với f = g + h.
- **GRAPH-SEARCH, không mở lại trạng thái đã đóng.** Đúng vì cả ba heuristic đều kiên định (consistent):
  lần đầu một trạng thái được lấy ra thì g của nó đã nhỏ nhất (định lý trong slide Chương 4).
- Ba heuristic, U là tập thành phố chưa đi, s là thành phố xuất phát:
  - **h0** = 0 (A\* trở thành UCS).
  - **h_min**(c, U) = min_{u∈U} d(c, u) + Σ_{u∈U} min_{w∈(U\{u})∪{s}} d(u, w). Đây là heuristic mặc định.
  - **h_MST**(c, U) = trọng số cây khung nhỏ nhất của {c} ∪ U ∪ {s} (thuật toán Prim).
- **Tính chấp nhận được.** h0 bằng 0 và chi phí các cạnh không âm. Với h_min, một tuyến hoàn chỉnh phải rời c và mỗi đỉnh trong U một lần. Chi phí từng cạnh rời ít nhất bằng số hạng tương ứng. Với h_MST, các cạnh của tuyến còn lại nối mọi đỉnh trong {c} ∪ U ∪ {s}, nên trọng số cây khung nhỏ nhất không vượt chi phí các cạnh đó.
- **Tính kiên định.** Xét bước c → x với x thuộc U. Với h_min, số hạng cạnh rời c không vượt d(c, x). Số hạng cạnh rời x ở trạng thái cha cũng không vượt số hạng cạnh rời x ở trạng thái con, vì sau bước đi chỉ còn các đỉnh chưa thăm làm đích ứng viên, hoặc về s nếu đã thăm đủ. Số hạng của các đỉnh khác chỉ có thể tăng khi bỏ x khỏi tập ứng viên. Vậy h_min(c, U) ≤ d(c, x) + h_min(x, U ∖ {x}). Với h_MST, thêm cạnh (c, x) vào cây khung của trạng thái con tạo một đồ thị liên thông phủ các đỉnh của trạng thái cha, suy ra bất đẳng thức tương tự. Cả h_min và h_MST bằng d(c, s) khi chỉ còn bước về s, và bằng 0 ở đích. Với h0, bất đẳng thức kiên định theo ngay từ d(c, x) ≥ 0.
- Ở trạng thái đầu của ví dụ 5 thành phố, h_min = 14,49 và h_MST = 11,66. Tình huống 4 đối chiếu số nút mở rộng của ba heuristic.
- **Cận dưới khi dừng giữa chừng**: LB = f nhỏ nhất trong fringe (sau khi bỏ các phần tử có trạng thái đã đóng).
  LB ≤ độ dài tối ưu vì phần tử nằm trên đường đi tối ưu luôn còn trong fringe với g đúng bằng g\*, và h chấp nhận được.

### 6.3. ABC

ABC giữ trình tự các pha và cơ chế chọn nguồn của mã seminar (`abc_solver.py`). Sau pha ong thợ,
pha ong quan sát duyệt vòng và chấp nhận nguồn `i` nếu số ngẫu nhiên nhỏ hơn
`p_i = 0.1 + 0.9 · fit_i / max(fit)`, cho đến khi đủ `SN` lượt. Sau khi ghi nhớ nghiệm tốt nhất,
pha ong trinh sát thay nguồn có `trial` lớn nhất nếu `trial > limit`, tối đa một nguồn mỗi chu kỳ.

Trong TSP, mỗi nguồn ban đầu là một hoán vị ngẫu nhiên bắt đầu từ thành phố xuất phát, với độ thích nghi
`fit = 1 / (1 + L)` cho độ dài `L` không âm. Bước cập nhật tọa độ liên tục được thay bằng toán tử mượn cạnh
mặc định. Chọn lọc tham lam và ghi nhận chu kỳ cải thiện cùng dùng phép so sánh độ dài ngắn hơn với dung
sai tương đối `1e-12` và dung sai tuyệt đối bằng 0.

**Toán tử mượn cạnh** thay cho công thức cập nhật v_ij = x_ij + φ(x_ij − x_kj) của ABC liên tục:

1. Chọn nguồn láng giềng x_k (k ≠ i) và một thành phố a ngẫu nhiên; b là thành phố đứng sau a trong x_k.
2. Nếu a, b đã kề nhau trong x_i thì không có gì mới để mượn.
3. Ngược lại, đảo đoạn x_i[lo+1 .. hi] (lo, hi là vị trí của a, b). Sau khi đảo, cạnh a–b nằm trong tuyến.

Phép đảo đoạn này là **một bước 2-opt có hướng theo cạnh a–b của x_k**. Với giả thiết **TSP đối xứng**
(d(i, j) = d(j, i), đúng với khoảng cách Euclid), đoạn bị đảo giữ nguyên độ dài, nên độ dài tuyến chỉ thay đổi
ở hai cạnh bị bỏ và hai cạnh được thêm. Tính hợp lệ của nghiệm và việc a, b trở thành kề nhau thì đúng
với mọi ma trận khoảng cách. Chương trình vẫn tính lại cả tuyến nên giá trị đánh giá luôn đúng.

| Trường hợp | Hành động | trial | Số lần đánh giá |
| --- | --- | --- | --- |
| Cạnh a–b đã kề trong x_i | Không tạo nghiệm, không tính độ dài | + 1 | Không tăng |
| Có nghiệm mới nhưng không ngắn hơn hẳn | Giữ x_i | + 1 | + 1 |
| Có nghiệm mới ngắn hơn hẳn | Thay x_i | Về 0 | + 1 |

Ba biến thể khảo sát dùng chung khung ABC, chỉ khác hàm tạo nghiệm: 2-opt ngẫu nhiên, Swap, Insertion.

### 6.4. Chạy từng bước, trạng thái và thời gian

- Mỗi lần `step()` là một đơn vị tiến triển, không phải một lượng việc bằng nhau:
  A\* mở rộng một nút, ABC chạy một chu kỳ hoàn chỉnh. Giao diện gọi `step()` nhiều lần trong một lát
  khoảng 0,05 giây (`run_slice`), rồi cập nhật hình một lần. 0,05 giây là mục tiêu, một lát có thể dài thêm tối đa một lần `step()`.
- Trạng thái kết thúc, không gộp thành một trạng thái "xong" chung:

| status | Ý nghĩa |
| --- | --- |
| `toi_uu` | A\* lấy được nút đích: tuyến đã được chứng minh tối ưu |
| `du_MCN` | ABC đã chạy đủ MCN chu kỳ |
| `vuot_gioi_han` | A\* chạm giới hạn; trường `limit` là `so_nut` hoặc `thoi_gian` |
| `da_dung` | Người dùng bấm Dừng |
| `khong_co_nghiem` | fringe rỗng (không xảy ra với TSP đầy đủ, chỉ để an toàn) |

- **Thời gian chạy** = thời gian khởi tạo bên trong thuật toán + tổng thời gian các lần `step()`,
  đo bằng `time.perf_counter()`. Không tính thời gian sinh dữ liệu, tính ma trận D, vẽ hình, chờ giao diện.
  Giới hạn 30 giây của A\* so với thời gian này. Chạy 1.000 chu kỳ ABC **không** có nghĩa là đã hội tụ:
  hãy xem `last_improve_cycle` (chu kỳ cuối cùng nghiệm tốt nhất được cải thiện).

## 7. Thư viện và kỹ thuật ngoài slide

Không dùng thư viện giải sẵn A\*, ABC hay TSP (không dùng simpleai, networkx, scipy, ortools, python-tsp).

| Thư viện / kỹ thuật | Dùng ở đâu | Ghi chú |
| --- | --- | --- |
| `random`, `math`, `time`, `csv`, `statistics`, `argparse` | Toàn chương trình | Thư viện chuẩn |
| `heapq` | fringe của A\* | Hàng đợi ưu tiên, đúng ý "fringe sắp theo chi phí" của slide; ngoài slide |
| Thuật toán Prim | h_MST | Kiến thức mở rộng, không có trong slide |
| Tập đã đi lưu bằng số nguyên (mỗi bit một thành phố) | Trạng thái A\* | Tiết kiệm bộ nhớ khi fringe có hàng triệu phần tử; heuristic vẫn nhận frozenset |
| Tkinter | Giao diện | Có trong danh sách thư viện giao diện thầy gợi ý |
| Matplotlib | Vẽ hình | Đã dùng trong các buổi thực hành |
| `unittest`, `itertools`, `functools.lru_cache`, `tempfile` | Kiểm thử | Thư viện chuẩn; `itertools.permutations` để duyệt hết, `lru_cache` để tính chi phí thật h\* làm mốc so sánh |

## 8. Phân công

| Thành viên | Module | Kiểm thử |
| --- | --- | --- |
| Nguyễn Ngọc Bích Trân | `data.py`, `tsp.py`, `main.py`, README; tích hợp | `test_tsp.py` |
| Trịnh Minh Đạt | `astar_tsp.py` | `test_astar.py` |
| Trần Thị Ngọc Lan | `abc_tsp.py` | `test_abc.py` |
| Phạm Minh Thư | `experiments.py`, `plots.py` | `test_experiments.py` |
| Nguyễn Thị Bảo Trân | `gui.py` | Kiểm thử giao diện bằng tay |
