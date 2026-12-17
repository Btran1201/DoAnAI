"""Giao diện Tkinter để chạy và so sánh A* với ABC.
Chạy thuật toán theo lát bằng after() để giao diện vẫn phản hồi.
"""
import math
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import data
import experiments
import plots
import tsp
from abc_tsp import ABC_TSP
from astar_tsp import AStarSearch

SLICE_SECONDS = 0.05
GUI_MAX_ASTAR_N = 20
KIND_CHOICES = [("Ngẫu nhiên đều", "uniform"), ("Theo cụm", "cluster"), ("Vòng tròn", "circle")]
HEURISTIC_CHOICES = [("h_min (mặc định)", "h_min"), ("h0 (tương đương UCS)", "h0"),
                     ("h_MST (Prim, kiến thức mở rộng)", "h_mst")]
OPERATOR_CHOICES = [("Mượn cạnh (toán tử chính)", "borrow"), ("2-opt ngẫu nhiên", "2opt"),
                    ("Swap", "swap"), ("Insertion", "insert")]
STATUS_TEXT = {
    "dang_chay": "đang chạy",
    "toi_uu": "tối ưu (đã chứng minh)",
    "du_MCN": "chạy đủ MCN chu kỳ",
    "vuot_gioi_han": "vượt giới hạn",
    "da_dung": "người dùng dừng",
    "khong_co_nghiem": "không có nghiệm",
}
LIMIT_TEXT = {"so_nut": "vượt số nút mở rộng tối đa", "thoi_gian": "vượt thời gian tối đa"}

def run_slice(algo, budget=SLICE_SECONDS):
    """Chạy từng bước đến khi hết ngân sách thời gian hoặc thuật toán kết thúc."""
    t0 = time.perf_counter()
    while not algo.is_done() and time.perf_counter() - t0 < budget:
        algo.step()

def label_of(choices, key):
    return next(label for label, k in choices if k == key)

def key_of(choices, label):
    return next(k for lab, k in choices if lab == label)

def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"

class App(tk.Tk):
    """Cửa sổ nhập dữ liệu, chạy thuật toán và xem kết quả."""

    def __init__(self):
        super().__init__()
        self.title("Ứng dụng thuật toán A* và Artificial Bee Colony cho bài toán người du lịch (TSP)")
        self.geometry("1300x780")
        self.minsize(1100, 680)

        self.cities = []
        self.D = []
        self.data_kind = ""
        self.data_seed = None

        # Trạng thái chạy
        self._algo = None
        self._after_id = None
        self._run_id = 0  # Mã nhận diện lượt chạy của callback.
        self._algo_name = None
        self._algo_desc = ""
        self._queue = []  # Hàng chờ khi so sánh A* với ABC.
        self._comparing = False
        self._astar_reference = None  # Mốc A* tốt nhất trên dữ liệu hiện tại.
        self._runs = []
        self._shown_best_updates = -1
        self._conv_line = None

        self._build_form()
        self._build_right_panel()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._generate_data()

    # Dựng giao diện
    def _build_form(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")

        # Dữ liệu
        box = ttk.LabelFrame(left, text="1. Dữ liệu", padding=6)
        box.pack(fill="x", pady=(0, 6))
        self.n_var = tk.StringVar(value="10")
        self.kind_var = tk.StringVar(value=KIND_CHOICES[0][0])
        self.data_seed_var = tk.StringVar(value="1")
        self._row(box, 0, "Số thành phố n (4–200):",
                  ttk.Spinbox(box, from_=4, to=200, textvariable=self.n_var, width=10))
        self._row(box, 1, "Kiểu phân bố:",
                  ttk.Combobox(box, values=[c[0] for c in KIND_CHOICES], textvariable=self.kind_var,
                               state="readonly", width=17))
        self._row(box, 2, "Seed dữ liệu:",
                  ttk.Spinbox(box, from_=0, to=10 ** 6, textvariable=self.data_seed_var, width=10))
        buttons = ttk.Frame(box)
        buttons.grid(row=3, column=0, columnspan=2, pady=(6, 0), sticky="w")
        self.btn_generate = ttk.Button(buttons, text="Sinh dữ liệu", command=self._generate_data)
        self.btn_load = ttk.Button(buttons, text="Tải CSV...", command=self._load_csv)
        self.btn_save_data = ttk.Button(buttons, text="Lưu dữ liệu...", command=self._save_csv)
        for b in (self.btn_generate, self.btn_load, self.btn_save_data):
            b.pack(side="left", padx=(0, 4))
        self.data_info = ttk.Label(box, text="", foreground="gray")
        self.data_info.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # Thuật toán
        box = ttk.LabelFrame(left, text="2. Thuật toán", padding=6)
        box.pack(fill="x", pady=(0, 6))
        self.algo_var = tk.StringVar(value="astar")
        ttk.Radiobutton(box, text="A*", variable=self.algo_var, value="astar",
                        command=self._update_buttons).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(box, text="ABC (Artificial Bee Colony)", variable=self.algo_var, value="abc",
                        command=self._update_buttons).grid(row=0, column=1, sticky="w")

        # Tham số A*
        box = ttk.LabelFrame(left, text="Tham số A*", padding=6)
        box.pack(fill="x", pady=(0, 6))
        self.heuristic_var = tk.StringVar(value=HEURISTIC_CHOICES[0][0])
        self.max_expanded_var = tk.StringVar(value="200000")
        self.time_limit_var = tk.StringVar(value="30")
        self._row(box, 0, "Heuristic:",
                  ttk.Combobox(box, values=[c[0] for c in HEURISTIC_CHOICES],
                               textvariable=self.heuristic_var, state="readonly", width=28))
        self._row(box, 1, "Số nút mở rộng tối đa:", ttk.Entry(box, textvariable=self.max_expanded_var, width=12))
        self._row(box, 2, "Thời gian tối đa (giây):", ttk.Entry(box, textvariable=self.time_limit_var, width=12))
        self.astar_note = ttk.Label(box, text="", foreground="firebrick", wraplength=330)
        self.astar_note.grid(row=3, column=0, columnspan=2, sticky="w")

        # Tham số ABC
        box = ttk.LabelFrame(left, text="Tham số ABC", padding=6)
        box.pack(fill="x", pady=(0, 6))
        self.operator_var = tk.StringVar(value=OPERATOR_CHOICES[0][0])
        self.sn_var = tk.StringVar(value="20")
        self.limit_var = tk.StringVar(value="100")
        self.mcn_var = tk.StringVar(value="1000")
        self.abc_seed_var = tk.StringVar(value="0")
        self._row(box, 0, "Toán tử:",
                  ttk.Combobox(box, values=[c[0] for c in OPERATOR_CHOICES],
                               textvariable=self.operator_var, state="readonly", width=28))
        self._row(box, 1, "SN (số nguồn thức ăn):", ttk.Spinbox(box, from_=2, to=200, textvariable=self.sn_var, width=10))
        self._row(box, 2, "limit:", ttk.Entry(box, textvariable=self.limit_var, width=12))
        self._row(box, 3, "MCN (1–5000):", ttk.Spinbox(box, from_=1, to=5000, textvariable=self.mcn_var, width=10))
        self._row(box, 4, "Seed ABC:", ttk.Spinbox(box, from_=0, to=10 ** 6, textvariable=self.abc_seed_var, width=10))

        # Nút điều khiển
        box = ttk.Frame(left)
        box.pack(fill="x", pady=(2, 6))
        self.btn_run = ttk.Button(box, text="Chạy", command=self._on_run)
        self.btn_stop = ttk.Button(box, text="Dừng", command=self._on_stop, state="disabled")
        self.btn_compare = ttk.Button(box, text="So sánh A* và ABC", command=self._on_compare)
        self.btn_save = ttk.Button(box, text="Lưu kết quả...", command=self._save_results)
        self.btn_run.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=2)
        self.btn_stop.grid(row=0, column=1, sticky="ew", pady=2)
        self.btn_compare.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=2)
        self.btn_save.grid(row=1, column=1, sticky="ew", pady=2)
        box.columnconfigure(0, weight=1)
        box.columnconfigure(1, weight=1)

        # Tiến độ
        box = ttk.LabelFrame(left, text="Tiến độ", padding=6)
        box.pack(fill="x")
        self.progress_var = tk.StringVar(value="Chưa chạy.")
        ttk.Label(box, textvariable=self.progress_var, wraplength=330, justify="left").pack(anchor="w")

    @staticmethod
    def _row(parent, row, text, widget):
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w", pady=2, padx=(0, 6))
        widget.grid(row=row, column=1, sticky="w", pady=2)

    def _build_right_panel(self):
        right = ttk.Frame(self, padding=(0, 8, 8, 8))
        right.pack(side="left", fill="both", expand=True)

        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)

        # Tab tuyến đường
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Tuyến đường")
        self.fig_tour = Figure(figsize=(8, 4.2))
        self.ax_astar, self.ax_abc = self.fig_tour.subplots(1, 2)
        self.canvas_tour = FigureCanvasTkAgg(self.fig_tour, master=tab)
        self.canvas_tour.get_tk_widget().pack(fill="both", expand=True)

        # Tab hội tụ ABC
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Hội tụ ABC")
        self.fig_conv = Figure(figsize=(8, 4.2))
        self.ax_conv = self.fig_conv.subplots()
        self.canvas_conv = FigureCanvasTkAgg(self.fig_conv, master=tab)
        self.canvas_conv.get_tk_widget().pack(fill="both", expand=True)

        # Tab so sánh
        tab = ttk.Frame(notebook, padding=6)
        notebook.add(tab, text="So sánh")
        columns = ("algo", "config", "status", "length", "ref", "time", "work")
        headings = ("Thuật toán", "Cấu hình", "Trạng thái", "Độ dài", "So với A*", "Thời gian (s)",
                    "Nút / lần đánh giá")
        widths = (70, 260, 170, 90, 200, 95, 130)
        self.table = ttk.Treeview(tab, columns=columns, show="headings", height=12)
        for col, head, width in zip(columns, headings, widths):
            self.table.heading(col, text=head)
            self.table.column(col, width=width, anchor="center")
        self.table.pack(fill="both", expand=True)
        ttk.Label(tab, foreground="gray", wraplength=900, justify="left", text=(
            "\"Độ lệch\" chỉ tính khi A* đạt tối ưu trên cùng dữ liệu. Khi A* dừng giữa chừng, "
            "\"cận trên của độ lệch\" = (L_ABC − LB) / LB × 100%, với LB là cận dưới A* đã chứng minh; "
            "đây không phải độ lệch thực tế. ABC không bao giờ được ghi là tối ưu.")).pack(anchor="w", pady=(6, 0))

        # Kết quả chi tiết
        box = ttk.LabelFrame(right, text="Kết quả", padding=4)
        box.pack(fill="x", pady=(6, 0))
        self.result_text = tk.Text(box, height=9, wrap="word", state="disabled")
        self.result_text.pack(fill="x")

    @staticmethod
    def _get_int(var, name, low, high):
        text = var.get().strip()
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"{name} phải là số nguyên, đang nhập '{text}'.") from None
        if not low <= value <= high:
            raise ValueError(f"{name} phải nằm trong khoảng {low}–{high}, đang là {value}.")
        return value

    @staticmethod
    def _get_float(var, name, low):
        text = var.get().strip().replace(",", ".")
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{name} phải là số, đang nhập '{text}'.") from None
        if not math.isfinite(value) or value <= low:
            raise ValueError(f"{name} phải là số hữu hạn lớn hơn {low}.")
        return value

    def _astar_params(self):
        return {
            "heuristic": key_of(HEURISTIC_CHOICES, self.heuristic_var.get()),
            # Chặn số nút để hạn chế bộ nhớ của fringe.
            "max_expanded": self._get_int(self.max_expanded_var, "Số nút mở rộng tối đa", 1, 1000000),
            "time_limit": self._get_float(self.time_limit_var, "Thời gian tối đa", 0),
        }

    def _abc_params(self):
        return {
            "operator": key_of(OPERATOR_CHOICES, self.operator_var.get()),
            "SN": self._get_int(self.sn_var, "SN", 2, 200),
            "limit": self._get_int(self.limit_var, "limit", 0, 10 ** 9),
            "MCN": self._get_int(self.mcn_var, "MCN", 1, 5000),
            "seed": self._get_int(self.abc_seed_var, "Seed ABC", 0, 10 ** 6),
        }

    def _generate_data(self):
        try:
            n = self._get_int(self.n_var, "Số thành phố n", 4, 200)
            seed = self._get_int(self.data_seed_var, "Seed dữ liệu", 0, 10 ** 6)
            kind = key_of(KIND_CHOICES, self.kind_var.get())
            cities = data.generate_cities(n, kind, seed)
        except ValueError as e:
            messagebox.showerror("Dữ liệu không hợp lệ", str(e))
            return
        self._set_data(cities, kind, seed, f"{n} thành phố, {label_of(KIND_CHOICES, kind).lower()}, seed {seed}")

    def _load_csv(self):
        path = filedialog.askopenfilename(title="Chọn file CSV tọa độ",
                                          filetypes=[("CSV", "*.csv"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            cities = data.load_cities_csv(path)
        except ValueError as e:
            messagebox.showerror("Không đọc được file", str(e))
            return
        if len(cities) > 200:
            messagebox.showerror("Quá nhiều thành phố", "Giao diện chỉ nhận tối đa 200 thành phố.")
            return
        if self._set_data(cities, "file", None, f"{len(cities)} thành phố từ file {os.path.basename(path)}"):
            self.n_var.set(str(len(cities)))

    def _save_csv(self):
        path = filedialog.asksaveasfilename(title="Lưu tọa độ", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            try:
                data.save_cities_csv(self.cities, path)
            except OSError as e:
                messagebox.showerror("Không lưu được dữ liệu", f"{path}\n{e}")

    def _set_data(self, cities, kind, seed, info):
        """Nạp dữ liệu mới và xóa kết quả của bộ dữ liệu cũ."""
        D = tsp.distance_matrix(cities)
        try:
            tsp.validate_distance_matrix(D)
        except ValueError as e:
            messagebox.showerror("Dữ liệu không hợp lệ", str(e))
            return False
        self.cities = cities
        self.D = D
        self.data_kind = kind
        self.data_seed = seed
        self.data_info.config(text=info)
        self._astar_reference = None
        self._runs = []
        for item in self.table.get_children():
            self.table.delete(item)
        plots.plot_tour(self.ax_astar, cities, None, "A*: chưa chạy")
        plots.plot_tour(self.ax_abc, cities, None, "ABC: chưa chạy")
        self.canvas_tour.draw_idle()
        self._reset_convergence()
        self._show_result("")
        self.progress_var.set("Đã có dữ liệu mới. Chọn thuật toán rồi bấm Chạy.")
        self._update_buttons()
        return True

    def _reset_convergence(self):
        self.ax_conv.clear()
        self.ax_conv.set_title("Hội tụ của ABC (độ dài tốt nhất theo chu kỳ)", fontsize=10)
        self._conv_line = None
        self.canvas_conv.draw_idle()


    def _update_buttons(self):
        """Cập nhật các nút và giới hạn số thành phố của A*."""
        running = self._algo is not None
        too_big = len(self.cities) > GUI_MAX_ASTAR_N
        if too_big:
            self.astar_note.config(text=f"A* chỉ chạy khi n ≤ {GUI_MAX_ASTAR_N} (không gian trạng thái "
                                        f"tăng theo 2^n). Với n lớn hãy dùng ABC.")
        else:
            self.astar_note.config(text="")
        run_ok = not running and not (self.algo_var.get() == "astar" and too_big)
        self.btn_run.config(state="normal" if run_ok else "disabled")
        self.btn_compare.config(state="normal" if (not running and not too_big) else "disabled")
        self.btn_stop.config(state="normal" if running else "disabled")
        for b in (self.btn_generate, self.btn_load, self.btn_save, self.btn_save_data):
            b.config(state="disabled" if running else "normal")

    def _on_run(self):
        if self._algo is not None:
            return
        self._comparing = False
        self._start([self.algo_var.get()])

    def _on_compare(self):
        if self._algo is not None:
            return
        self._comparing = True
        self._start(["astar", "abc"])

    def _start(self, names):
        # Kiểm tra tham số của cả lượt chạy trước khi bắt đầu.
        try:
            readers = {"astar": self._astar_params, "abc": self._abc_params}
            params = {name: readers[name]() for name in names}
        except ValueError as e:
            messagebox.showerror("Tham số không hợp lệ", str(e))
            return
        self._queue = [(name, params[name]) for name in names]
        self._next_in_queue()

    def _next_in_queue(self):
        if not self._queue:
            self._algo = None
            self._update_buttons()
            return
        name, p = self._queue.pop(0)
        try:
            if name == "astar":
                algo = AStarSearch(self.D, heuristic=p["heuristic"], max_expanded=p["max_expanded"],
                                   time_limit=p["time_limit"])
            else:
                algo = ABC_TSP(self.D, SN=p["SN"], limit=p["limit"], MCN=p["MCN"],
                               operator=p["operator"], seed=p["seed"])
        except ValueError as e:
            messagebox.showerror("Không chạy được", str(e))
            self._queue = []
            self._algo = None
            self._update_buttons()
            return

        self._run_id += 1
        self._algo = algo
        self._algo_name = name
        self._algo_desc = p["heuristic"] if name == "astar" else p["operator"]
        if name == "abc":
            self._prepare_convergence()
            self._shown_best_updates = -1
        else:
            plots.plot_tour(self.ax_astar, self.cities, None, "A*: đang chạy...")
            self.canvas_tour.draw_idle()
        self._update_buttons()
        self._after_id = self.after(1, self._tick, self._run_id)

    def _tick(self, run_id):
        """Chạy một lát rồi cập nhật tiến độ."""
        if run_id != self._run_id or self._algo is None:
            return  # Bỏ qua callback của lượt cũ.
        self._after_id = None
        run_slice(self._algo, SLICE_SECONDS)
        self._show_progress()
        if self._algo.is_done():
            self._finish_current()
        else:
            self._after_id = self.after(1, self._tick, run_id)

    def _on_stop(self):
        if self._algo is None:
            return
        self._algo.stop()
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self._queue = []  # Hủy các thuật toán còn chờ.
        self._finish_current()

    def _on_close(self):
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self._run_id += 1
        # Hoàn tất lượt vẽ đang chờ trước khi đóng.
        self.update_idletasks()
        self.destroy()


    def _prepare_convergence(self):
        self.ax_conv.clear()
        self.ax_conv.set_title("Hội tụ của ABC (độ dài tốt nhất theo chu kỳ)", fontsize=10)
        self._conv_line = plots.plot_convergence(self.ax_conv, [], label="ABC")
        ref = self._astar_reference
        if ref and ref["status"] == "toi_uu":
            self.ax_conv.axhline(ref["length"], color="tab:green", linestyle="--",
                                 label=f"Tối ưu từ A* = {ref['length']:.2f}")
        elif ref and ref["lower_bound"]:
            self.ax_conv.axhline(ref["lower_bound"], color="tab:gray", linestyle=":",
                                 label=f"Cận dưới từ A* = {ref['lower_bound']:.2f}")
        self.ax_conv.legend(loc="upper right", fontsize=8)
        self.canvas_conv.draw_idle()

    def _show_progress(self):
        p = self._algo.progress()
        if self._algo_name == "astar":
            self.progress_var.set(
                f"A* ({self._algo_desc}): {STATUS_TEXT[p['status']]}\n"
                f"Mở rộng {p['expanded']:,} nút, sinh {p['generated']:,} nút, fringe {p['fringe_size']:,}\n"
                f"Thời gian tính {p['time']:.2f} s, cận dưới hiện tại {fmt(p['lower_bound'])}")
        else:
            self.progress_var.set(
                f"ABC ({self._algo_desc}): {STATUS_TEXT[p['status']]}\n"
                f"Chu kỳ {p['cycles_run']}/{p['mcn_set']}, độ dài tốt nhất {p['best_length']:.2f}\n"
                f"{p['evals']:,} lần đánh giá, cập nhật tốt nhất {p['best_updates']} lần")
            r = self._algo.result()
            plots.update_convergence(self._conv_line, r["history"])
            self.canvas_conv.draw_idle()
            if p["best_updates"] != self._shown_best_updates:  # Chỉ vẽ lại khi tuyến tốt nhất đổi.
                self._shown_best_updates = p["best_updates"]
                plots.plot_tour(self.ax_abc, self.cities, r["tour"], f"ABC: đang chạy, dài {r['length']:.2f}")
                self.canvas_tour.draw_idle()

    @staticmethod
    def _reference_gap(row):
        """Tạo nhãn so sánh từ cùng số liệu xuất ra CSV."""
        gap = row["gap_pct"]
        if gap is not None:
            return (f"độ lệch {gap:.2f}%",
                    f"Độ lệch so với tối ưu của A* ({row['opt_length']:.2f}): {gap:.2f}%.")
        if row["opt_length"] == 0:
            if row["length"] == 0:
                return ("cùng độ dài 0", "ABC và A* cùng đạt độ dài 0. Độ lệch phần trăm không xác định.")
            return ("—", "Độ dài tối ưu bằng 0 nên độ lệch phần trăm không xác định.")
        gap_upper = row["gap_upper_pct"]
        if gap_upper is not None:
            return (f"cận trên {gap_upper:.2f}%",
                    f"CẬN TRÊN của độ lệch: {gap_upper:.2f}% (cận dưới LB = {row['lower_bound']:.2f}).")
        return ("—", "Chưa có mốc A* phù hợp để tính độ lệch phần trăm trên dữ liệu này.")

    def _remember_astar_reference(self, result):
        ref = self._astar_reference
        if result["status"] == "toi_uu":
            self._astar_reference = result
        elif result["lower_bound"] is not None and (
                ref is None or (ref["status"] != "toi_uu" and result["lower_bound"] > ref["lower_bound"])):
            self._astar_reference = result

    def _finish_current(self):
        algo, name = self._algo, self._algo_name
        self._algo = None
        r = algo.result()
        lines = []

        if name == "astar":
            self._remember_astar_reference(r)
            title = f"A* ({r['heuristic']})"
            if r["status"] == "toi_uu":
                plots.plot_tour(self.ax_astar, self.cities, r["tour"],
                                f"A* {r['heuristic']}: tối ưu, dài {r['length']:.2f}")
                lines.append(f"{title}: TỐI ƯU (đã chứng minh). Độ dài {r['length']:.2f}.")
                length_text = f"{r['length']:.2f}"
            else:
                reason = LIMIT_TEXT.get(r["limit"], STATUS_TEXT[r["status"]])
                plots.plot_tour(self.ax_astar, self.cities, None, f"A*: chưa có tuyến ({reason})")
                lines.append(f"{title}: dừng vì {reason}. Chưa có tuyến tối ưu, không vẽ tuyến.")
                if r["lower_bound"]:
                    lines.append(f"Đã chứng minh: độ dài tối ưu ≥ {r['lower_bound']:.2f} (cận dưới LB).")
                else:
                    lines.append("Không đủ căn cứ cho cận dưới.")
                length_text = "—"
            lines.append(f"Mở rộng {r['expanded']:,} nút, sinh {r['generated']:,} nút, "
                         f"fringe lớn nhất {r['max_fringe']:,}, thời gian tính {r['time']:.3f} s.")
            self.table.insert("", "end", values=(
                "A*", f"heuristic {r['heuristic']}", STATUS_TEXT[r["status"]], length_text,
                "—", f"{r['time']:.3f}", f"{r['expanded']:,} nút"))
            self._runs.append(experiments.astar_row("gui", self.data_kind, self.data_seed, r))
        else:
            title = f"ABC ({label_of(OPERATOR_CHOICES, r['operator'])})"
            plots.plot_tour(self.ax_abc, self.cities, r["tour"], f"ABC: dài {r['length']:.2f}")
            plots.update_convergence(self._conv_line, r["history"])
            self.canvas_conv.draw_idle()
            ref = self._astar_reference
            opt = ref["length"] if ref and ref["status"] == "toi_uu" else None
            lb = ref["lower_bound"] if ref and opt is None else None
            row = experiments.abc_row("gui", self.data_kind, self.data_seed, r, opt, lb)
            short, explain = self._reference_gap(row)
            lines.append(f"{title}: {STATUS_TEXT[r['status']]}. Độ dài tốt nhất {r['length']:.2f} "
                         f"(ABC không khẳng định tối ưu).")
            lines.append(f"MCN đã đặt {r['mcn_set']}, chạy thực tế {r['cycles_run']} chu kỳ, "
                         f"{r['evals']:,} lần đánh giá, cập nhật nghiệm tốt nhất {r['best_updates']} lần "
                         f"(lần cuối ở chu kỳ {r['last_improve_cycle']}), trinh sát {r['scouts']} lần, "
                         f"{r['noop']} lần thử không tạo nghiệm mới, thời gian tính {r['time']:.3f} s.")
            lines.append(explain)
            self.table.insert("", "end", values=(
                "ABC", f"{r['operator']}, SN={r['SN']}, limit={r['limit']}, MCN={r['mcn_set']}, seed={r['seed']}",
                STATUS_TEXT[r["status"]], f"{r['length']:.2f}", short, f"{r['time']:.3f}",
                f"{r['evals']:,} lần đánh giá"))
            self._runs.append(row)

        self.canvas_tour.draw_idle()
        self.progress_var.set("Xong: " + lines[0])
        self._append_result("\n".join(lines))

        if self._queue and r["status"] != "da_dung":
            self._next_in_queue()
        else:
            self._queue = []
            self._update_buttons()

    def _show_result(self, text):
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("end", text)
        self.result_text.config(state="disabled")

    def _append_result(self, text):
        self.result_text.config(state="normal")
        if self.result_text.get("1.0", "end").strip():
            self.result_text.insert("end", "\n\n")
        self.result_text.insert("end", text)
        self.result_text.see("end")
        self.result_text.config(state="disabled")


    def _save_results(self):
        if not self._runs:
            messagebox.showinfo("Chưa có kết quả", "Hãy chạy ít nhất một thuật toán trước khi lưu.")
            return
        folder = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
        if not folder:
            return
        files = [
            ("ket_qua_giao_dien.csv", lambda path: experiments.write_csv(self._runs, path)),
            ("du_lieu.csv", lambda path: data.save_cities_csv(self.cities, path)),
            ("tuyen_duong.png", lambda path: self.fig_tour.savefig(path, dpi=150)),
            ("hoi_tu_abc.png", lambda path: self.fig_conv.savefig(path, dpi=150)),
        ]
        written = []
        for name, save in files:
            path = os.path.join(folder, name)
            try:
                save(path)
            except OSError as e:
                saved = "\nĐã lưu: " + ", ".join(written) if written else ""
                messagebox.showerror("Không lưu được kết quả", f"{path}\n{e}{saved}")
                return
            written.append(name)
        messagebox.showinfo("Đã lưu", f"Đã lưu kết quả, dữ liệu và hình vào:\n{folder}")

def main():
    app = App()
    app.mainloop()
if __name__ == "__main__":
    main()