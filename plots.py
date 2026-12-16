"""Vẽ tuyến TSP, đường hội tụ ABC và biểu đồ thực nghiệm từ CSV."""
import csv
import os
import statistics

from matplotlib.figure import Figure

HEURISTIC_LABELS = {"h0": "h0 (UCS)", "h_min": "h_min", "h_mst": "h_MST"}
OPERATOR_LABELS = {"borrow": "Mượn cạnh", "2opt": "2-opt ngẫu nhiên", "swap": "Swap", "insert": "Insertion"}
KIND_LABELS = {"uniform": "Đều", "cluster": "Theo cụm", "circle": "Vòng tròn"}
NO_SCOUT_LIMIT = 10 ** 9  # Giá trị dùng để tắt trinh sát.
ERROR_BAR_NOTE = "Thanh sai số biểu thị ± độ lệch chuẩn, cắt tại 0."

def plot_tour(ax, cities, tour=None, title=""):
    """Vẽ các thành phố, đánh dấu điểm xuất phát và khép kín tuyến nếu có."""
    ax.clear()
    if cities:
        xs = [c[0] for c in cities]
        ys = [c[1] for c in cities]
        if tour:
            path = list(tour) + [tour[0]]
            ax.plot([xs[i] for i in path], [ys[i] for i in path], "-", color="tab:blue",
                    linewidth=1.2, zorder=1)
        ax.scatter(xs, ys, s=18, color="tab:gray", zorder=2)
        ax.scatter([xs[0]], [ys[0]], s=70, marker="*", color="tab:red", zorder=3,
                   label="Thành phố 0 (xuất phát)")
        if len(cities) <= 20:
            for i, (x, y) in enumerate(cities):
                ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.legend(loc="best", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")

def plot_convergence(ax, history, label=""):
    """Tạo đường hội tụ để cập nhật theo chu kỳ."""
    line, = ax.plot(range(1, len(history) + 1), history, color="tab:orange", label=label)
    ax.set_xlabel("Chu kỳ")
    ax.set_ylabel("Độ dài tuyến tốt nhất")
    if label:
        ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    return line

def update_convergence(line, history):
    """Cập nhật đường hội tụ hiện có."""
    line.set_data(range(1, len(history) + 1), history)
    ax = line.axes
    ax.relim()
    ax.autoscale_view()

def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def _num(value):
    return float(value) if value not in ("", None) else None

def _mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)

def _nonnegative_yerr(means, stds):
    """Khoảng sai số phía dưới dừng ở 0, phía trên giữ nguyên độ lệch chuẩn."""
    return [[min(std, max(0.0, mean)) for mean, std in zip(means, stds)], stds]

def _save(fig, out_dir, name, saved, *, note=None):
    path = os.path.join(out_dir, name)
    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    fig.savefig(path, dpi=150)
    saved.append(path)

def make_case_figures(csv_path, out_dir):
    """Đọc CSV thực nghiệm và trả về danh sách hình đã lưu."""
    os.makedirs(out_dir, exist_ok=True)
    rows = _read_csv(csv_path)
    saved = []
    cases = {r["case"] for r in rows}
    if "1" in cases:
        _figures_case1([r for r in rows if r["case"] == "1"], out_dir, saved)
    if "2" in cases:
        _figures_case2([r for r in rows if r["case"] == "2"], out_dir, saved)
    if "3" in cases:
        _figures_case3([r for r in rows if r["case"] == "3"], out_dir, saved)
    if any(c.startswith("4") for c in cases):
        _figures_case4([r for r in rows if r["case"].startswith("4")], out_dir, saved)
        conv_path = os.path.join(os.path.dirname(csv_path), "case4_convergence.csv")
        if os.path.exists(conv_path):
            _figure_convergence(_read_csv(conv_path), out_dir, saved)
    return saved

def _figures_case1(rows, out_dir, saved):
    ns = sorted({int(r["n"]) for r in rows})
    abc = [r for r in rows if r["algorithm"] == "abc"]

    fig = Figure(figsize=(12, 3.6))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    means, stds, hits = [], [], []
    for n in ns:
        gaps = [_num(r["gap_pct"]) for r in abc if int(r["n"]) == n]
        m, s = _mean_std(gaps)
        means.append(m)
        stds.append(s)
        known = [g for g in gaps if g is not None]
        hits.append(100.0 * sum(1 for g in known if g <= 1e-9) / len(known) if known else None)
    labels = [str(n) for n in ns]
    known_indices = [i for i, value in enumerate(means) if value is not None]
    known_means = [means[i] for i in known_indices]
    known_stds = [stds[i] for i in known_indices]
    points, _, _ = ax1.errorbar(known_indices, known_means, yerr=_nonnegative_yerr(known_means, known_stds),
                                fmt="o", capsize=4, color="tab:orange")
    points.set_clip_on(False)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("Số thành phố n")
    ax1.set_ylabel("Độ lệch so với tối ưu (%)")
    ax1.set_title("ABC: độ lệch trung bình", fontsize=10)
    ax2.bar(known_indices, [hits[i] for i in known_indices], color="tab:green")
    ax2.set_xlabel("Số thành phố n")
    ax2.set_ylabel("Tỉ lệ chạm tối ưu (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("ABC: tỉ lệ lần chạy đạt đúng tối ưu", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(ns)), labels)
        ax.set_xlim(-0.5, len(ns) - 0.5)
        for i, value in enumerate(means):
            if value is None:
                ax.annotate("—", (i, 0), xytext=(0, 3), textcoords="offset points", ha="center")
    stats = [_mean_std([_num(r["last_improve_cycle"]) for r in abc if int(r["n"]) == n]) for n in ns]
    cycle_means = [mean or 0.0 for mean, _ in stats]
    cycle_stds = [std or 0.0 for _, std in stats]
    ax3.bar(labels, cycle_means, yerr=_nonnegative_yerr(cycle_means, cycle_stds),
            capsize=4, color="tab:purple")
    ax3.set_xlabel("Số thành phố n")
    ax3.set_ylabel("Chu kỳ cải thiện cuối (trung bình)")
    ax3.set_title("ABC: nghiệm tốt nhất ngừng cải thiện ở chu kỳ", fontsize=10)
    _save(fig, out_dir, "case1_abc_gap.png", saved, note=ERROR_BAR_NOTE)

    fig = Figure(figsize=(9, 3.6))
    ax1, ax2 = fig.subplots(1, 2)
    for h, label in HEURISTIC_LABELS.items():
        pts = [(n, _mean_std([_num(r["time"]) for r in rows
                              if r["algorithm"] == "astar" and r["heuristic"] == h and int(r["n"]) == n])[0])
               for n in ns]
        pts = [(n, t) for n, t in pts if t is not None]
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"A* {label}")
    abc_t = [(n, _mean_std([_num(r["time"]) for r in abc if int(r["n"]) == n])[0]) for n in ns]
    ax1.plot([p[0] for p in abc_t], [p[1] for p in abc_t], "s--", label="ABC (mượn cạnh)")
    ax1.set_yscale("log")
    ax1.set_xticks(ns)
    ax1.set_xlabel("Số thành phố n")
    ax1.set_ylabel("Thời gian trung bình (giây, thang log)")
    ax1.set_title("Thời gian chạy", fontsize=10)
    ax1.legend(fontsize=8)
    for h, label in HEURISTIC_LABELS.items():
        pts = [(n, _mean_std([_num(r["expanded"]) for r in rows
                              if r["algorithm"] == "astar" and r["heuristic"] == h and int(r["n"]) == n])[0])
               for n in ns]
        pts = [(n, e) for n, e in pts if e is not None]
        if pts:
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"A* {label}")
    ax2.set_yscale("log")
    ax2.set_xticks(ns)
    ax2.set_xlabel("Số thành phố n")
    ax2.set_ylabel("Số nút mở rộng trung bình (thang log)")
    ax2.set_title("A*: số nút mở rộng", fontsize=10)
    ax2.legend(fontsize=8)
    _save(fig, out_dir, "case1_time_expanded.png", saved)

def _figures_case2(rows, out_dir, saved):
    fig = Figure(figsize=(14, 3.8))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    for h, label in HEURISTIC_LABELS.items():
        hr = [r for r in rows if r["algorithm"] == "astar" and r["heuristic"] == h]
        sizes = sorted({int(r["n"]) for r in hr})
        if not sizes:
            continue
        times = [_mean_std([_num(r["time"]) for r in hr if int(r["n"]) == n])[0] for n in sizes]
        line, = ax1.plot(sizes, times, "o-", label=f"A* {label}")
        limited = {int(r["n"]) for r in hr if r["status"] != "toi_uu"}
        if limited:
            ax1.scatter([n for n in sizes if n in limited], [t for n, t in zip(sizes, times) if n in limited], s=90,
                        facecolors="none", edgecolors=line.get_color())
    abc = [r for r in rows if r["algorithm"] == "abc"]
    ns = sorted({int(r["n"]) for r in abc})
    ax1.plot(ns, [_mean_std([_num(r["time"]) for r in abc if int(r["n"]) == n])[0] for n in ns],
             "s--", label="ABC (mượn cạnh)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Số thành phố n (thang log)")
    ax1.set_ylabel("Thời gian (giây, thang log)")
    ax1.set_title("Thời gian trung bình\n(Vòng tròn rỗng: có lượt A* vượt giới hạn)", fontsize=10)
    ax1.legend(fontsize=8)
    evals = [_mean_std([_num(r["evals"]) for r in abc if int(r["n"]) == n])[0] for n in ns]
    ax2.plot(ns, evals, "s-", color="tab:purple")
    ax2.set_xscale("log")
    ax2.set_xlabel("Số thành phố n (thang log)")
    ax2.set_ylabel("Số lần đánh giá trung bình")
    ax2.set_title("ABC: số lần đánh giá hàm mục tiêu", fontsize=10)
    gaps = {n: {"exact": [], "mst": [], "astar": []} for n in ns}
    for row in abc:
        values = gaps[int(row["n"])]
        source = row.get("bound_source")
        values["exact"].append(_num(row["gap_pct"]))
        mst_gap = row.get("gap_upper_mst_pct")
        # Dùng cận đã chọn khi đọc CSV cũ.
        if mst_gap in (None, "") and source == "mst":
            mst_gap = row["gap_upper_pct"]
        values["mst"].append(_num(mst_gap))
        if source == "astar":
            values["astar"].append(_num(row["gap_upper_pct"]))
    for source, style, label in (("exact", "o-", "Độ lệch so với tối ưu"),
                                 ("mst", "s-", "Cận trên theo MST (cận lỏng)"),
                                 ("astar", "^", "Cận trên theo A*")):
        means = [_mean_std(gaps[n][source])[0] for n in ns]
        if any(value is not None for value in means):
            ax3.plot(ns, means, style, label=label)
    ax3.set_xscale("log")
    ax3.set_xlabel("Số thành phố n (thang log)")
    ax3.set_ylabel("Phần trăm trung bình")
    ax3.set_title("ABC: chất lượng tuyến", fontsize=10)
    if ax3.lines:
        ax3.legend(fontsize=8)
    _save(fig, out_dir, "case2_scaling.png", saved)

def _figures_case3(rows, out_dir, saved):
    kinds = [k for k in KIND_LABELS if any(r["kind"] == k for r in rows)]
    abc = [r for r in rows if r["algorithm"] == "abc"]
    astar = [r for r in rows if r["algorithm"] == "astar"]
    sizes = sorted({int(r["n"]) for r in rows})
    fig = Figure(figsize=(9, 3.6))
    ax1, ax2 = fig.subplots(1, 2)
    for index, kind in enumerate(kinds):
        means, stds = zip(*(_mean_std([_num(r["gap_pct"]) for r in abc
                                       if r["kind"] == kind and int(r["n"]) == n]) for n in sizes))
        available = [i for i, value in enumerate(means) if value is not None]
        if available:
            offset = (index - (len(kinds) - 1) / 2) * 0.15
            known_means = [means[i] for i in available]
            known_stds = [stds[i] for i in available]
            points, _, _ = ax1.errorbar([i + offset for i in available], known_means,
                                        yerr=_nonnegative_yerr(known_means, known_stds), fmt="o", capsize=4,
                                        label=KIND_LABELS[kind])
            points.set_clip_on(False)
    ax1.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax1.set_xlim(-0.5, len(sizes) - 0.5)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("Số thành phố n")
    ax1.set_ylabel("Độ lệch so với tối ưu (%)")
    ax1.set_title("ABC: độ lệch theo kiểu phân bố", fontsize=10)
    if ax1.lines:
        ax1.legend(fontsize=8)
    configs = [(h, n) for h in HEURISTIC_LABELS
               for n in sorted({int(r["n"]) for r in astar if r["heuristic"] == h})]
    if configs:
        width = 0.8 / len(configs)
        for index, (heuristic, n) in enumerate(configs):
            matching = [r for r in astar if r["heuristic"] == heuristic and int(r["n"]) == n]
            stats = [(i, _mean_std([_num(r["expanded"]) for r in matching if r["kind"] == kind])[0])
                     for i, kind in enumerate(kinds)]
            points = [(i, mean) for i, mean in stats if mean is not None and mean > 0]
            if points:
                offset = (index - (len(configs) - 1) / 2) * width
                ax2.bar([i + offset for i, _ in points], [mean for _, mean in points], width,
                        label=f"{HEURISTIC_LABELS[heuristic]}, n = {n}", log=True)
        ax2.set_xticks(range(len(kinds)), [KIND_LABELS[k] for k in kinds])
    ax2.set_ylabel("Số nút mở rộng trung bình (thang log)")
    ax2.set_title("A*: số nút theo kiểu phân bố", fontsize=10)
    if ax2.containers:
        ax2.set_ylim(bottom=1)
        ax2.legend(fontsize=8)
    _save(fig, out_dir, "case3_distribution.png", saved, note=ERROR_BAR_NOTE)

def _figures_case4(rows, out_dir, saved):
    # So sánh heuristic.
    hr = [r for r in rows if r["case"] == "4-heuristic"]
    if hr:
        ns = sorted({int(r["n"]) for r in hr})
        fig = Figure(figsize=(6, 3.6))
        ax = fig.subplots()
        width = 0.8 / len(HEURISTIC_LABELS)
        for i, (h, label) in enumerate(HEURISTIC_LABELS.items()):
            vals = [_mean_std([_num(r["expanded"]) for r in hr if r["heuristic"] == h and int(r["n"]) == n])[0] or 0
                    for n in ns]
            ax.bar([j + i * width for j in range(len(ns))], vals, width, label=label)
        ax.set_xticks([j + width for j in range(len(ns))])
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_yscale("log")
        ax.set_xlabel("Số thành phố n")
        ax.set_ylabel("Số nút mở rộng trung bình (thang log)")
        ax.set_title("A*: so sánh ba heuristic trên cùng bộ dữ liệu", fontsize=10)
        ax.legend(fontsize=8)
        _save(fig, out_dir, "case4_heuristic.png", saved)

    # So sánh toán tử.
    orow = [r for r in rows if r["case"] == "4-toan_tu"]
    if orow:
        kinds = [k for k in KIND_LABELS if any(r["kind"] == k for r in orow)]
        fig = Figure(figsize=(4.5 * len(kinds), 3.6))
        axes = fig.subplots(1, len(kinds), squeeze=False)[0]
        for ax, k in zip(axes, kinds):
            ops = [o for o in OPERATOR_LABELS if any(r["operator"] == o and r["kind"] == k for r in orow)]
            known_opt = any(r["gap_pct"] for r in orow if r["kind"] == k)
            field = "gap_pct" if known_opt else "length"
            stats = [_mean_std([_num(r[field]) for r in orow if r["kind"] == k and r["operator"] == o])
                     for o in ops]
            means, stds = zip(*stats)
            ax.bar([OPERATOR_LABELS[o] for o in ops], means, yerr=_nonnegative_yerr(means, stds),
                   capsize=4, color="tab:orange")
            ax.set_ylabel("Độ lệch so với tối ưu (%)" if known_opt else "Độ dài tuyến trung bình")
            ax.set_title(f"Toán tử ABC, dữ liệu {KIND_LABELS[k].lower()}", fontsize=10)
            ax.tick_params(axis="x", labelsize=8)
        _save(fig, out_dir, "case4_operator.png", saved, note=ERROR_BAR_NOTE)

    # Quét tham số ABC.
    sweeps = [("4-SN", "SN", "SN"), ("4-limit", "limit", "limit"), ("4-MCN", "mcn_set", "MCN")]
    sweeps = [s for s in sweeps if any(r["case"] == s[0] for r in rows)]
    if sweeps:
        sweep_cases = {case for case, _, _ in sweeps}
        kinds = [k for k in KIND_LABELS if any(r["kind"] == k and r["case"] in sweep_cases for r in rows)]
        fig = Figure(figsize=(4 * len(sweeps), 3.3 * len(kinds)))
        axes = fig.subplots(len(kinds), len(sweeps), squeeze=False)
        for kind, axes_row in zip(kinds, axes):
            for ax, (case, col, label) in zip(axes_row, sweeps):
                sr = [r for r in rows if r["case"] == case and r["kind"] == kind]
                if not sr:
                    ax.set_visible(False)
                    continue
                field = "gap_pct" if any(_num(r["gap_pct"]) is not None for r in sr) else "length"
                values = sorted({int(r[col]) for r in sr})
                stats = [_mean_std([_num(r[field]) for r in sr if int(r[col]) == v]) for v in values]
                names = ["không" if (col == "limit" and v >= NO_SCOUT_LIMIT) else str(v) for v in values]
                means, stds = zip(*stats)
                points, _, _ = ax.errorbar(names, means, yerr=_nonnegative_yerr(means, stds), fmt="o-", capsize=4)
                if field == "gap_pct":
                    ax.set_ylim(bottom=0)
                    points.set_clip_on(False)
                ax.set_xlabel(label + (" (\"không\" = không trinh sát)" if col == "limit" else ""))
                ax.set_ylabel("Độ lệch trung bình (%)" if field == "gap_pct" else "Độ dài trung bình")
                ax.set_title(f"ABC: {KIND_LABELS[kind].lower()}, thay đổi {label}", fontsize=10)
        _save(fig, out_dir, "case4_parameters.png", saved, note=ERROR_BAR_NOTE)

def _figure_convergence(rows, out_dir, saved):
    kinds = [k for k in KIND_LABELS if any(r["kind"] == k for r in rows)]
    fig = Figure(figsize=(4.5 * len(kinds), 3.6))
    axes = fig.subplots(1, len(kinds), squeeze=False)[0]
    for ax, k in zip(axes, kinds):
        for op, label in OPERATOR_LABELS.items():
            pts = [r for r in rows if r["kind"] == k and r["operator"] == op]
            if pts:
                ax.plot([int(r["cycle"]) for r in pts], [float(r["mean_best"]) for r in pts], label=label)
        ax.set_xlabel("Chu kỳ")
        ax.set_ylabel("Độ dài tốt nhất (trung bình các seed)")
        ax.set_title(f"Hội tụ của ABC, dữ liệu {KIND_LABELS[k].lower()}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "case4_convergence.png", saved)