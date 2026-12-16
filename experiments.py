"""Chạy bốn tình huống thực nghiệm TSP và xuất CSV cùng biểu đồ.
Dùng --quick để chạy thử với cấu hình rút gọn.
"""
import argparse
import csv
import datetime
import os
import platform
import statistics
import sys

from abc_tsp import ABC_TSP, OPERATORS
from astar_tsp import HEURISTICS, astar_tsp, prim_mst_weight
from data import CIRCLE_RADIUS_RATIO, circle_optimal_length, generate_cities
from tsp import distance_matrix, gap_percent, is_valid_tour

CSV_COLUMNS = [
    "case", "n", "kind", "data_seed", "algorithm", "heuristic", "operator", "SN", "limit",
    "mcn_set", "run_seed", "status", "length", "opt_length", "gap_pct", "lower_bound",
    "gap_upper_pct", "bound_source", "expanded", "evals", "cycles_run", "last_improve_cycle", "scouts", "noop",
    "time", "lb_mst", "gap_upper_mst_pct",
]

# Gom nhóm theo cấu hình, bỏ qua seed.
GROUP_COLUMNS = ["case", "n", "kind", "algorithm", "heuristic", "operator", "SN", "limit", "mcn_set",
                 "bound_source"]

SUMMARY_FIELDS = ["length", "gap_pct", "gap_upper_pct", "lb_mst", "gap_upper_mst_pct", "time", "expanded", "evals",
                  "cycles_run", "last_improve_cycle", "scouts", "noop"]

# Đặt limit rất lớn để tắt trinh sát.
NO_SCOUT_LIMIT = 10 ** 9
DEFAULT_SN = 20
DEFAULT_LIMIT = 100
DEFAULT_OPERATOR = "borrow"
DEFAULT_HEURISTIC = "h_min"
MAX_EXPANDED = 200000
TIME_LIMIT = 30.0
SIZE = 100.0

def astar_row(case, kind, data_seed, r):
    return {
        "case": case, "n": r["n"], "kind": kind, "data_seed": data_seed,
        "algorithm": "astar", "heuristic": r["heuristic"],
        "status": r["status"], "length": r["length"],
        "opt_length": r["length"] if r["status"] == "toi_uu" else None,
        "lower_bound": r["lower_bound"], "expanded": r["expanded"], "time": r["time"],
    }

def abc_row(case, kind, data_seed, r, opt_length=None, lower_bound=None):
    """Tạo dòng ABC với độ lệch chính xác hoặc cận trên của độ lệch."""
    gap = gap_percent(r["length"], opt_length)
    if gap is not None and abs(gap) < 1e-9:
        gap = 0.0  # Bỏ sai số làm tròn gần 0.
    gap_upper = gap_percent(r["length"], lower_bound) if opt_length is None else None
    return {
        "case": case, "n": r["n"], "kind": kind, "data_seed": data_seed,
        "algorithm": "abc", "operator": r["operator"], "SN": r["SN"], "limit": r["limit"],
        "mcn_set": r["mcn_set"], "run_seed": r["seed"], "status": r["status"],
        "length": r["length"], "opt_length": opt_length, "gap_pct": gap,
        "lower_bound": lower_bound if opt_length is None else None, "gap_upper_pct": gap_upper,
        "evals": r["evals"], "cycles_run": r["cycles_run"],
        "last_improve_cycle": r["last_improve_cycle"], "scouts": r["scouts"], "noop": r["noop"],
        "time": r["time"],
    }

def make_data(n, kind, data_seed):
    cities = generate_cities(n, kind, data_seed, size=SIZE)
    return distance_matrix(cities)

def run_astar_all(D, n, case, kind, data_seed, heuristics=tuple(HEURISTICS)):
    """Chạy và kiểm tra chéo các heuristic A* trên cùng dữ liệu.
    Trả về các dòng kết quả cùng độ dài tối ưu hoặc cận dưới tốt nhất.
    """
    rows, optimal, bounds = [], [], []
    for name in heuristics:
        r = astar_tsp(D, name, max_expanded=MAX_EXPANDED, time_limit=TIME_LIMIT)
        rows.append(astar_row(case, kind, data_seed, r))
        if r["status"] == "toi_uu":
            if not is_valid_tour(r["tour"], n):
                raise RuntimeError(f"A* ({name}) trả tuyến không hợp lệ")
            optimal.append(r["length"])
        elif r["lower_bound"] is not None:
            bounds.append(r["lower_bound"])
    if optimal and max(optimal) - min(optimal) > 1e-6:
        raise RuntimeError(f"Kiểm tra chéo thất bại: các heuristic cho độ dài khác nhau {optimal}")
    opt = optimal[0] if optimal else None
    lb = max(bounds) if (bounds and opt is None) else None
    return rows, opt, lb

def run_abc_seeds(D, runs, mcn, SN=DEFAULT_SN, limit=DEFAULT_LIMIT, operator=DEFAULT_OPERATOR):
    """Chạy ABC với các seed từ 0 đến runs - 1."""
    results = []
    for seed in range(runs):
        r = ABC_TSP(D, SN=SN, limit=limit, MCN=mcn, operator=operator, seed=seed).run()
        if not is_valid_tour(r["tour"], len(D)):
            raise RuntimeError("ABC trả tuyến không hợp lệ")
        results.append(r)
    return results

def log(msg):
    print(msg, flush=True)

def case1_small(runs=30, mcn=1000, n_list=(8, 10, 12, 14, 20, 25), data_seeds=(1, 2, 3, 4, 5)):
    """Tình huống 1 so sánh A* và ABC trên dữ liệu nhỏ."""
    rows = []
    for n in n_list:
        heuristics = tuple(HEURISTICS) if n <= 14 else ("h_mst",)
        for ds in data_seeds:
            D = make_data(n, "uniform", ds)
            a_rows, opt, lb = run_astar_all(D, n, "1", "uniform", ds, heuristics=heuristics)
            rows += a_rows
            for r in run_abc_seeds(D, runs, mcn):
                rows.append(abc_row("1", "uniform", ds, r, opt, lb))
            log(f"  [1] n={n} bộ {ds}: tối ưu = {opt}")
    return rows

def case2_scaling(runs=30, mcn=1000, astar_n=(8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 50),
                  abc_n=(8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 50, 100, 200), data_seed=1,
                  *, data_seeds=None):
    """Tình huống 2 khảo sát ảnh hưởng của số thành phố.
    Mỗi heuristic A* dừng tăng n khi chạm giới hạn.
    """
    rows = []
    seeds = (data_seed,) if data_seeds is None else data_seeds
    for ds in seeds:
        rows.extend(_scaling_for_seed(runs, mcn, astar_n, abc_n, ds))
    return rows

def _scaling_for_seed(runs, mcn, astar_n, abc_n, data_seed):
    rows = []
    reference = {}  # Mốc A* theo số thành phố.
    for name in HEURISTICS:
        for n in astar_n:
            D = make_data(n, "uniform", data_seed)
            r = astar_tsp(D, name, max_expanded=MAX_EXPANDED, time_limit=TIME_LIMIT)
            rows.append(astar_row("2", "uniform", data_seed, r))
            opt, lb = reference.get(n, (None, None))
            if r["status"] == "toi_uu":
                if opt is not None and abs(opt - r["length"]) > 1e-6:
                    raise RuntimeError("Kiểm tra chéo thất bại ở tình huống 2")
                opt = r["length"]
            elif r["lower_bound"] is not None:
                lb = r["lower_bound"] if lb is None else max(lb, r["lower_bound"])
            reference[n] = (opt, lb)
            log(f"  [2] A* {name} n={n}, bộ {data_seed}: {r['status']}, {r['expanded']} nút, {r['time']:.2f} s")
            if r["status"] != "toi_uu":
                # Dừng thử n lớn hơn sau khi chạm giới hạn.
                break
    for n in abc_n:
        D = make_data(n, "uniform", data_seed)
        opt, lb = reference.get(n, (None, None))
        mst_bound = prim_mst_weight(range(n), D)
        source = None
        if opt is None:
            if lb is not None and lb >= mst_bound:
                source = "astar"
            else:
                lb, source = mst_bound, "mst"
        for r in run_abc_seeds(D, runs, mcn):
            row = abc_row("2", "uniform", data_seed, r, opt, lb)
            row["bound_source"] = source
            row["lb_mst"] = mst_bound
            row["gap_upper_mst_pct"] = gap_percent(r["length"], mst_bound)
            rows.append(row)
        log(f"  [2] ABC n={n}, bộ {data_seed}: xong {runs} lần chạy")
    return rows

def case3_distribution(runs=30, mcn=1000, kinds=("uniform", "cluster", "circle"),
                       data_seeds=(1, 2, 3, 4, 5), small_n=12, large_n=50, *, medium_n=20):
    """Tình huống 3 khảo sát ảnh hưởng của kiểu phân bố."""
    rows = []
    for kind in kinds:
        for ds in data_seeds:
            benchmarks = [(small_n, DEFAULT_HEURISTIC)]
            if medium_n is not None and small_n < medium_n < large_n:
                benchmarks.append((medium_n, "h_mst"))
            for n, heuristic in benchmarks:
                D = make_data(n, kind, ds)
                a_rows, opt, lb = run_astar_all(D, n, "3", kind, ds, heuristics=(heuristic,))
                rows += a_rows
                for r in run_abc_seeds(D, runs, mcn):
                    rows.append(abc_row("3", kind, ds, r, opt, lb))
            # Ở n lớn, chỉ vòng tròn có tối ưu biết trước.
            D = make_data(large_n, kind, ds)
            opt = circle_optimal_length(large_n, CIRCLE_RADIUS_RATIO * SIZE) if kind == "circle" else None
            for r in run_abc_seeds(D, runs, mcn):
                rows.append(abc_row("3", kind, ds, r, opt))
            log(f"  [3] {kind} bộ {ds}: xong")
    return rows

def case4_parameters(runs=30, mcn=1000, astar_n=(8, 10, 12), astar_seeds=(1, 2, 3, 4, 5),
                     abc_n=50, sn_values=(10, 20, 40), limit_values=(10, 50, 100, 200, NO_SCOUT_LIMIT),
                     mcn_values=(300, 1000, 3000), convergence=None):
    """Tình huống 4 so sánh heuristic, toán tử và từng tham số ABC.
    Nếu có convergence, ghi thêm đường hội tụ trung bình.
    """
    rows = []
    # So sánh ba heuristic.
    for n in astar_n:
        for ds in astar_seeds:
            a_rows, _, _ = run_astar_all(make_data(n, "uniform", ds), n, "4-heuristic", "uniform", ds)
            rows += a_rows
    log("  [4] xong phần heuristic")

    # So sánh bốn toán tử ABC với cùng tham số và seed.
    for kind in ("uniform", "circle"):
        D = make_data(abc_n, kind, 1)
        opt = circle_optimal_length(abc_n, CIRCLE_RADIUS_RATIO * SIZE) if kind == "circle" else None
        for op in OPERATORS:
            results = run_abc_seeds(D, runs, mcn, operator=op)
            for r in results:
                rows.append(abc_row("4-toan_tu", kind, 1, r, opt))
            if convergence is not None:
                for c in range(len(results[0]["history"])):
                    mean_best = statistics.mean(r["history"][c] for r in results)
                    convergence.append({"kind": kind, "operator": op, "cycle": c + 1,
                                        "mean_best": mean_best})
    log("  [4] xong phần toán tử")

    # Quét từng tham số ABC.
    for kind in ("uniform", "circle"):
        D = make_data(abc_n, kind, 1)
        opt = circle_optimal_length(abc_n, CIRCLE_RADIUS_RATIO * SIZE) if kind == "circle" else None
        for SN in sn_values:
            for r in run_abc_seeds(D, runs, mcn, SN=SN):
                rows.append(abc_row("4-SN", kind, 1, r, opt))
        for limit in limit_values:
            for r in run_abc_seeds(D, runs, mcn, limit=limit):
                rows.append(abc_row("4-limit", kind, 1, r, opt))
        for m in mcn_values:
            for r in run_abc_seeds(D, runs, m):
                rows.append(abc_row("4-MCN", kind, 1, r, opt))
    log("  [4] xong phần quét tham số")
    return rows

def summarize(rows, group_by=GROUP_COLUMNS):
    """Tính thống kê theo cấu hình và tỉ lệ chạm tối ưu khi có mốc."""
    groups = {}
    for row in rows:
        key = tuple(row.get(c) for c in group_by)
        groups.setdefault(key, []).append(row)

    summary = []
    for key, items in groups.items():
        out = dict(zip(group_by, key))
        out["count"] = len(items)
        for field in SUMMARY_FIELDS:
            values = [r[field] for r in items if r.get(field) is not None]
            if values:
                out[field + "_mean"] = statistics.mean(values)
                out[field + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
                out[field + "_min"] = min(values)
                out[field + "_max"] = max(values)
            else:
                for suffix in ("_mean", "_std", "_min", "_max"):
                    out[field + suffix] = None
        gaps = [r["gap_pct"] for r in items if r.get("gap_pct") is not None]
        out["hit_rate"] = sum(1 for g in gaps if g <= 1e-9) / len(gaps) if gaps else None
        summary.append(out)
    return summary

def write_csv(rows, path, columns=None):
    """Ghi các dòng ra CSV, để trống ô có giá trị None."""
    if columns is None:
        # Bảng thống kê dùng bộ cột riêng.
        if not rows or all(set(r) <= set(CSV_COLUMNS) for r in rows):
            columns = CSV_COLUMNS
        else:
            columns = list(rows[0])
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else row.get(c) for c in columns])

def write_run_info(out_dir, args, *, runs, mcn, case_options):
    with open(os.path.join(out_dir, "run_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"Thời điểm: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"Python: {sys.version.split()[0]}\n")
        f.write(f"Hệ điều hành: {platform.platform()}\n")
        f.write(f"Bộ xử lý: {platform.processor() or platform.machine()}\n")
        f.write(f"Tham số: {vars(args)}\n")
        f.write(f"quick={args.quick}\neffective_runs={runs}\neffective_mcn={mcn}\n")
        f.write(f"case_options={case_options}\n")

def print_summary(summary):
    """In gọn bảng thống kê ra màn hình."""
    for s in summary:
        if s["algorithm"] == "astar":
            label = f"A* {s['heuristic']}"
            detail = f"nút mở rộng TB {s['expanded_mean']:.0f}"
        else:
            label = f"ABC {s['operator']} SN={s['SN']} limit={s['limit']} MCN={s['mcn_set']}"
            if s["gap_pct_mean"] is not None:
                detail = f"độ lệch TB {s['gap_pct_mean']:.2f}%, chạm tối ưu {100 * s['hit_rate']:.0f}%"
            elif s["gap_upper_pct_mean"] is not None:
                detail = f"cận trên của độ lệch TB {s['gap_upper_pct_mean']:.2f}%"
                label_source = {"astar": "A*", "mst": "MST"}.get(s.get("bound_source"))
                if label_source:
                    detail += f" (theo {label_source})"
            else:
                detail = f"độ dài TB {s['length_mean']:.2f} ± {s['length_std']:.2f}"
        print(f"  case {s['case']:12s} n={s['n']:<4} {s['kind']:8s} {label:45s} "
              f"{detail}; thời gian TB {s['time_mean']:.3f} s; {s['count']} lần")

def main(argv=None):
    parser = argparse.ArgumentParser(description="Thực nghiệm A* và ABC cho TSP")
    parser.add_argument("--case", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--runs", type=int, default=30, help="số seed ABC cho mỗi cấu hình")
    parser.add_argument("--mcn", type=int, default=1000, help="MCN mặc định của ABC")
    parser.add_argument("--out", default="results", help="thư mục ghi kết quả")
    parser.add_argument("--quick", action="store_true", help="bản rút gọn để kiểm tra nhanh")
    parser.add_argument("--no-figures", action="store_true", help="không vẽ hình")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.mcn < 1:
        parser.error("--runs và --mcn phải >= 1")

    os.makedirs(args.out, exist_ok=True)
    cases = ["1", "2", "3", "4"] if args.case == "all" else [args.case]

    runs, mcn = args.runs, args.mcn
    case_options = {"2": dict(data_seeds=(1, 2, 3))}
    if args.quick:
        runs, mcn = min(runs, 3), min(mcn, 200)
        case_options = {
            "1": dict(n_list=(8, 10), data_seeds=(1, 2)),
            "2": dict(astar_n=(8, 10, 12), abc_n=(8, 10, 12, 30)),
            "3": dict(data_seeds=(1,), large_n=30, medium_n=None),
            "4": dict(astar_n=(8,), astar_seeds=(1, 2), abc_n=30, sn_values=(10, 20),
                      limit_values=(10, NO_SCOUT_LIMIT), mcn_values=(100, 200)),
        }

    write_run_info(args.out, args, runs=runs, mcn=mcn,
                   case_options={case: case_options.get(case, {}) for case in cases})
    figures = []
    for case in cases:
        log(f"Tình huống {case} (runs={runs}, MCN={mcn}{', rút gọn' if args.quick else ''})")
        extra = case_options.get(case, {})
        if case == "1":
            rows = case1_small(runs, mcn, **extra)
        elif case == "2":
            rows = case2_scaling(runs, mcn, **extra)
        elif case == "3":
            rows = case3_distribution(runs, mcn, **extra)
        else:
            conv = []
            rows = case4_parameters(runs, mcn, convergence=conv, **extra)
            write_csv(conv, os.path.join(args.out, "case4_convergence.csv"),
                      columns=["kind", "operator", "cycle", "mean_best"])
        csv_path = os.path.join(args.out, f"case{case}.csv")
        write_csv(rows, csv_path)
        summary = summarize(rows)
        write_csv(summary, os.path.join(args.out, f"case{case}_summary.csv"))
        print_summary(summary)
        if not args.no_figures:
            import plots  # Chỉ nạp Matplotlib khi vẽ hình.
            figures += plots.make_case_figures(csv_path, os.path.join(args.out, "figures"))

    log(f"Đã ghi kết quả vào thư mục '{args.out}'.")
    for path in figures:
        log(f"  hình: {path}")

if __name__ == "__main__":
    main()