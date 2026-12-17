"""Kiểm thử khả năng chạy lại thực nghiệm, thống kê và biểu đồ."""
import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import experiments

try:
    import matplotlib  # noqa: F401
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def strip_time(rows):
    """Bỏ cột thời gian khi đối chiếu kết quả."""
    return [{k: v for k, v in r.items() if k != "time"} for r in rows]

class TestExperiments(unittest.TestCase):

    def test_rerun_gives_same_rows(self):
        kwargs = dict(runs=2, mcn=20, n_list=(6,), data_seeds=(1,))
        a = experiments.case1_small(**kwargs)
        b = experiments.case1_small(**kwargs)
        self.assertEqual(strip_time(a), strip_time(b))
        self.assertEqual([r["algorithm"] for r in a], ["astar"] * 3 + ["abc"] * 2)
        for r in a:
            self.assertTrue(set(r) <= set(experiments.CSV_COLUMNS))
        abc = [r for r in a if r["algorithm"] == "abc"]
        for r in abc:
            self.assertIsNotNone(r["opt_length"])
            self.assertGreaterEqual(r["gap_pct"], -1e-9)
            self.assertIsNone(r["gap_upper_pct"])

    def test_gap_upper_only_when_optimum_unknown(self):
        r = {"n": 10, "operator": "borrow", "SN": 20, "limit": 100, "mcn_set": 5, "seed": 0,
             "status": "du_MCN", "length": 110.0, "evals": 1, "cycles_run": 5,
             "last_improve_cycle": 1, "scouts": 0, "noop": 0, "time": 0.1}
        known = experiments.abc_row("x", "uniform", 1, r, opt_length=100.0, lower_bound=90.0)
        self.assertAlmostEqual(known["gap_pct"], 10.0)
        self.assertIsNone(known["gap_upper_pct"])
        unknown = experiments.abc_row("x", "uniform", 1, r, opt_length=None, lower_bound=100.0)
        self.assertIsNone(unknown["gap_pct"])
        self.assertAlmostEqual(unknown["gap_upper_pct"], 10.0)
        nothing = experiments.abc_row("x", "uniform", 1, r)
        self.assertIsNone(nothing["gap_pct"])
        self.assertIsNone(nothing["gap_upper_pct"])

    def test_summarize(self):
        rows = [
            {"case": "1", "n": 8, "algorithm": "abc", "length": 10.0, "gap_pct": 0.0, "time": 1.0},
            {"case": "1", "n": 8, "algorithm": "abc", "length": 12.0, "gap_pct": 20.0, "time": 3.0},
            {"case": "1", "n": 9, "algorithm": "abc", "length": 5.0, "gap_pct": None, "time": 2.0},
        ]
        s = experiments.summarize(rows, group_by=["case", "n", "algorithm"])
        self.assertEqual(len(s), 2)
        g8 = [x for x in s if x["n"] == 8][0]
        self.assertEqual(g8["count"], 2)
        self.assertAlmostEqual(g8["length_mean"], 11.0)
        self.assertAlmostEqual(g8["length_std"], 2 ** 0.5)
        self.assertEqual((g8["length_min"], g8["length_max"]), (10.0, 12.0))
        self.assertAlmostEqual(g8["hit_rate"], 0.5)
        g9 = [x for x in s if x["n"] == 9][0]
        self.assertIsNone(g9["hit_rate"])
        self.assertIsNone(g9["gap_pct_mean"])

    def test_scaling_has_reference_for_each_seed_even_when_astar_skips_n(self):
        rows = experiments.case2_scaling(runs=1, mcn=2, astar_n=(8,),
                                         abc_n=(8, 40, 50, 100, 200), data_seeds=(1, 2))
        abc = [row for row in rows if row["algorithm"] == "abc"]
        self.assertEqual(len(abc), 10)
        for row in abc:
            self.assertGreater(row["lb_mst"], 0)
            self.assertLess(row["lb_mst"], row["length"])
            self.assertGreater(row["gap_upper_mst_pct"], 0)
            if row["n"] == 8:
                self.assertIsNotNone(row["gap_pct"])
                self.assertIsNone(row["bound_source"])
            else:
                self.assertEqual(row["bound_source"], "mst")
                self.assertGreater(row["lower_bound"], 0)
                self.assertLessEqual(row["lower_bound"], row["length"])
                self.assertGreaterEqual(row["gap_upper_pct"], 0)
                self.assertIsNone(row["gap_pct"])
                self.assertEqual(row["gap_upper_mst_pct"], row["gap_upper_pct"])

    def test_scaling_summary_groups_bounds_by_source(self):
        rows = [{"case": "2", "n": 30, "algorithm": "abc", "bound_source": source,
                 "gap_upper_pct": gap, "gap_upper_mst_pct": mst_gap}
                for source, gap, mst_gap in (("astar", 3.0, 20.0), ("mst", 30.0, 30.0))]
        grouped = {row["bound_source"]: row for row in experiments.summarize(rows)}
        self.assertEqual({source: row["gap_upper_pct_mean"] for source, row in grouped.items()},
                         {"astar": 3.0, "mst": 30.0})
        self.assertEqual(grouped["astar"]["gap_upper_mst_pct_mean"], 20.0)

    def test_parameter_sweeps_keep_circle_and_uniform_references_separate(self):
        rows = experiments.case4_parameters(runs=1, mcn=2, astar_n=(), abc_n=8,
                                            sn_values=(2,), limit_values=(2,), mcn_values=(2,))
        for case in ("4-SN", "4-limit", "4-MCN"):
            observed = {row["kind"]: row["gap_pct"] for row in rows if row["case"] == case}
            self.assertIsNone(observed["uniform"])
            self.assertGreaterEqual(observed["circle"], 0)

    @unittest.skipUnless(HAS_MATPLOTLIB, "chưa cài matplotlib")
    def test_cli_quick_writes_csv_and_figures(self):
        with tempfile.TemporaryDirectory() as out:
            experiments.main(["--case", "1", "--quick", "--runs", "30", "--mcn", "1000", "--out", out])
            path = os.path.join(out, "case1.csv")
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)
                body = list(reader)
            self.assertEqual(header, experiments.CSV_COLUMNS)
            self.assertGreater(len(body), 0)
            abc = [dict(zip(header, row)) for row in body if row[header.index("algorithm")] == "abc"]
            self.assertEqual({row["mcn_set"] for row in abc}, {"200"})
            self.assertEqual({row["run_seed"] for row in abc}, {"0", "1", "2"})
            self.assertTrue(os.path.exists(os.path.join(out, "case1_summary.csv")))
            info = Path(out, "run_info.txt").read_text(encoding="utf-8")
            self.assertIn("'runs': 30, 'mcn': 1000", info)
            self.assertIn("quick=True\neffective_runs=3\neffective_mcn=200\n", info)
            self.assertIn("'n_list': (8, 10)", info)
            figures = os.listdir(os.path.join(out, "figures"))
            self.assertIn("case1_abc_gap.png", figures)

@unittest.skipUnless(HAS_MATPLOTLIB, "chưa cài matplotlib")
class TestFigures(unittest.TestCase):
    def test_error_bars_do_not_extend_below_zero(self):
        from plots import _nonnegative_yerr

        means, stds = [0.1, 0.0, 5.0], [0.3, 0.0, 2.0]
        lower, upper = _nonnegative_yerr(means, stds)
        self.assertEqual([mean - error for mean, error in zip(means, lower)], [0.0, 0.0, 3.0])
        self.assertEqual(upper, stds)

    def test_scaling_figure_keeps_astar_points_off_the_mst_line(self):
        import plots

        rows = [dict(algorithm="abc", n=n, time="1", evals="3", gap_pct=exact,
                     bound_source=source, gap_upper_pct=gap, **extra)
                for n, exact, source, gap, extra in (("25", "1", "", "", {"gap_upper_mst_pct": "22"}),
                                                      ("30", "", "astar", "3", {"gap_upper_mst_pct": "25"}),
                                                      ("40", "", "mst", "27", {}))]
        with patch.object(plots, "_save") as save:
            plots._figures_case2(rows, "", [])
        _, mst, astar = save.call_args.args[0].axes[2].lines
        self.assertEqual(list(mst.get_ydata()), [22.0, 25.0, 27.0])
        self.assertEqual(list(astar.get_ydata()), [None, 3.0, None])
        self.assertEqual(astar.get_linestyle(), "None")

    def test_distribution_uses_grouped_bars_on_a_log_scale(self):
        import plots

        rows = [dict(algorithm="astar", n=n, kind=kind, heuristic=h, expanded=str(expanded))
                for kind in ("uniform", "cluster", "circle")
                for n, h, expanded in (("12", "h_min", 36), ("20", "h_mst", 75282))]
        with patch.object(plots, "_save") as save:
            plots._figures_case3(rows, "", [])
        ax = save.call_args.args[0].axes[1]
        self.assertEqual(ax.get_yscale(), "log")
        self.assertEqual([bars.get_label() for bars in ax.containers], ["h_min, n = 12", "h_MST, n = 20"])
        self.assertEqual([len(bars) for bars in ax.containers], [3, 3])

if __name__ == "__main__":
    unittest.main()