"""Kiểm thử thao tác Tkinter và so sánh kết quả."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import gui
except ImportError:
    gui = None

@unittest.skipIf(gui is None, "cần Tkinter và Matplotlib")
class TestGuiInputs(unittest.TestCase):
    def test_time_accepts_decimal_comma_and_rejects_nonfinite_values(self):
        for raw in ("nan", "inf", "-inf", "0", "-1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                gui.App._get_float(SimpleNamespace(get=lambda: raw), "Thời gian tối đa", 0)
        self.assertEqual(gui.App._get_float(SimpleNamespace(get=lambda: "1,25"), "Thời gian tối đa", 0), 1.25)

@unittest.skipIf(gui is None, "cần Tkinter và Matplotlib")
class TestGuiWorkflow(unittest.TestCase):
    def setUp(self):
        try:
            self.app = gui.App()
        except gui.tk.TclError as e:
            self.skipTest(f"không mở được Tkinter: {e}")
        self.app.withdraw()
        self.addCleanup(self.close_app)

    def close_app(self):
        try:
            self.app._on_close()
        except gui.tk.TclError:
            pass

    def finish_run(self):
        deadline = time.monotonic() + 10
        while self.app._algo is not None and time.monotonic() < deadline:
            self.app.update()
            time.sleep(0.002)
        self.assertIsNone(self.app._algo, "lượt chạy chưa kết thúc")
        self.assertTrue(self.app.btn_run.instate(["!disabled"]))

    def test_compare_coincident_cities_loaded_from_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trung.csv"
            path.write_text("x,y\n" + "2,3\n" * 5, encoding="utf-8")
            with patch.object(gui.filedialog, "askopenfilename", return_value=str(path)):
                self.app.btn_load.invoke()
        self.app.mcn_var.set("5")
        self.app.btn_compare.invoke()
        self.finish_run()
        self.assertEqual([r["algorithm"] for r in self.app._runs], ["astar", "abc"])
        row = self.app._runs[-1]
        self.assertEqual((row["length"], row["opt_length"], row["gap_pct"]), (0, 0, None))
        self.assertEqual(self.app.table.item(self.app.table.get_children()[-1], "values")[4], "cùng độ dài 0")

    def test_optimum_survives_limited_run_and_is_cleared_on_new_data(self):
        self.app.btn_run.invoke()
        self.finish_run()
        optimum = self.app._runs[-1]["length"]
        self.assertIsNotNone(optimum)
        self.app.max_expanded_var.set("5")
        self.app.btn_run.invoke()
        self.finish_run()
        self.assertEqual(self.app._runs[-1]["status"], "vuot_gioi_han")
        self.app.algo_var.set("abc")
        self.app.btn_run.invoke()
        self.finish_run()
        row = self.app._runs[-1]
        self.assertEqual((row["opt_length"], row["gap_pct"], row["gap_upper_pct"]), (optimum, 0, None))
        self.assertEqual(self.app.ax_conv.lines[-1].get_ydata()[0], optimum)
        self.app.data_seed_var.set("2")
        self.app.btn_generate.invoke()
        self.assertIsNone(self.app._astar_reference)
        self.assertEqual(self.app._runs, [])

    def test_only_the_tightest_lower_bound_is_kept(self):
        for cap in (5, 2, 10):
            self.app.max_expanded_var.set(str(cap))
            self.app.btn_run.invoke()
            self.finish_run()
            self.assertEqual(self.app._astar_reference["lower_bound"],
                             max(r["lower_bound"] for r in self.app._runs))
        bounds = [r["lower_bound"] for r in self.app._runs]
        self.assertGreater(bounds[0], bounds[1])

    def test_save_reports_errors_and_lists_files_already_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "toa_do.csv"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                with patch.object(gui.data, "save_cities_csv", side_effect=PermissionError("locked")):
                    with patch.object(gui.messagebox, "showerror") as error:
                        self.app.btn_save_data.invoke()
                        self.assertIn(str(path), error.call_args[0][1])
                self.app.btn_save_data.invoke()
            self.assertTrue(path.is_file())

            self.app.btn_run.invoke()
            self.finish_run()
            with patch.object(gui.filedialog, "askdirectory", return_value=folder):
                with patch.object(gui.experiments, "write_csv", side_effect=PermissionError("locked")):
                    with patch.object(gui.messagebox, "showerror") as error:
                        self.app.btn_save.invoke()
                        self.assertIn("ket_qua_giao_dien.csv", error.call_args[0][1])
                with patch.object(self.app.fig_conv, "savefig", side_effect=PermissionError("locked")):
                    with patch.object(gui.messagebox, "showerror") as error:
                        self.app.btn_save.invoke()
                        self.assertIn("hoi_tu_abc.png", error.call_args[0][1])
                        self.assertIn("Đã lưu: ket_qua_giao_dien.csv, du_lieu.csv, tuyen_duong.png", error.call_args[0][1])
                with patch.object(gui.messagebox, "showinfo") as info:
                    self.app.btn_save.invoke()
                    info.assert_called_once()
            self.assertTrue((Path(folder) / "hoi_tu_abc.png").is_file())

    def test_invalid_csv_preserves_data_and_stop_clears_the_comparison_queue(self):
        original = self.app.cities
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.csv"
            path.write_text("x,y\nnan,4\n", encoding="utf-8")
            with patch.object(gui.filedialog, "askopenfilename", return_value=str(path)):
                with patch.object(gui.messagebox, "showerror") as error:
                    self.app.btn_load.invoke()
                    error.assert_called_once()
        self.assertIs(self.app.cities, original)
        self.app.btn_compare.invoke()
        self.app.btn_stop.invoke()
        self.assertEqual([r["status"] for r in self.app._runs], ["da_dung"])
        self.assertEqual(self.app._queue, [])
        self.assertTrue(self.app.btn_run.instate(["!disabled"]))
        self.app.btn_compare.invoke()
        self.assertIsNotNone(self.app._after_id)
        self.app._on_close()
        self.assertIsNone(self.app._after_id)