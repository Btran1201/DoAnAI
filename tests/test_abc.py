"""Kiểm thử toán tử, chu kỳ và bộ đếm của ABC."""
import random
import unittest
from unittest.mock import call, patch
from abc_tsp import ABC_TSP, OPERATORS, fitness, op_borrow
from data import generate_cities
from tsp import distance_matrix, is_valid_tour

def edges(tour):
    """Tập cạnh vô hướng của chu trình."""
    n = len(tour)
    return {frozenset((tour[i], tour[(i + 1) % n])) for i in range(n)}

def adjacent(tour, a, b):
    return frozenset((a, b)) in edges(tour)

class FixedRng:
    """Bộ sinh giả để chọn đúng đỉnh cần kiểm thử."""
    def __init__(self, value):
        self.value = value

    def randrange(self, n):
        return self.value

class TestOperators(unittest.TestCase):

    def test_10000_calls_valid(self):
        rng = random.Random(0)
        for name, op in OPERATORS.items():
            for n in (4, 8, 20):
                for _ in range(10000 // 3):
                    x = [0] + rng.sample(range(1, n), n - 1)
                    xk = [0] + rng.sample(range(1, n), n - 1)
                    x_copy, xk_copy = list(x), list(xk)
                    v = op(x, xk, rng)
                    self.assertEqual(x, x_copy)
                    self.assertEqual(xk, xk_copy)
                    if v is None:
                        self.assertEqual(name, "borrow")
                        continue
                    self.assertTrue(is_valid_tour(v, n), msg=f"{name}: {v}")
                    self.assertEqual(v[0], 0)

    def test_borrow_puts_edge_in_or_returns_none(self):
        rng = random.Random(1)
        for _ in range(500):
            n = rng.randint(4, 15)
            x = [0] + rng.sample(range(1, n), n - 1)
            xk = [0] + rng.sample(range(1, n), n - 1)
            for a in range(n):
                b = xk[(xk.index(a) + 1) % n]
                v = op_borrow(x, xk, FixedRng(a))
                if adjacent(x, a, b):
                    self.assertIsNone(v)
                else:
                    self.assertTrue(adjacent(v, a, b))
                    # 2-opt thay đúng hai cạnh.
                    self.assertEqual(len(edges(x) - edges(v)), 2)
                    self.assertEqual(len(edges(v) - edges(x)), 2)

    def test_fitness(self):
        self.assertEqual(fitness(0.0), 1.0)
        self.assertAlmostEqual(fitness(3.0), 0.25)

class TestRun(unittest.TestCase):

    def setUp(self):
        self.D = distance_matrix(generate_cities(15, "uniform", seed=3))

    def test_same_seed_same_result_run_vs_step(self):
        for name in OPERATORS:
            r1 = ABC_TSP(self.D, operator=name, MCN=60, seed=7).run()
            r2 = ABC_TSP(self.D, operator=name, MCN=60, seed=7).run()
            abc = ABC_TSP(self.D, operator=name, MCN=60, seed=7)
            while not abc.is_done():
                abc.step()
                abc.progress()  # Mô phỏng cập nhật tiến độ trên GUI.
            r3 = abc.result()
            for r in (r2, r3):
                self.assertEqual(r["tour"], r1["tour"])
                self.assertEqual(r["history"], r1["history"])
                self.assertEqual(r["evals"], r1["evals"])

    def test_each_step_is_one_full_cycle(self):
        abc = ABC_TSP(self.D, SN=10, MCN=40, seed=1)
        while not abc.is_done():
            before = abc.result()
            abc.step()
            after = abc.result()
            self.assertEqual(after["cycles_run"], before["cycles_run"] + 1)
            self.assertEqual(after["tries"] - before["tries"], 2 * 10)  # SN lượt ong thợ và SN lượt ong quan sát.
            self.assertLessEqual(after["scouts"] - before["scouts"], 1)
        r = abc.result()
        self.assertEqual(r["status"], "du_MCN")
        self.assertEqual(len(r["history"]), r["cycles_run"])
        self.assertEqual(len(r["p_min"]), r["cycles_run"])
        self.assertEqual(r["history"][-1], r["length"])

    def test_onlookers_cycle_through_sources_as_in_the_seminar(self):
        abc = ABC_TSP(self.D, SN=3, MCN=1)
        with patch.object(abc, "_probabilities", return_value=[0.1, 1.0, 0.5]), \
             patch.object(abc.rng, "random", side_effect=[0.5, 0.2, 0.1, 0.05]), \
             patch.object(abc, "_neighbour_greedy") as neighbour:
            abc.step()
        self.assertEqual(neighbour.call_args_list, [call(0), call(1), call(2), call(1), call(2), call(0)])

    def test_counters_consistent(self):
        for name in OPERATORS:
            r = ABC_TSP(self.D, SN=8, limit=5, MCN=80, operator=name, seed=2).run()
            # Đếm đánh giá từ khởi tạo, lân cận và trinh sát.
            self.assertEqual(r["evals"], r["SN"] + r["tries"] - r["noop"] + r["scouts"])
            if name != "borrow":
                self.assertEqual(r["noop"], 0)
            self.assertTrue(is_valid_tour(r["tour"], 15))
            for a, b in zip(r["history"], r["history"][1:]):
                self.assertLessEqual(b, a)
            # Xác suất thuộc [0.1, 1], nguồn tốt nhất có p = 1.
            for lo, hi in zip(r["p_min"], r["p_max"]):
                self.assertGreaterEqual(lo, 0.1 - 1e-12)
                self.assertAlmostEqual(hi, 1.0)
            self.assertLessEqual(r["last_improve_cycle"], r["cycles_run"])
            self.assertLessEqual(r["best_updates"], r["cycles_run"])

    def test_scout_limit(self):
        r0 = ABC_TSP(self.D, SN=6, limit=0, MCN=50, seed=3).run()
        self.assertGreater(r0["scouts"], 0)
        self.assertLessEqual(r0["scouts"], r0["cycles_run"])
        r_none = ABC_TSP(self.D, SN=6, limit=10 ** 9, MCN=50, seed=3).run()
        self.assertEqual(r_none["scouts"], 0)

    def test_mcn_one(self):
        r = ABC_TSP(self.D, MCN=1).run()
        self.assertEqual(r["status"], "du_MCN")
        self.assertEqual(r["cycles_run"], 1)

    def test_stop(self):
        abc = ABC_TSP(self.D, MCN=100, seed=4)
        for _ in range(10):
            abc.step()
        abc.stop()
        abc.step()
        abc.stop()
        r = abc.result()
        self.assertEqual(r["status"], "da_dung")
        self.assertEqual(r["cycles_run"], 10)
        self.assertLess(r["cycles_run"], r["mcn_set"])
        self.assertTrue(is_valid_tour(r["tour"], 15))

    def test_keys_and_defaults(self):
        abc = ABC_TSP(self.D)
        self.assertEqual(set(abc.progress()), {"status", "cycles_run", "mcn_set", "best_length",
                                               "evals", "best_updates"})
        r = abc.result()
        self.assertEqual(set(r), {"algorithm", "operator", "n", "SN", "limit", "mcn_set", "seed",
                                  "status", "tour", "length", "cycles_run", "evals", "tries", "noop",
                                  "scouts", "best_updates", "last_improve_cycle", "history",
                                  "p_min", "p_max", "time"})
        self.assertEqual((r["SN"], r["limit"], r["mcn_set"], r["operator"]), (20, 100, 1000, "borrow"))
        self.assertEqual(r["evals"], 20)
        self.assertGreaterEqual(r["time"], 0.0)

    def test_other_start(self):
        r = ABC_TSP(self.D, MCN=20, start=6).run()
        self.assertTrue(is_valid_tour(r["tour"], 15, start=6))

    def test_invalid_input(self):
        D4 = distance_matrix(generate_cities(3, "uniform", seed=1))
        with self.assertRaises(ValueError):
            ABC_TSP(D4)
        for kwargs in ({"SN": 1}, {"limit": -1}, {"MCN": 0}, {"operator": "or-opt"}, {"start": 99}):
            with self.assertRaises(ValueError):
                ABC_TSP(self.D, **kwargs)


class TestTrialMechanism(unittest.TestCase):
    """Kiểm thử hộp trắng cho chọn lọc tham lam và ghi nhớ nghiệm."""

    def test_small_coordinate_improvement_is_accepted_and_recorded(self):
        D = distance_matrix([(0, 0), (1e-9, 0), (1e-9, 1e-9), (0, 1e-9)])
        abc = ABC_TSP(D, SN=2, MCN=1)
        crossing, short = [0, 2, 1, 3], [0, 1, 2, 3]
        abc.X = [crossing, crossing.copy()]
        abc.L = [abc._evaluate(tour) for tour in abc.X]
        abc.best_tour, abc.best_length = crossing.copy(), abc.L[0]
        abc.op = lambda *_: short.copy()
        self.assertLess(abc.best_length - abc._evaluate(short), 1e-9)

        abc.step()

        r = abc.result()
        self.assertEqual(r["tour"], short)
        self.assertEqual(r["length"], abc._evaluate(short))
        self.assertEqual((r["best_updates"], r["last_improve_cycle"]), (1, 1))
        self.assertEqual(r["history"], [r["length"]])

    def test_rounding_noise_does_not_count_as_improvement(self):
        D = distance_matrix(generate_cities(5, "uniform", seed=1))
        abc = ABC_TSP(D, SN=2)
        original = abc.X[0].copy()
        abc.op = lambda x, _xk, _rng: x[:1] + x[:0:-1]
        abc.L[0] = 100.0
        abc.trial[0] = 3
        abc._evaluate = lambda _tour: 100.0 - 1e-13
        self.assertFalse(abc._neighbour_greedy(0))
        self.assertEqual((abc.X[0], abc.L[0], abc.trial[0]), (original, 100.0, 4))

        abc.best_length = 100.0
        abc.L[:] = [100.0 - 1e-13, 200.0]
        abc._memorize(9)
        self.assertEqual((abc.best_length, abc.last_improve_cycle, abc.best_updates), (100.0, 0, 0))
        abc._evaluate = lambda _tour: 99.0
        self.assertTrue(abc._neighbour_greedy(0))
        abc._memorize(10)
        self.assertEqual((abc.best_length, abc.last_improve_cycle, abc.best_updates), (99.0, 10, 1))

    def setUp(self):
        self.D = distance_matrix(generate_cities(10, "uniform", seed=8))

    def test_none_branch(self):
        abc = ABC_TSP(self.D, SN=2, seed=0)
        abc.X[1] = list(abc.X[0])  # Hai tuyến trùng nhau nên không mượn được cạnh mới.
        abc.L[1] = abc.L[0]
        for _ in range(20):
            evals, trial, noop = abc.evals, abc.trial[0], abc.noop
            self.assertFalse(abc._neighbour_greedy(0))
            self.assertEqual(abc.evals, evals)
            self.assertEqual(abc.trial[0], trial + 1)
            self.assertEqual(abc.noop, noop + 1)

    def test_improve_and_not_improve(self):
        abc = ABC_TSP(self.D, SN=2, seed=1)
        seen_improve = seen_worse = False
        for _ in range(500):
            evals, trial, L0 = abc.evals, abc.trial[0], abc.L[0]
            improved = abc._neighbour_greedy(0)
            if improved:
                seen_improve = True
                self.assertEqual(abc.trial[0], 0)
                self.assertLess(abc.L[0], L0)
                self.assertEqual(abc.evals, evals + 1)
            elif abc.evals == evals + 1:
                seen_worse = True
                self.assertEqual(abc.trial[0], trial + 1)
                self.assertEqual(abc.L[0], L0)
        self.assertTrue(seen_improve and seen_worse)
if __name__ == "__main__":
    unittest.main()