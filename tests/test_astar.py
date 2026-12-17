"""Kiểm thử tính tối ưu, heuristic và điều kiện dừng của A*."""
import functools
import itertools
import math
import random
import unittest
import astar_tsp
from astar_tsp import AStarSearch, HEURISTICS, astar_tsp as run_astar
from data import generate_cities
from tsp import distance_matrix, is_valid_tour, tour_length

FIVE = [(0, 0), (4, 0), (4, 3), (0, 3), (2, 5)]
EPS = 1e-9

def brute_force(D, start=0):
    """Độ dài tối ưu bằng cách thử mọi hoán vị (chỉ dùng cho n nhỏ)."""
    n = len(D)
    others = [i for i in range(n) if i != start]
    best = math.inf
    for perm in itertools.permutations(others):
        best = min(best, tour_length([start] + list(perm), D))
    return best

def datasets_8():
    """Sáu bộ dữ liệu, có một bộ chứa hai điểm trùng nhau."""
    sets = [generate_cities(8, "uniform", seed) for seed in range(1, 6)]
    dup = generate_cities(8, "uniform", 6)
    dup[2] = dup[1]
    sets.append(dup)
    return sets

class TestOptimality(unittest.TestCase):

    def test_matches_brute_force(self):
        for n in (4, 5, 6, 7, 8):
            for kind in ("uniform", "cluster", "circle"):
                D = distance_matrix(generate_cities(n, kind, seed=n))
                best = brute_force(D)
                for name in HEURISTICS:
                    with self.subTest(n=n, kind=kind, h=name):
                        r = run_astar(D, name)
                        self.assertEqual(r["status"], "toi_uu")
                        self.assertAlmostEqual(r["length"], best, places=9)
                        self.assertTrue(is_valid_tour(r["tour"], n))
                        self.assertAlmostEqual(tour_length(r["tour"], D), r["length"], places=9)
                        self.assertEqual(r["reopen_seen"], 0)
                        self.assertAlmostEqual(r["lower_bound"], r["length"], places=9)

    def test_five_city_example(self):
        D = distance_matrix(FIVE)
        for name in HEURISTICS:
            r = run_astar(D, name)
            self.assertEqual(round(r["length"], 2), 15.66)

    def test_heuristic_values_at_start(self):
        D = distance_matrix(FIVE)
        U = frozenset({1, 2, 3, 4})
        self.assertEqual(round(astar_tsp.h_min(0, U, D, 0), 2), 14.49)
        self.assertEqual(round(astar_tsp.h_mst(0, U, D, 0), 2), 11.66)
        self.assertEqual(astar_tsp.h_zero(0, U, D, 0), 0.0)

    def test_small_n_duplicates_and_other_start(self):
        for cities in ([(0, 0), (3, 4)], [(0, 0), (3, 4), (6, 0)],
                       [(1, 1), (1, 1), (5, 5), (5, 1)]):
            D = distance_matrix(cities)
            best = brute_force(D)
            for name in HEURISTICS:
                r = run_astar(D, name)
                self.assertEqual(r["status"], "toi_uu")
                self.assertAlmostEqual(r["length"], best, places=9)
        D = distance_matrix(generate_cities(7, "uniform", seed=3))
        r = run_astar(D, "h_min", start=4)
        self.assertEqual(r["tour"][0], 4)
        self.assertTrue(is_valid_tour(r["tour"], 7, start=4))
        self.assertAlmostEqual(r["length"], brute_force(D, start=4), places=9)

    def test_h0_expanded_at_most_state_count(self):
        # Cận trên số trạng thái mở rộng là (n − 1)·2^(n−2) + 1.
        for n in (5, 6, 7, 8):
            for kind in ("uniform", "circle"):
                D = distance_matrix(generate_cities(n, kind, seed=2))
                r = run_astar(D, "h0")
                self.assertLessEqual(r["expanded"], (n - 1) * 2 ** (n - 2) + 1)

class TestAdmissibleConsistent(unittest.TestCase):
    """Kiểm tra tính chấp nhận được và kiên định."""
    def test_all_states_six_datasets_n8(self):
        start = 0
        total_states = 0
        violations = {"h_min": 0, "h_mst": 0}
        for cities in datasets_8():
            D = distance_matrix(cities)
            n = len(D)
            full = (1 << n) - 1

            @functools.lru_cache(maxsize=None)
            def h_star(c, mask):
                if mask == full:
                    return D[c][start]
                return min(D[c][x] + h_star(x, mask | (1 << x))
                           for x in range(n) if not (mask >> x) & 1)

            def unvisited(mask):
                return frozenset(i for i in range(n) if not (mask >> i) & 1)

            for mask in range(1 << n):
                if not mask & 1:
                    continue
                for c in range(n):
                    if not (mask >> c) & 1:
                        continue
                    if c == start and mask != 1:  # Chỉ trạng thái đầu đứng ở start.
                        continue
                    total_states += 1
                    U = unvisited(mask)
                    for name in violations:
                        h = HEURISTICS[name]
                        hc = h(c, U, D, start)
                        if hc > h_star(c, mask) + EPS:  # Chấp nhận được.
                            violations[name] += 1
                        if not U:
                            if hc > D[c][start] + EPS:
                                violations[name] += 1
                        for x in U:  # Kiên định.
                            if hc > D[c][x] + h(x, U - {x}, D, start) + EPS:
                                violations[name] += 1

        self.assertEqual(total_states, 6 * (7 * 2 ** 6 + 1))
        self.assertEqual(violations, {"h_min": 0, "h_mst": 0})

    def test_prim(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        D = distance_matrix(square)
        self.assertAlmostEqual(astar_tsp.prim_mst_weight([0, 1, 2, 3], D), 3.0)
        self.assertEqual(astar_tsp.prim_mst_weight([2], D), 0.0)
        self.assertEqual(astar_tsp.prim_mst_weight([], D), 0.0)

class TestStepwise(unittest.TestCase):
    def test_chunked_run_equals_full_run(self):
        # Mô phỏng cách GUI gọi progress() giữa các lát.
        rng = random.Random(0)
        for seed in (1, 2, 3):
            D = distance_matrix(generate_cities(9, "uniform", seed))
            for name in HEURISTICS:
                full = run_astar(D, name)
                s = AStarSearch(D, name)
                while not s.is_done():
                    for _ in range(rng.randint(1, 7)):
                        if s.is_done():
                            break
                        s.step()
                    s.progress()
                r = s.result()
                self.assertEqual(r["tour"], full["tour"])
                self.assertEqual(r["expanded"], full["expanded"])
                self.assertAlmostEqual(r["length"], full["length"], places=12)

    def test_step_expands_at_most_one(self):
        D = distance_matrix(generate_cities(8, "cluster", seed=4))
        s = AStarSearch(D, "h_min")
        while not s.is_done():
            before = s.progress()["expanded"]
            s.step()
            self.assertIn(s.progress()["expanded"] - before, (0, 1))

    def test_lower_bound_valid_and_nondecreasing(self):
        rng = random.Random(1)
        checks = 0
        for seed in range(1, 6):
            D = distance_matrix(generate_cities(8, "uniform", seed))
            best = brute_force(D)
            for name in HEURISTICS:
                s = AStarSearch(D, name)
                prev = -math.inf
                while not s.is_done():
                    lb = s.progress()["lower_bound"]
                    self.assertIsNotNone(lb)
                    self.assertLessEqual(lb, best + EPS)
                    self.assertGreaterEqual(lb, prev - EPS)
                    prev = lb
                    checks += 1
                    for _ in range(rng.randint(1, 4)):
                        s.step()
        self.assertGreater(checks, 100)

    def test_stop(self):
        D = distance_matrix(generate_cities(9, "uniform", seed=5))
        s = AStarSearch(D, "h0")
        for _ in range(10):
            s.step()
        s.stop()
        self.assertTrue(s.is_done())
        expanded = s.progress()["expanded"]
        s.step()
        s.stop()
        r = s.result()
        self.assertEqual(r["status"], "da_dung")
        self.assertEqual(r["expanded"], expanded)
        self.assertIsNone(r["tour"])
        self.assertIsNone(r["length"])
        self.assertLessEqual(r["lower_bound"], brute_force(D) + EPS)

    def test_node_limit(self):
        D = distance_matrix(generate_cities(8, "uniform", seed=2))
        r = run_astar(D, "h0", max_expanded=5)
        self.assertEqual(r["status"], "vuot_gioi_han")
        self.assertEqual(r["limit"], "so_nut")
        self.assertEqual(r["expanded"], 5)
        self.assertIsNone(r["tour"])
        self.assertLessEqual(r["lower_bound"], brute_force(D) + EPS)

    def test_time_limit(self):
        D = distance_matrix(generate_cities(10, "uniform", seed=2))
        r = run_astar(D, "h0", time_limit=1e-9)
        self.assertEqual(r["status"], "vuot_gioi_han")
        self.assertEqual(r["limit"], "thoi_gian")
        self.assertIsNone(r["tour"])

    def test_goal_can_be_popped_at_exact_expansion_limit(self):
        D = distance_matrix(generate_cities(10, "uniform", seed=1))
        before = run_astar(D, max_expanded=527)
        exact = run_astar(D, max_expanded=528)
        after = run_astar(D, max_expanded=529)
        self.assertEqual((before["status"], before["limit"], before["expanded"]),
                         ("vuot_gioi_han", "so_nut", 527))
        self.assertEqual((exact["status"], exact["limit"], exact["expanded"]), ("toi_uu", None, 528))
        self.assertEqual(exact["length"], after["length"])
        self.assertTrue(is_valid_tour(exact["tour"], 10))

    def test_result_and_progress_keys(self):
        D = distance_matrix(FIVE)
        s = AStarSearch(D)
        self.assertEqual(set(s.progress()), {"status", "expanded", "generated", "fringe_size",
                                             "time", "lower_bound"})
        self.assertEqual(set(s.result()), {"algorithm", "heuristic", "n", "status", "limit", "tour",
                                           "length", "lower_bound", "expanded", "generated",
                                           "max_fringe", "reopen_seen", "time"})
        self.assertEqual(s.result()["heuristic"], "h_min")
        self.assertGreaterEqual(s.result()["time"], 0.0)

    def test_invalid_input(self):
        D = distance_matrix(FIVE)
        with self.assertRaises(ValueError):
            AStarSearch([[0.0]])
        with self.assertRaises(ValueError):
            AStarSearch(D, heuristic="h_la")
        with self.assertRaises(ValueError):
            AStarSearch(D, start=5)
        with self.assertRaises(ValueError):
            AStarSearch(D, max_expanded=0)
        for limit in (0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                AStarSearch(D, time_limit=limit)

if __name__ == "__main__":
    unittest.main()