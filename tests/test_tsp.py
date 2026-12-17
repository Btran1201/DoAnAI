"""Kiểm thử dữ liệu và các hàm TSP dùng chung."""
import math
import os
import tempfile
import unittest
import data
import tsp
from abc_tsp import ABC_TSP
from astar_tsp import AStarSearch

class TestInputValidation(unittest.TestCase):
    def test_boolean_distances_are_rejected(self):
        for D in ([[0, True], [True, 0]], [[False, 1], [1, 0]], [[0, False], [False, 0]]):
            with self.subTest(D=D), self.assertRaises(ValueError):
                tsp.validate_distance_matrix(D)

    def test_invalid_distance_matrices_are_rejected_by_both_algorithms(self):
        good = tsp.distance_matrix([(0, 0), (0, 0), (3, 0), (3, 4)])
        for value in (float("nan"), float("inf"), float("-inf"), -1, 1):
            D = [row.copy() for row in good]
            D[0][1] = value
            for algorithm in (AStarSearch, ABC_TSP):
                with self.subTest(algorithm=algorithm, value=value), self.assertRaises(ValueError):
                    algorithm(D)
        bad_diagonal = [row.copy() for row in good]
        bad_diagonal[2][2] = 1
        for algorithm in (AStarSearch, ABC_TSP):
            with self.assertRaises(ValueError):
                algorithm(bad_diagonal)
            algorithm(good)

    def test_nonfinite_area_size_is_rejected(self):
        for kind in ("uniform", "cluster", "circle"):
            for size in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(kind=kind, size=size), self.assertRaises(ValueError):
                    data.generate_cities(5, kind, seed=1, size=size)

# Ví dụ năm thành phố trong tài liệu học.
FIVE = [(0, 0), (4, 0), (4, 3), (0, 3), (2, 5)]

class TestDistanceMatrix(unittest.TestCase):

    def test_five_city_values(self):
        D = tsp.distance_matrix(FIVE)
        self.assertEqual(D[0][1], 4.0)
        self.assertEqual(D[1][2], 3.0)
        self.assertEqual(D[0][2], 5.0)
        self.assertAlmostEqual(D[3][4], math.sqrt(8), places=12)

    def test_symmetric_and_zero_diagonal(self):
        for kind in data.KINDS:
            cities = data.generate_cities(30, kind, seed=7)
            D = tsp.distance_matrix(cities)
            n = len(cities)
            self.assertEqual(len(D), n)
            for i in range(n):
                self.assertEqual(len(D[i]), n)
                self.assertEqual(D[i][i], 0.0)
                for j in range(n):
                    self.assertEqual(D[i][j], D[j][i])
                    self.assertGreaterEqual(D[i][j], 0.0)

    def test_duplicate_coordinates(self):
        D = tsp.distance_matrix([(1.5, 2.5), (1.5, 2.5), (4.0, 6.0)])
        self.assertEqual(D[0][1], 0.0)

class TestTourLength(unittest.TestCase):

    def setUp(self):
        self.D = tsp.distance_matrix(FIVE)

    def test_tour_abcde(self):
        expected = 4 + 3 + 4 + math.sqrt(8) + math.sqrt(29)
        length = tsp.tour_length([0, 1, 2, 3, 4], self.D)
        self.assertAlmostEqual(length, expected, places=9)
        self.assertEqual(round(length, 2), 19.21)

    def test_tour_abced(self):
        expected = 4 + 3 + math.sqrt(8) + math.sqrt(8) + 3
        length = tsp.tour_length([0, 1, 2, 4, 3], self.D)
        self.assertAlmostEqual(length, expected, places=9)
        self.assertEqual(round(length, 2), 15.66)

    def test_reverse_direction_same_length(self):
        # TSP đối xứng có cùng độ dài khi đảo chiều.
        forward = tsp.tour_length([0, 1, 2, 3, 4], self.D)
        backward = tsp.tour_length([0, 4, 3, 2, 1], self.D)
        self.assertAlmostEqual(forward, backward, places=9)

    def test_circle_optimal_length(self):
        n, size = 12, 100.0
        cities = data.generate_cities(n, "circle", seed=3, size=size)
        center = size / 2
        order = sorted(range(n), key=lambda i: math.atan2(cities[i][1] - center,
                                                          cities[i][0] - center))
        k = order.index(0)
        tour = order[k:] + order[:k]  # Xoay tuyến về thành phố 0.
        D = tsp.distance_matrix(cities)
        radius = data.CIRCLE_RADIUS_RATIO * size
        self.assertAlmostEqual(tsp.tour_length(tour, D),
                               data.circle_optimal_length(n, radius), places=9)

class TestIsValidTour(unittest.TestCase):

    def test_valid(self):
        self.assertTrue(tsp.is_valid_tour([0, 2, 1, 4, 3], 5))
        self.assertTrue(tsp.is_valid_tour([2, 0, 1], 3, start=2))

    def test_missing_city(self):
        self.assertFalse(tsp.is_valid_tour([0, 1, 2, 3], 5))

    def test_duplicate_city(self):
        self.assertFalse(tsp.is_valid_tour([0, 1, 2, 2, 4], 5))

    def test_wrong_start(self):
        self.assertFalse(tsp.is_valid_tour([1, 0, 2, 3, 4], 5))

    def test_out_of_range(self):
        self.assertFalse(tsp.is_valid_tour([0, 1, 2, 3, 5], 5))

    def test_repeated_start_at_end(self):
        # Tuyến không lặp điểm xuất phát ở cuối.
        self.assertFalse(tsp.is_valid_tour([0, 1, 2, 3, 4, 0], 5))

    def test_non_integer(self):
        self.assertFalse(tsp.is_valid_tour([0, 1.0, 2, 3, 4], 5))
        self.assertFalse(tsp.is_valid_tour([0, True, 2, 3, 4], 5))

class TestGapPercent(unittest.TestCase):

    def test_value(self):
        self.assertAlmostEqual(tsp.gap_percent(110.0, 100.0), 10.0)
        self.assertEqual(tsp.gap_percent(100.0, 100.0), 0.0)

    def test_not_enough_basis(self):
        self.assertIsNone(tsp.gap_percent(110.0, None))
        self.assertIsNone(tsp.gap_percent(110.0, 0.0))
        self.assertIsNone(tsp.gap_percent(110.0, -5.0))
        self.assertIsNone(tsp.gap_percent(None, 100.0))

class TestGenerateCities(unittest.TestCase):

    def test_count_bounds_and_types(self):
        for kind in data.KINDS:
            for size in (100.0, 250.0):
                cities = data.generate_cities(40, kind, seed=11, size=size)
                self.assertEqual(len(cities), 40)
                for x, y in cities:
                    self.assertIsInstance(x, float)
                    self.assertIsInstance(y, float)
                    self.assertTrue(0.0 <= x <= size and 0.0 <= y <= size)

    def test_same_seed_same_data(self):
        for kind in data.KINDS:
            a = data.generate_cities(25, kind, seed=5)
            b = data.generate_cities(25, kind, seed=5)
            c = data.generate_cities(25, kind, seed=6)
            self.assertEqual(a, b)
            self.assertNotEqual(a, c)

    def test_does_not_touch_global_random(self):
        import random
        random.seed(123)
        before = random.random()
        random.seed(123)
        data.generate_cities(10, "uniform", seed=1)
        self.assertEqual(random.random(), before)

    def test_circle_on_radius(self):
        cities = data.generate_cities(16, "circle", seed=2)
        for x, y in cities:
            self.assertAlmostEqual(math.hypot(x - 50.0, y - 50.0), 40.0, places=9)

    def test_minimum_n(self):
        self.assertEqual(len(data.generate_cities(2, "uniform", seed=0)), 2)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            data.generate_cities(1, "uniform", seed=0)
        with self.assertRaises(ValueError):
            data.generate_cities(10, "spiral", seed=0)
        with self.assertRaises(ValueError):
            data.generate_cities(10.0, "uniform", seed=0)
        with self.assertRaises(ValueError):
            data.generate_cities(True, "uniform", seed=0)
        with self.assertRaises(ValueError):
            data.generate_cities(10, "uniform", seed=0, size=0)

class TestCircleOptimalLength(unittest.TestCase):

    def test_known_values(self):
        self.assertAlmostEqual(data.circle_optimal_length(4, 10.0), 40 * math.sqrt(2), places=9)
        self.assertAlmostEqual(data.circle_optimal_length(6, 10.0), 60.0, places=9)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            data.circle_optimal_length(1, 10.0)
        with self.assertRaises(ValueError):
            data.circle_optimal_length(5, -1.0)

class TestCsv(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text, encoding="utf-8"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        return path

    def test_round_trip_exact(self):
        cities = data.generate_cities(20, "uniform", seed=9)
        path = os.path.join(self.tmp.name, "cities.csv")
        data.save_cities_csv(cities, path)
        self.assertEqual(data.load_cities_csv(path), cities)

    def test_header_optional_and_blank_lines(self):
        with_header = self.write("a.csv", "x,y\n0,0\n4,0\n\n4,3\n0,3\n2,5\n")
        without_header = self.write("b.csv", "0,0\n4,0\n4,3\n0,3\n2,5\n")
        expected = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0), (2.0, 5.0)]
        self.assertEqual(data.load_cities_csv(with_header), expected)
        self.assertEqual(data.load_cities_csv(without_header), expected)

    def test_excel_bom(self):
        path = self.write("bom.csv", "X, Y\n1,1\n2,2\n3,3\n4,4\n", encoding="utf-8-sig")
        self.assertEqual(len(data.load_cities_csv(path)), 4)

    def test_errors(self):
        bad_files = {
            "cols.csv": "x,y\n0,0,1\n1,1\n2,2\n3,3\n",
            "text.csv": "x,y\n0,a\n1,1\n2,2\n3,3\n",
            "nan.csv": "x,y\n0,nan\n1,1\n2,2\n3,3\n",
            "few.csv": "x,y\n0,0\n1,1\n2,2\n",
            "header_late.csv": "0,0\nx,y\n1,1\n2,2\n3,3\n",
        }
        for name, text in bad_files.items():
            with self.subTest(file=name):
                with self.assertRaises(ValueError):
                    data.load_cities_csv(self.write(name, text))

    def test_missing_file(self):
        with self.assertRaises(ValueError):
            data.load_cities_csv(os.path.join(self.tmp.name, "khong_co.csv"))

if __name__ == "__main__":
    unittest.main()