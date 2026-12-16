import math
import random
import time
from tsp import tour_length, validate_distance_matrix
IMPROVEMENT_REL_TOLERANCE = 1e-12

def op_borrow(x, xk, rng):
    """
    Toán tử chính: MƯỢN CẠNH (a, b) của x_k đưa vào x_i.
    1. Chọn ngẫu nhiên thành phố a; b là thành phố đứng sau a trong x_k (vòng về đầu nếu cần).
    2. p, q là vị trí của a, b trong x_i; lo = min(p, q), hi = max(p, q).
    3. Nếu a, b đã kề nhau trong x_i (kể cả cạnh nối cuối về đầu) thì không có gì mới: trả None.
    4. Ngược lại đảo đoạn x_i[lo+1 .. hi]. Sau khi đảo, x_i[lo] và x_i[lo+1] chính là a và b,
       tức cạnh a–b đã nằm trong tuyến. Vì lo + 1 >= 1 nên thành phố ở vị trí 0 không bị động tới.
    """
    n = len(x)
    a = rng.randrange(n)
    b = xk[(xk.index(a) + 1) % n]
    p, q = x.index(a), x.index(b)
    lo, hi = min(p, q), max(p, q)
    if hi - lo == 1 or (lo == 0 and hi == n - 1):
        return None
    v = list(x)
    v[lo + 1:hi + 1] = reversed(v[lo + 1:hi + 1])
    return v

def op_2opt(x, xk, rng):
    """Biến thể khảo sát: 2-opt ngẫu nhiên, đảo đoạn x[i..j] với 1 <= i < j <= n-1. Không dùng xk."""
    n = len(x)
    i, j = sorted(rng.sample(range(1, n), 2))
    v = list(x)
    v[i:j + 1] = reversed(v[i:j + 1])
    return v

def op_swap(x, xk, rng):
    """Biến thể khảo sát: đổi chỗ hai thành phố ở hai vị trí khác nhau (không đụng vị trí 0)."""
    n = len(x)
    i, j = rng.sample(range(1, n), 2)
    v = list(x)
    v[i], v[j] = v[j], v[i]
    return v

def op_insert(x, xk, rng):
    """Biến thể khảo sát: lấy thành phố ở vị trí i chèn vào vị trí j (không đụng vị trí 0)."""
    n = len(x)
    i, j = rng.sample(range(1, n), 2)
    v = list(x)
    city = v.pop(i)
    v.insert(j, city)
    return v

OPERATORS = {"borrow": op_borrow, "2opt": op_2opt, "swap": op_swap, "insert": op_insert}

def fitness(length):
    """Độ thích nghi của tuyến có độ dài không âm."""
    return 1.0 / (1.0 + length)

def _is_improvement(candidate, current):
    return candidate < current and not math.isclose(candidate, current, rel_tol=IMPROVEMENT_REL_TOLERANCE)

class ABC_TSP:
    """
    ABC chia bước. Dùng: tạo đối tượng, gọi step() tới khi is_done(), rồi đọc result().
    status (hợp đồng mục 2): "dang_chay", "du_MCN" (chạy đủ MCN chu kỳ), "da_dung".
    """
    def __init__(self, D, SN=20, limit=100, MCN=1000, operator="borrow", seed=0, start=0):
        t0 = time.perf_counter()
        # --- Kiểm tra tham số ---
        n = len(D)
        if n < 4:
            raise ValueError("ABC cần ít nhất 4 thành phố.")
        validate_distance_matrix(D)
        for name, value, low in (("SN", SN, 2), ("limit", limit, 0), ("MCN", MCN, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} phải là số nguyên lớn hơn hoặc bằng {low}.")
        if operator not in OPERATORS:
            raise ValueError(f"Toán tử '{operator}' không hợp lệ. Chỉ nhận: {', '.join(OPERATORS)}.")
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < n:
            raise ValueError("Thành phố xuất phát start phải là số nguyên trong khoảng 0..n-1.")
        self.D = D
        self.n = n
        self.SN = SN
        self.limit = limit
        self.MCN = MCN
        self.operator = operator
        self.op = OPERATORS[operator]
        self.seed = seed
        self.start = start
        self.rng = random.Random(seed)

        # Bộ đếm cho nhật ký chạy
        self.status = "dang_chay"
        self.cycles_run = 0
        self.evals = 0
        self.tries = 0
        self.noop = 0
        self.scouts = 0
        self.best_updates = 0
        self.last_improve_cycle = 0
        self.history = []
        self.p_min = []
        self.p_max = []
        # Khởi tạo SN tuyến ngẫu nhiên 
        self.X = [self._random_source() for _ in range(SN)]
        self.L = [self._evaluate(x) for x in self.X]
        self.trial = [0] * SN
        # Ghi nhớ nghiệm tốt nhất ban đầu (không tính là một lần cập nhật)
        b = min(range(SN), key=lambda i: self.L[i])
        self.best_tour = list(self.X[b])
        self.best_length = self.L[b]
        self.time = time.perf_counter() - t0   

    def step(self):
        """Chạy đúng một chu kỳ ABC hoàn chỉnh. Không làm gì nếu thuật toán đã dừng."""
        if self.status != "dang_chay":
            return
        t0 = time.perf_counter()
        cycle = self.cycles_run + 1
        # 1. Pha ong thợ:
        for i in range(self.SN):
            self._neighbour_greedy(i)
        # 2. Pha ong quan sát: 
        p = self._probabilities()
        i = t = 0
        while t < self.SN:                      
            if self.rng.random() < p[i]:
                self._neighbour_greedy(i)
                t += 1
            i = (i + 1) % self.SN
        # 3. Ghi nhớ nghiệm tốt nhất
        self._memorize(cycle)
        # 4. Pha ong trinh sát: tối đa một nguồn mỗi chu kỳ
        s = max(range(self.SN), key=lambda j: self.trial[j])
        if self.trial[s] > self.limit:
            self.X[s] = self._random_source()
            self.L[s] = self._evaluate(self.X[s])
            self.trial[s] = 0
            self.scouts += 1
        # 5. Cập nhật bộ đếm và kiểm tra điều kiện dừng
        self.cycles_run = cycle
        self.history.append(self.best_length)
        self.p_min.append(min(p))
        self.p_max.append(max(p))
        if self.cycles_run >= self.MCN:
            self._memorize(cycle)             
            self.history[-1] = self.best_length
            self.status = "du_MCN"
        self.time += time.perf_counter() - t0

    def progress(self):
        return {
            "status": self.status,
            "cycles_run": self.cycles_run,
            "mcn_set": self.MCN,
            "best_length": self.best_length,
            "evals": self.evals,
            "best_updates": self.best_updates,
        }

    def is_done(self):
        return self.status != "dang_chay"

    def stop(self):
        """Người dùng bấm Dừng."""
        if self.status == "dang_chay":
            self.status = "da_dung"

    def result(self):
        return {
            "algorithm": "abc",
            "operator": self.operator,
            "n": self.n,
            "SN": self.SN,
            "limit": self.limit,
            "mcn_set": self.MCN,
            "seed": self.seed,
            "status": self.status,
            "tour": list(self.best_tour),
            "length": self.best_length,
            "cycles_run": self.cycles_run,
            "evals": self.evals,
            "tries": self.tries,
            "noop": self.noop,
            "scouts": self.scouts,
            "best_updates": self.best_updates,
            "last_improve_cycle": self.last_improve_cycle,
            "history": list(self.history),
            "p_min": list(self.p_min),
            "p_max": list(self.p_max),
            "time": self.time,
        }

    def run(self):
        """Chạy tới khi dừng rồi trả result(). Dùng cho dòng lệnh và thực nghiệm."""
        while not self.is_done():
            self.step()
        return self.result()

    def _random_source(self):
        """Tạo hoán vị ngẫu nhiên bắt đầu tại thành phố xuất phát."""
        rest = [c for c in range(self.n) if c != self.start]
        self.rng.shuffle(rest)
        return [self.start] + rest

    def _evaluate(self, tour):
        """Tính độ dài tuyến và đếm một lần đánh giá hàm mục tiêu."""
        self.evals += 1
        return tour_length(tour, self.D)

    def _neighbour_greedy(self, i):
        k = self.rng.randrange(self.SN - 1)
        if k >= i:
            k += 1                               # bảo đảm k != i
        v = self.op(self.X[i], self.X[k], self.rng)
        self.tries += 1
        if v is None:
            self.noop += 1
            self.trial[i] += 1
            return False
        lv = self._evaluate(v)
        if _is_improvement(lv, self.L[i]):
            self.X[i], self.L[i], self.trial[i] = v, lv, 0
            return True
        self.trial[i] += 1
        return False

    def _probabilities(self):
        """Xác suất chấp nhận nguồn i trong một lượt xét của ong quan sát."""
        fit = [fitness(length) for length in self.L]
        m = max(fit)
        return [0.1 + 0.9 * f / m for f in fit]

    def _memorize(self, cycle):
        """Ghi nhớ nghiệm tốt nhất; đếm số lần nghiệm tốt nhất được thay sau khởi tạo."""
        b = min(range(self.SN), key=lambda i: self.L[i])
        if _is_improvement(self.L[b], self.best_length):
            self.best_length = self.L[b]
            self.best_tour = list(self.X[b])
            self.best_updates += 1
            self.last_improve_cycle = cycle

if __name__ == "__main__":
    # Chạy thử: python abc_tsp.py
    from data import generate_cities
    from tsp import distance_matrix
    D = distance_matrix(generate_cities(30, "uniform", seed=1))
    for name in OPERATORS:
        r = ABC_TSP(D, operator=name, MCN=300, seed=0).run()
        print(f"{name:6s}: {r['status']}, dài {r['length']:.2f}, {r['cycles_run']} chu kỳ, "
              f"{r['evals']} lần đánh giá, {r['scouts']} lần trinh sát, "
              f"cập nhật tốt nhất {r['best_updates']} lần (lần cuối ở chu kỳ {r['last_improve_cycle']})")