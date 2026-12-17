"""Giải TSP bằng A* trên trạng thái (thành phố hiện tại, tập đã thăm).
Ba heuristic kiên định cho phép bỏ qua trạng thái đã đóng.
"""
import heapq
import itertools
import math
import time
from tsp import validate_distance_matrix
# U là tập thành phố chưa thăm.
def h_zero(c, U, D, start):
    """Heuristic bằng 0, tương đương tìm kiếm UCS."""
    return 0.0

def h_min(c, U, D, start):
    """Cộng cận dưới của chi phí rời thành phố hiện tại và từng thành phố chưa thăm.
    Khi U rỗng, trả về chi phí quay lại điểm xuất phát.
    """
    if not U:
        return D[c][start]
    total = min(D[c][u] for u in U)
    for u in U:
        best = D[u][start]
        for w in U:
            if w != u and D[u][w] < best:
                best = D[u][w]
        total += best
    return total

def prim_mst_weight(nodes, D):
    """Tính trọng số cây khung nhỏ nhất bằng thuật toán Prim, O(k²)."""
    nodes = list(nodes)
    k = len(nodes)
    if k <= 1:
        return 0.0
    in_tree = [False] * k
    best = [math.inf] * k  # Cạnh rẻ nhất nối đỉnh i vào cây.
    best[0] = 0.0
    total = 0.0
    for _ in range(k):
        j = -1
        bj = math.inf
        for i in range(k):
            if not in_tree[i] and best[i] < bj:
                bj = best[i]
                j = i
        in_tree[j] = True
        total += bj
        uj = nodes[j]
        for i in range(k):
            if not in_tree[i]:
                d = D[uj][nodes[i]]
                if d < best[i]:
                    best[i] = d
    return total

def h_mst(c, U, D, start):
    """Tính trọng số MST trên thành phố hiện tại, điểm xuất phát và các đỉnh chưa thăm."""
    nodes = set(U)
    nodes.add(c)
    nodes.add(start)
    return prim_mst_weight(nodes, D)

HEURISTICS = {"h0": h_zero, "h_min": h_min, "h_mst": h_mst}

class AStarSearch:
    """Chạy A* từng bước với giới hạn số nút và thời gian."""
    def __init__(self, D, heuristic="h_min", start=0, max_expanded=200000, time_limit=30.0):
        t0 = time.perf_counter()

        n = len(D)
        if n < 2:
            raise ValueError("A* cần ít nhất 2 thành phố.")
        validate_distance_matrix(D)
        if heuristic not in HEURISTICS:
            raise ValueError(f"Heuristic '{heuristic}' không hợp lệ. Chỉ nhận: {', '.join(HEURISTICS)}.")
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < n:
            raise ValueError("Thành phố xuất phát start phải là số nguyên trong khoảng 0..n-1.")
        if isinstance(max_expanded, bool) or not isinstance(max_expanded, int) or max_expanded < 1:
            raise ValueError("Số nút mở rộng tối đa phải là số nguyên dương.")
        if (isinstance(time_limit, bool) or not isinstance(time_limit, (int, float))
                or time_limit <= 0 or not math.isfinite(time_limit)):
            raise ValueError("Thời gian tối đa phải là số dương hữu hạn (giây).")

        self.D = D
        self.n = n
        self.start = start
        self.heuristic_name = heuristic
        self.h = HEURISTICS[heuristic]
        self.max_expanded = max_expanded
        self.time_limit = float(time_limit)

        self.full_mask = (1 << n) - 1  # Mặt nạ khi đã thăm đủ thành phố.
        self.counter = itertools.count()  # Phá hòa khi hai nút có cùng f.
        # fringe lưu f, thứ tự, g, trạng thái và trạng thái cha.
        self.fringe = []
        # closed lưu g và trạng thái cha theo từng trạng thái đã đóng.
        self.closed = {}
        self.expanded = 0
        self.generated = 0
        self.max_fringe = 0
        self.reopen_seen = 0
        self.status = "dang_chay"
        self.limit = None
        self.tour = None
        self.length = None

        mask0 = 1 << start
        U0 = frozenset(i for i in range(n) if i != start)
        f0 = self.h(start, U0, D, start)
        heapq.heappush(self.fringe, (f0, next(self.counter), 0.0, start, mask0, -1, 0))
        self.generated = 1
        self.max_fringe = 1

        self.time = time.perf_counter() - t0

    def step(self):
        """Mở rộng tối đa một nút nếu thuật toán còn hoạt động."""
        if self.status != "dang_chay":
            return
        t0 = time.perf_counter()
        self._expand_one()
        if self.status == "dang_chay" and self.expanded == self.max_expanded:
            # Lấy nút đích không tính vào số nút mở rộng.
            self._expand_one()
        self.time += time.perf_counter() - t0
        if self.status == "dang_chay" and self.time >= self.time_limit:
            self.status, self.limit = "vuot_gioi_han", "thoi_gian"

    def progress(self):
        """Trả tiến độ tìm kiếm và cận dưới hiện tại."""
        return {
            "status": self.status,
            "expanded": self.expanded,
            "generated": self.generated,
            "fringe_size": len(self.fringe),
            "time": self.time,
            "lower_bound": self._lower_bound(),
        }

    def is_done(self):
        return self.status != "dang_chay"

    def stop(self):
        """Người dùng bấm Dừng."""
        if self.status == "dang_chay":
            self.status = "da_dung"

    def result(self):
        return {
            "algorithm": "astar",
            "heuristic": self.heuristic_name,
            "n": self.n,
            "status": self.status,
            "limit": self.limit,
            "tour": list(self.tour) if self.tour is not None else None,
            "length": self.length,
            "lower_bound": self._lower_bound(),
            "expanded": self.expanded,
            "generated": self.generated,
            "max_fringe": self.max_fringe,
            "reopen_seen": self.reopen_seen,
            "time": self.time,
        }

    def _expand_one(self):
        """Lấy nút có f nhỏ nhất còn hợp lệ để xét."""
        D, n, start = self.D, self.n, self.start
        while True:
            if not self.fringe:
                self.status = "khong_co_nghiem"
                return
            _, _, g, c, mask, pc, pmask = self.fringe[0]
            # Đã đi đủ thành phố và quay về điểm xuất phát.
            if c == start and mask == self.full_mask:
                heapq.heappop(self.fringe)
                self.length = g
                self.tour = self._build_tour(pc, pmask)
                self.status = "toi_uu"
                return

            key = (c, mask)
            if key in self.closed:
                heapq.heappop(self.fringe)
                if g < self.closed[key][0] - 1e-9:
                    self.reopen_seen += 1
                continue
            if self.expanded >= self.max_expanded:
                self.status, self.limit = "vuot_gioi_han", "so_nut"
                return
            heapq.heappop(self.fringe)
            break

        self.closed[key] = (g, (pc, pmask))
        self.expanded += 1

        if mask == self.full_mask:
            # Đã thăm đủ thành phố nên chỉ còn cạnh quay về.
            g2 = g + D[c][start]
            heapq.heappush(self.fringe, (g2, next(self.counter), g2, start, mask, c, mask))
            self.generated += 1
        else:
            U = frozenset(i for i in range(n) if not (mask >> i) & 1)
            for x in U:
                mask2 = mask | (1 << x)
                if (x, mask2) in self.closed:
                    continue
                g2 = g + D[c][x]
                f2 = g2 + self.h(x, U - {x}, D, start)
                heapq.heappush(self.fringe, (f2, next(self.counter), g2, x, mask2, c, mask))
                self.generated += 1

        if len(self.fringe) > self.max_fringe:
            self.max_fringe = len(self.fringe)

    def _build_tour(self, c, mask):
        """Dựng tuyến bằng cách lần ngược trạng thái cha, từ thành phố cuối về start."""
        path = []
        while c != -1:
            path.append(c)
            c, mask = self.closed[(c, mask)][1]
        path.reverse()
        return path

    def _lower_bound(self):
        """Lấy f nhỏ nhất còn hợp lệ trong fringe làm cận dưới."""
        if self.status == "toi_uu":
            return self.length
        while self.fringe:
            f, _, g, c, mask, _, _ = self.fringe[0]
            is_goal = (c == self.start and mask == self.full_mask)
            if not is_goal and (c, mask) in self.closed:
                heapq.heappop(self.fringe)
                continue
            return f
        return None

def astar_tsp(D, heuristic="h_min", start=0, max_expanded=200000, time_limit=30.0):
    """Chạy A* đến khi kết thúc và trả về kết quả."""
    search = AStarSearch(D, heuristic, start, max_expanded, time_limit)
    while not search.is_done():
        search.step()
    return search.result()

if __name__ == "__main__":
    from tsp import distance_matrix
    cities = [(0, 0), (4, 0), (4, 3), (0, 3), (2, 5)]
    D = distance_matrix(cities)
    for name in HEURISTICS:
        r = astar_tsp(D, heuristic=name)
        tour = " ".join("ABCDE"[i] for i in r["tour"])
        print(f"{name:6s}: {r['status']}, tuyến {tour}, dài {r['length']:.2f}, "
              f"mở rộng {r['expanded']} nút, sinh {r['generated']} nút")