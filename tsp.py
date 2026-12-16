"""Các hàm dùng chung cho TSP đối xứng."""

import math


def validate_distance_matrix(D):
    """Kiểm tra ma trận chi phí của TSP đối xứng."""
    n = len(D)
    if any(len(row) != n for row in D):
        raise ValueError("Ma trận khoảng cách D phải là ma trận vuông n × n.")
    for i, row in enumerate(D):
        for j, distance in enumerate(row):
            if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                    or not math.isfinite(distance) or distance < 0):
                raise ValueError("Khoảng cách phải là số hữu hạn và không âm.")
            if i == j and distance != 0:
                raise ValueError("Đường chéo của ma trận khoảng cách phải bằng 0.")
            if j < i and distance != D[j][i]:
                raise ValueError("Ma trận khoảng cách phải đối xứng.")


def distance_matrix(cities):
    """Tính ma trận khoảng cách Euclid đối xứng."""
    n = len(cities)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = cities[i]
        for j in range(i + 1, n):
            xj, yj = cities[j]
            d = math.hypot(xi - xj, yi - yj)
            D[i][j] = d
            D[j][i] = d
    return D


def tour_length(tour, D):
    """Tính độ dài chu trình, kể cả cạnh về điểm xuất phát."""
    n = len(tour)
    total = 0.0
    for i in range(n):
        total += D[tour[i]][tour[(i + 1) % n]]
    return total


def is_valid_tour(tour, n, start=0):
    """Kiểm tra tuyến bắt đầu tại start và đi qua mỗi thành phố đúng một lần."""
    if n < 1 or len(tour) != n:
        return False
    # Loại bool vì đây là kiểu con của int.
    for city in tour:
        if isinstance(city, bool) or not isinstance(city, int):
            return False
    if tour[0] != start:
        return False
    return sorted(tour) == list(range(n))


def gap_percent(length, reference):
    """Tính độ lệch phần trăm so với mốc dương.
    Mốc tối ưu cho độ lệch chính xác, cận dưới cho cận trên của độ lệch.
    Trả về None khi thiếu giá trị hoặc mốc không dương.
    """
    if length is None or reference is None or reference <= 0:
        return None
    return (length - reference) / reference * 100.0


if __name__ == "__main__":
    cities = [(0, 0), (4, 0), (4, 3), (0, 3), (2, 5)]
    names = "ABCDE"
    D = distance_matrix(cities)
    print("Ma trận khoảng cách D:")
    for i, row in enumerate(D):
        print(" ", names[i], [round(d, 2) for d in row])
    for tour in ([0, 1, 2, 3, 4], [0, 1, 2, 4, 3]):
        label = " ".join(names[c] for c in tour)
        print(f"Tuyến {label}: dài {tour_length(tour, D):.2f}, hợp lệ = {is_valid_tour(tour, 5)}")
    print("Độ lệch của 19,21 so với 15,66:", round(gap_percent(19.21, 15.66), 2), "%")
