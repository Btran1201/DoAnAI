import csv
import math
import random
KINDS = ("uniform", "cluster", "circle")
CLUSTER_K = 4
CLUSTER_SIGMA = 6.0
CIRCLE_RADIUS_RATIO = 0.4
MIN_CITIES_FILE = 4

def _check_n(n, min_n):
    """Kiểm tra n là số nguyên và không nhỏ hơn min_n."""
    # Loại bool vì đây là kiểu con của int.
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("Số thành phố n phải là số nguyên.")
    if n < min_n:
        raise ValueError(f"Số thành phố n phải lớn hơn hoặc bằng {min_n}, đang là {n}.")

def _clip(value, low, high):
    """Giữ value nằm trong đoạn [low, high]."""
    return max(low, min(high, value))

def generate_cities(n, kind, seed, size=100.0):
    """Sinh n điểm theo seed trong hình vuông cạnh size.
    Hỗ trợ phân bố đều, theo cụm và vòng tròn.
    """
    _check_n(n, 2)
    if kind not in KINDS:
        raise ValueError(f"Kiểu phân bố '{kind}' không hợp lệ. Chỉ nhận: {', '.join(KINDS)}.")
    if (isinstance(size, bool) or not isinstance(size, (int, float))
            or size <= 0 or not math.isfinite(size)):
        raise ValueError("Kích thước vùng size phải là số dương hữu hạn.")

    size = float(size)
    rng = random.Random(seed)

    if kind == "uniform":
        return _generate_uniform(n, size, rng)
    if kind == "cluster":
        return _generate_cluster(n, size, rng)
    return _generate_circle(n, size, rng)

def _generate_uniform(n, size, rng):
    """Mỗi tọa độ lấy ngẫu nhiên đều trong [0, size]."""
    return [(rng.uniform(0.0, size), rng.uniform(0.0, size)) for _ in range(n)]

def _generate_cluster(n, size, rng):
    """Chia điểm lần lượt vào từng cụm và giữ tọa độ trong vùng."""
    sigma = CLUSTER_SIGMA * size / 100.0
    low, high = 0.15 * size, 0.85 * size
    centers = [(rng.uniform(low, high), rng.uniform(low, high)) for _ in range(CLUSTER_K)]

    cities = []
    for i in range(n):
        cx, cy = centers[i % CLUSTER_K]
        x = _clip(rng.gauss(cx, sigma), 0.0, size)
        y = _clip(rng.gauss(cy, sigma), 0.0, size)
        cities.append((x, y))
    return cities

def _generate_circle(n, size, rng):
    """Tạo các điểm cách đều trên vòng tròn rồi xáo thứ tự theo seed."""
    radius = CIRCLE_RADIUS_RATIO * size
    center = size / 2.0
    cities = []
    for k in range(n):
        angle = 2.0 * math.pi * k / n
        cities.append((center + radius * math.cos(angle), center + radius * math.sin(angle)))
    rng.shuffle(cities)
    return cities

def circle_optimal_length(n, radius):
    """Tính chu vi đa giác đều nội tiếp qua n thành phố."""
    _check_n(n, 2)
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or radius < 0:
        raise ValueError("Bán kính radius phải là số không âm.")
    return 2.0 * n * radius * math.sin(math.pi / n)

def load_cities_csv(path):
    """Đọc CSV UTF-8 có hai cột x,y, chấp nhận tiêu đề và BOM.
    Bỏ qua dòng trống và yêu cầu ít nhất bốn thành phố.
    """
    cities = []
    seen_content = False
    try:
        # utf-8-sig bỏ BOM do Excel có thể thêm.
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for line_no, row in enumerate(reader, start=1):
                cells = [cell.strip() for cell in row]

                if not cells or all(cell == "" for cell in cells):
                    continue

                if not seen_content:
                    seen_content = True
                    if [cell.lower() for cell in cells] == ["x", "y"]:
                        continue

                if len(cells) != 2:
                    raise ValueError(
                        f"Dòng {line_no}: cần đúng 2 giá trị x,y nhưng có {len(cells)} giá trị."
                    )
                try:
                    x = float(cells[0])
                    y = float(cells[1])
                except ValueError:
                    raise ValueError(
                        f"Dòng {line_no}: '{','.join(cells)}' không phải hai số thực."
                    ) from None
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError(f"Dòng {line_no}: tọa độ phải là số hữu hạn.")

                cities.append((x, y))
    except OSError as e:
        raise ValueError(f"Không mở được file '{path}': {e}") from None
    except UnicodeDecodeError:
        raise ValueError(f"File '{path}' không phải văn bản UTF-8.") from None

    if len(cities) < MIN_CITIES_FILE:
        raise ValueError(
            f"File cần ít nhất {MIN_CITIES_FILE} thành phố, hiện chỉ có {len(cities)}."
        )
    return cities

def save_cities_csv(cities, path):
    """Ghi tọa độ ra CSV với tiêu đề x,y."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for x, y in cities:
            # repr giữ đủ độ chính xác để đọc lại.
            writer.writerow([repr(float(x)), repr(float(y))])

if __name__ == "__main__":
    for kind in KINDS:
        pts = generate_cities(6, kind, seed=1)
        print(kind, [(round(x, 2), round(y, 2)) for x, y in pts])
    print("Độ dài tối ưu khi 8 thành phố trên vòng tròn bán kính 40:",
          round(circle_optimal_length(8, 40.0), 4))