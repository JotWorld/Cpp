import math
import numpy as np
from typing import List, Tuple
from collections import deque

CELL_SIZE_M = 1.0
INPUT_IS_GEO = True
REFERENCE_LAT = None
REFERENCE_LON = None
EARTH_R = 6371000.0

def meters_to_local_xy(lat0: float, lon0: float, lat: float, lon: float) -> Tuple[float, float]:
    lat0r = math.radians(lat0)
    dlat = math.radians(lat - lat0)
    dlon = math.radians(lon - lon0)
    y = EARTH_R * dlat
    x = EARTH_R * math.cos(lat0r) * dlon
    return x, y

def geo_or_xy_to_xy(points: List[Tuple[float, float]], lat0: float, lon0: float, input_is_geo: bool) -> List[Tuple[float, float]]:
    if not input_is_geo:
        return points
    res = []
    for lat, lon in points:
        x, y = meters_to_local_xy(lat0, lon0, lat, lon)
        res.append((x, y))
    return res

def dist_point_to_segment(px, py, x1, y1, x2, y2):
    vx, vy = x2 - x1, y2 - y1
    wx, wy = px - x1, py - y1
    vv = vx*vx + vy*vy
    if vv < 1e-20:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, (wx*vx + wy*vy) / vv))
    cx, cy = x1 + t*vx, y1 + t*vy
    return math.hypot(px - cx, py - cy)

def point_on_polygon_edge(x: float, y: float, poly, eps=1e-6) -> bool:
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if dist_point_to_segment(x, y, x1, y1, x2, y2) <= eps:
            return True
    return False

def point_in_polygon_inclusive(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    if point_on_polygon_edge(x, y, poly, eps=1e-6):
        return True
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1
            if x <= xin + 1e-12:
                inside = not inside
    return inside

def bbox_of_polygons(polys: List[List[Tuple[float, float]]]) -> Tuple[float, float, float, float]:
    xs, ys = [], []
    for poly in polys:
        for x, y in poly:
            xs.append(x); ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)

def find_nearest_free_cell(start_r: int, start_c: int, inside_room: np.ndarray, grid: np.ndarray, max_radius: int = 200):
    n_rows, n_cols = grid.shape
    def ok(r, c):
        return 0 <= r < n_rows and 0 <= c < n_cols
    q = deque()
    seen = set()
    q.append((start_r, start_c, 0))
    seen.add((start_r, start_c))
    dirs = [(-1,0),(0,-1),(1,0),(0,1)]
    while q:
        r, c, d = q.popleft()
        if d > max_radius:
            break
        if ok(r,c) and inside_room[r,c] and grid[r,c] != 1:
            return r, c
        for dr, dc in dirs:
            rr, cc = r+dr, c+dc
            if ok(rr,cc) and (rr,cc) not in seen:
                seen.add((rr,cc))
                q.append((rr,cc,d+1))
    return None

def rasterize_room(
    room_polygon_in: List[Tuple[float, float]],
    obstacles_in: List[List[Tuple[float, float]]],
    start_in: Tuple[float, float],
    goal_in: Tuple[float, float],
    input_is_geo: bool = True,
    cell_size_m: float = 1.0
) -> np.ndarray:
    global REFERENCE_LAT, REFERENCE_LON
    if input_is_geo:
        if REFERENCE_LAT is None or REFERENCE_LON is None:
            REFERENCE_LAT, REFERENCE_LON = room_polygon_in[0]
        room_xy = geo_or_xy_to_xy(room_polygon_in, REFERENCE_LAT, REFERENCE_LON, True)
        obstacles_xy = [geo_or_xy_to_xy(o, REFERENCE_LAT, REFERENCE_LON, True) for o in obstacles_in]
        start_xy = geo_or_xy_to_xy([start_in], REFERENCE_LAT, REFERENCE_LON, True)[0]
        goal_xy = geo_or_xy_to_xy([goal_in], REFERENCE_LAT, REFERENCE_LON, True)[0]
    else:
        room_xy = room_polygon_in
        obstacles_xy = obstacles_in
        start_xy = start_in
        goal_xy = goal_in
    x_min, y_min, x_max, y_max = bbox_of_polygons([room_xy])
    pad = cell_size_m * 1.0
    x_min -= pad; y_min -= pad; x_max += pad; y_max += pad
    n_rows = int(math.ceil((y_max - y_min) / cell_size_m))
    n_cols = int(math.ceil((x_max - x_min) / cell_size_m))
    grid = np.zeros((n_rows, n_cols), dtype=int)
    inside_room = np.zeros_like(grid, dtype=bool)
    for r in range(n_rows):
        y_center = y_max - (r + 0.5) * cell_size_m
        for c in range(n_cols):
            x_center = x_min + (c + 0.5) * cell_size_m
            if point_in_polygon_inclusive(x_center, y_center, room_xy):
                inside_room[r, c] = True
    walls = np.zeros_like(grid, dtype=bool)
    dirs = [(-1, 0), (0, -1), (1, 0), (0, 1)]
    for r in range(n_rows):
        for c in range(n_cols):
            if not inside_room[r, c]:
                continue
            for dr, dc in dirs:
                rr = r + dr
                cc = c + dc
                if rr < 0 or rr >= n_rows or cc < 0 or cc >= n_cols or (not inside_room[rr, cc]):
                    walls[r, c] = True
                    break
    obstacles_mask = np.zeros_like(grid, dtype=bool)
    for obs in obstacles_xy:
        for r in range(n_rows):
            y_center = y_max - (r + 0.5) * cell_size_m
            for c in range(n_cols):
                x_center = x_min + (c + 0.5) * cell_size_m
                if point_in_polygon_inclusive(x_center, y_center, obs):
                    obstacles_mask[r, c] = True
    grid[walls] = 1
    grid[obstacles_mask] = 1
    def xy_to_rc(xy: Tuple[float, float]) -> Tuple[int, int]:
        x, y = xy
        r = int(math.floor((y_max - y) / cell_size_m))
        c = int(math.floor((x - x_min) / cell_size_m))
        return r, c
    rS, cS = xy_to_rc(start_xy)
    rG, cG = xy_to_rc(goal_xy)
    def check_idx(r, c):
        return 0 <= r < n_rows and 0 <= c < n_cols
    if not check_idx(rS, cS):
        raise ValueError("Старт вне рабочей области растеризации.")
    if not check_idx(rG, cG):
        raise ValueError("Цель вне рабочей области растеризации.")
    def try_place(label, r, c):
        if inside_room[r, c] and grid[r, c] != 1:
            return r, c
        found = find_nearest_free_cell(r, c, inside_room, grid, max_radius=200)
        if not found:
            raise ValueError(f"{label}: нет доступной свободной клетки поблизости.")
        return found
    rS, cS = try_place("Старт", rS, cS)
    rG, cG = try_place("Цель",  rG, cG)
    grid[rS, cS] = 2
    grid[rG, cG] = 3
    return grid

if __name__ == "__main__":
    room_polygon_geo = [
        (55.000100, 37.000000),
        (55.000100, 37.000200),
        (55.000000, 37.000200),
        (55.000000, 37.000000),
    ]
    obstacles_geo = [[
        (55.000070, 37.000080),
        (55.000070, 37.000120),
        (55.000040, 37.000120),
        (55.000040, 37.000080),
    ]]
    start_geo = (55.000090, 37.000030)
    goal_geo  = (55.000010, 37.000100)

    grid = rasterize_room(
        room_polygon_in=room_polygon_geo,
        obstacles_in=obstacles_geo,
        start_in=start_geo,
        goal_in=goal_geo,
        input_is_geo=True,
        cell_size_m=CELL_SIZE_M
    )

    # Сохраняем в файл и загружаем обратно
    import os
    os.makedirs("maps", exist_ok=True)

    map_index = 6  # номер карты, можешь выбрать сам
    with open(f"maps/map{map_index}.npy", "wb") as f:
        np.save(f, grid)

    grid_loaded = None
    with open(f"maps/map{map_index}.npy", "rb") as f:
        grid_loaded = np.load(f)

    print("Сохранённая карта:")
    print(grid_loaded)
