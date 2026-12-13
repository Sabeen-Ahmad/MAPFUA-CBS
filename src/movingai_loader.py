"""
Loader for MovingAI Lab MAPF (.map) benchmark files.
Supports full maps or rectangular sub-bay crops for tractable exact CBS benchmarking.
"""

from collections import deque


def load_movingai_map(map_path, crop=None):
    """
    Parse a MovingAI .map file into (dimensions, obstacles, free_cells).

    MovingAI format:
      type octile
      height H
      width W
      map
      <H rows of W chars where '.' or 'G' is traversable and '@','T','O','W' are obstacles>

    Args:
        map_path: Path to .map file.
        crop: Optional (x0, y0, crop_w, crop_h) tuple to extract a warehouse bay.
    """
    with open(map_path, "r") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]

    map_idx = lines.index("map") + 1
    grid_rows = lines[map_idx:]
    full_h = len(grid_rows)
    full_w = len(grid_rows[0])

    if crop is None:
        x0, y0, w, h = 0, 0, full_w, full_h
    else:
        x0, y0, w, h = crop

    passable = {".", "G", "S"}
    obstacles = []
    free_cells = []

    for dy in range(h):
        row = grid_rows[y0 + dy]
        for dx in range(w):
            ch = row[x0 + dx]
            if ch in passable:
                free_cells.append((dx, dy))
            else:
                obstacles.append((dx, dy))

    return [w, h], obstacles, free_cells


def preview_map(dimensions, obstacles):
    """Return an ASCII visualization of a loaded map/crop."""
    w, h = dimensions
    obs = set(obstacles)
    rows = []
    for y in range(h):
        rows.append("".join("#" if (x, y) in obs else "." for x in range(w)))
    return "\n".join(rows)


def is_map_connected(dimensions, obstacles):
    w, h = dimensions
    obs = set(obstacles)
    free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in obs]
    if not free:
        return False
    seen = {free[0]}
    q = deque([free[0]])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if 0 <= nxt[0] < w and 0 <= nxt[1] < h and nxt not in obs and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return len(seen) == len(free)
