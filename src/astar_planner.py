"""
astar_planner.py — A* Delivery Path Planning (Module 3)
=======================================================
Plans shortest safe routes on the 10x10 grid, avoiding no-fly cells.
Supports variable move costs (commercial corridors cost 0.8).
"""

import heapq
from typing import List, Tuple, Optional, Dict
from src.grid_model import GridCell, get_neighbors, manhattan


def _move_cost(grid: List[List[GridCell]], nr: int, nc: int) -> float:
    """Cost to enter cell (nr, nc). Commercial corridors are cheaper."""
    cell = grid[nr][nc]
    if cell.zone == "Commercial":
        return 0.8
    return 1.0


def astar(start: Tuple[int, int], goal: Tuple[int, int],
          grid: List[List[GridCell]]) -> Dict:
    """
    A* search from start to goal on the grid.

    Parameters
    ----------
    start : (row, col)
    goal  : (row, col)
    grid  : 10x10 list-of-lists of GridCell

    Returns
    -------
    dict with keys:
        found    : bool
        path     : list of (row, col) from start to goal (inclusive)
        cost     : float total path cost
        explored : int number of nodes expanded
        message  : str human-readable result
    """
    if grid[start[0]][start[1]].no_fly:
        return {"found": False, "path": [], "cost": 0, "explored": 0,
                "message": f"Start {start} is a no-fly zone."}
    if grid[goal[0]][goal[1]].no_fly:
        return {"found": False, "path": [], "cost": 0, "explored": 0,
                "message": f"Goal {goal} is a no-fly zone."}

    # Priority queue: (f_cost, counter, (row, col))
    counter = 0
    open_set = [(manhattan(start, goal), counter, start)]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_cost: Dict[Tuple[int, int], float] = {start: 0.0}
    closed = set()
    explored = 0

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal:
            # Reconstruct path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return {
                "found": True,
                "path": path,
                "cost": round(g_cost[goal], 2),
                "explored": explored,
                "message": f"Path found: {len(path)} cells, cost {g_cost[goal]:.2f}",
            }

        if current in closed:
            continue
        closed.add(current)
        explored += 1

        for nr, nc in get_neighbors(current[0], current[1]):
            if (nr, nc) in closed:
                continue
            if grid[nr][nc].no_fly:
                continue

            tentative_g = g_cost[current] + _move_cost(grid, nr, nc)
            if tentative_g < g_cost.get((nr, nc), float("inf")):
                came_from[(nr, nc)] = current
                g_cost[(nr, nc)] = tentative_g
                f = tentative_g + manhattan((nr, nc), goal)
                counter += 1
                heapq.heappush(open_set, (f, counter, (nr, nc)))

    return {
        "found": False,
        "path": [],
        "cost": 0,
        "explored": explored,
        "message": f"No path from {start} to {goal} — blocked by no-fly zones.",
    }


def plan_delivery_route(hub: Tuple[int, int],
                        pickup: Tuple[int, int],
                        dropoff: Tuple[int, int],
                        grid: List[List[GridCell]]) -> Dict:
    """
    Plan a full delivery route: hub → pickup → dropoff → hub.
    Returns combined path, total cost, and per-segment details.
    """
    seg1 = astar(hub, pickup, grid)
    seg2 = astar(pickup, dropoff, grid)
    seg3 = astar(dropoff, hub, grid)

    segments = [seg1, seg2, seg3]
    all_found = all(s["found"] for s in segments)

    # Build combined path (avoid duplicating junction cells)
    combined_path = []
    for i, seg in enumerate(segments):
        if seg["found"]:
            path = seg["path"] if i == 0 else seg["path"][1:]  # skip dup
            combined_path.extend(path)

    total_cost = sum(s["cost"] for s in segments)
    total_explored = sum(s["explored"] for s in segments)

    if all_found:
        msg = (f"Delivery route planned: {len(combined_path)} cells, "
               f"cost {total_cost:.2f}")
    else:
        failed = [i + 1 for i, s in enumerate(segments) if not s["found"]]
        msg = f"Route partially failed at segment(s) {failed}."

    dropoff_idx = 0
    pickup_idx = 0
    if all_found:
        pickup_idx = len(seg1["path"]) - 1
        dropoff_idx = len(seg1["path"]) - 1 + len(seg2["path"]) - 1

    return {
        "found": all_found,
        "path": combined_path,
        "cost": round(total_cost, 2),
        "explored": total_explored,
        "segments": segments,
        "pickup_idx": pickup_idx,
        "dropoff_idx": dropoff_idx,
        "message": msg,
    }


if __name__ == "__main__":
    from src.grid_model import build_default_grid
    grid = build_default_grid()
    # Test: hub(1,2) → pickup(4,4) → dropoff(6,8) → hub(1,2)
    result = plan_delivery_route((1, 2), (4, 4), (6, 8), grid)
    print(result["message"])
    print("Path:", result["path"])
