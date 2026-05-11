"""
grid_model.py — Shared 10x10 Grid Model for AeroNet Lite
=========================================================
Each cell stores zone type, population density, facility flags, and no-fly
status.  The grid is the single source of truth shared across all modules.
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict
import random

# ── Zone colour palette (for visualisation) ────────────────────────
ZONE_COLORS = {
    "Residential": "#AED6F1",   # soft blue
    "Commercial":  "#FAD7A0",   # warm peach
    "Hospital":    "#F5B7B1",   # soft rose
    "School":      "#D5F5E3",   # mint green
    "Industrial":  "#D7DBDD",   # cool grey
    "Open":        "#FDFEFE",   # near-white
}

ZONE_TYPES = list(ZONE_COLORS.keys())

# ── Drone specs ─────────────────────────────────────────────────────
DRONE_SPECS = {
    "Light": {"cost": 1000, "payload_kg": 2, "range_cells": 12},
    "Heavy": {"cost": 1800, "payload_kg": 5, "range_cells": 20},
}


@dataclass
class GridCell:
    """Represents a single cell in the 10x10 city grid."""
    row: int
    col: int
    zone: str = "Open"
    density: int = 500
    is_hub: bool = False
    is_charging: bool = False
    is_medical_pickup: bool = False
    no_fly: bool = False
    demand: float = 0.0

    @property
    def pos(self) -> Tuple[int, int]:
        return (self.row, self.col)

    def __repr__(self):
        flags = []
        if self.is_hub:            flags.append("HUB")
        if self.is_charging:       flags.append("CHG")
        if self.is_medical_pickup: flags.append("MED")
        if self.no_fly:            flags.append("NFZ")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        return f"({self.row},{self.col}) {self.zone}{flag_str}"


def _load_real_density_data() -> list:
    """Load real US city population density values from Kaggle dataset."""
    import os
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
    path = os.path.join(data_dir, "uscitypopdensity.csv")
    if os.path.exists(path):
        try:
            import pandas as pd
            df = pd.read_csv(path)
            col = "Population Density (Persons/Square Mile)"
            if col in df.columns:
                densities = df[col].dropna().tolist()
                return [int(d) for d in densities if d > 0]
        except Exception:
            pass
    return []

_REAL_DENSITIES = _load_real_density_data()


def _density_for_zone(zone: str) -> int:
    """Assign population density from real US city data when available,
    filtered by zone-appropriate density ranges."""
    ranges = {
        "Residential": (3000, 12000),
        "Commercial":  (2000, 8000),
        "Hospital":    (1500, 4000),
        "School":      (1000, 3500),
        "Industrial":  (500, 2500),
        "Open":        (200, 1500),
    }
    lo, hi = ranges.get(zone, (200, 1500))

    if _REAL_DENSITIES:
        # Filter real densities that fall within zone range
        candidates = [d for d in _REAL_DENSITIES if lo <= d <= hi]
        if candidates:
            return random.choice(candidates)
        # If no exact match, clamp closest real density
        closest = min(_REAL_DENSITIES, key=lambda d: abs(d - (lo + hi) // 2))
        return max(lo, min(hi, closest))

    return random.randint(lo, hi)


def build_default_grid() -> List[List[GridCell]]:
    """
    Build the default 10x10 grid that satisfies ALL CSP constraints.

    Layout clusters:
      Top-left   → Residential neighbourhood + Hub(1,2) + Charging(2,3)
      Centre     → Commercial corridor
      Right      → Residential neighbourhood + Hub(5,7) + Charging(6,7)
      West       → Hospitals + Medical Pickup(5,0)
      Bot-centre → Industrial (far from schools & hospitals)

    Constraint verification:
      R1  Industrial not adjacent to School/Hospital   ✓
      R2  Every Residential ≤3 Manhattan of a Hub      ✓
      R3  Every Hub has Charging Pad ≤2 Manhattan      ✓
      R4  ≥1 Hospital has Medical Pickup ≤1 Manhattan  ✓
    """
    zones = [
        # col  0            1            2            3            4            5            6            7            8            9
        ["Residential","Residential","Commercial","Commercial","Open",      "School",    "Open",      "Open",      "Open",      "Open"],        # row 0
        ["Residential","Residential","Open",      "Commercial","Open",      "Open",      "Open",      "Open",      "Open",      "Open"],        # row 1
        ["Residential","Residential","Open",      "Open",      "Open",      "Open",      "Open",      "Open",      "Open",      "Open"],        # row 2
        ["Open",       "Open",       "Open",      "Open",      "Commercial","Commercial","Open",      "Open",      "Open",      "Open"],        # row 3
        ["Hospital",   "Hospital",   "Open",      "Open",      "Commercial","Commercial","Open",      "Open",      "Residential","Residential"],# row 4
        ["Open",       "Open",       "Open",      "Open",      "Open",      "Commercial","Open",      "Open",      "Residential","Residential"],# row 5
        ["Open",       "Open",       "Open",      "Open",      "Open",      "Open",      "Open",      "Open",      "Residential","Residential"],# row 6
        ["Open",       "Open",       "Open",      "Open",      "Open",      "Open",      "Open",      "Open",      "Open",      "School"],      # row 7
        ["Open",       "Open",       "Industrial","Industrial","Open",      "Open",      "Open",      "Open",      "Open",      "Open"],        # row 8
        ["Open",       "Open",       "Industrial","Industrial","Open",      "Open",      "Hospital",  "Open",      "Open",      "Open"],        # row 9
    ]

    random.seed(42)
    grid: List[List[GridCell]] = []

    for r in range(10):
        row_cells = []
        for c in range(10):
            zone = zones[r][c]
            cell = GridCell(
                row=r, col=c,
                zone=zone,
                density=_density_for_zone(zone),
            )
            cell.demand = round(cell.density / 1000.0 * random.uniform(0.6, 1.4), 1)
            row_cells.append(cell)
        grid.append(row_cells)

    # ── Flag special cells ──────────────────────────────────────────
    grid[1][2].is_hub = True          # serves top-left residential
    grid[5][7].is_hub = True          # serves right residential

    grid[2][3].is_charging = True     # dist to hub(1,2) = 2  ✓
    grid[6][7].is_charging = True     # dist to hub(5,7) = 1  ✓

    grid[5][0].is_medical_pickup = True  # dist to hospital(4,0) = 1  ✓

    grid[3][7].no_fly = True

    return grid


# ── Helper functions ────────────────────────────────────────────────

def get_neighbors(row: int, col: int, rows: int = 10, cols: int = 10) -> List[Tuple[int, int]]:
    """Return valid 4-directional neighbours of (row, col)."""
    result = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = row + dr, col + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            result.append((nr, nc))
    return result


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Manhattan distance between two grid positions."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def find_cells(grid: List[List[GridCell]], **kwargs) -> List[GridCell]:
    """Return all cells matching given field values."""
    results = []
    for row in grid:
        for cell in row:
            if all(getattr(cell, k) == v for k, v in kwargs.items()):
                results.append(cell)
    return results


def get_hubs(grid):
    return [c.pos for row in grid for c in row if c.is_hub]

def get_charging(grid):
    return [c.pos for row in grid for c in row if c.is_charging]

def get_hospitals(grid):
    return [c.pos for row in grid for c in row if c.zone == "Hospital"]

def get_medical_pickups(grid):
    return [c.pos for row in grid for c in row if c.is_medical_pickup]

def get_residential(grid):
    return [c.pos for row in grid for c in row if c.zone == "Residential"]


def grid_summary(grid: List[List[GridCell]]) -> Dict:
    """Return a quick summary dict of the grid layout."""
    zone_counts: Dict[str, int] = {}
    hubs, chargers, medical, nfz = [], [], [], []
    for row in grid:
        for c in row:
            zone_counts[c.zone] = zone_counts.get(c.zone, 0) + 1
            if c.is_hub:            hubs.append(c.pos)
            if c.is_charging:       chargers.append(c.pos)
            if c.is_medical_pickup: medical.append(c.pos)
            if c.no_fly:            nfz.append(c.pos)
    return {
        "zone_counts": zone_counts,
        "hubs": hubs,
        "charging_pads": chargers,
        "medical_pickups": medical,
        "no_fly_zones": nfz,
    }


if __name__ == "__main__":
    g = build_default_grid()
    s = grid_summary(g)
    print("Zone counts:", s["zone_counts"])
    print("Hubs:", s["hubs"])
    print("Charging pads:", s["charging_pads"])
    print("Medical pickups:", s["medical_pickups"])
    print("No-fly zones:", s["no_fly_zones"])
