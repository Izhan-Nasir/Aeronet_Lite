"""
layout_validator.py — CSP Layout Validation (Module 1)
======================================================
Checks the 10x10 grid against four operating constraints.
Reports all violations with cell coordinates and suggested fixes.
"""

from typing import List, Tuple, Dict
from src.grid_model import GridCell, get_neighbors, manhattan


def check_industrial_safety(grid: List[List[GridCell]]) -> List[str]:
    """
    R1: Industrial cells cannot be directly adjacent (up/down/left/right)
    to School or Hospital cells.
    """
    errors = []
    for row in grid:
        for cell in row:
            if cell.zone != "Industrial":
                continue
            for nr, nc in get_neighbors(cell.row, cell.col):
                neighbor = grid[nr][nc]
                if neighbor.zone in ("School", "Hospital"):
                    errors.append(
                        f"R1 FAIL: Industrial ({cell.row},{cell.col}) is adjacent "
                        f"to {neighbor.zone} ({nr},{nc}). "
                        f"Suggested fix: change ({cell.row},{cell.col}) to Open "
                        f"or relocate the {neighbor.zone}."
                    )
    return errors


def check_residential_coverage(grid: List[List[GridCell]]) -> List[str]:
    """
    R2: Every Residential cell must be within 3 Manhattan distance
    of at least one Drone Hub.
    """
    hubs = [(c.row, c.col) for row in grid for c in row if c.is_hub]
    errors = []
    for row in grid:
        for cell in row:
            if cell.zone != "Residential":
                continue
            min_dist = min(
                (manhattan(cell.pos, h) for h in hubs), default=999
            )
            if min_dist > 3:
                errors.append(
                    f"R2 FAIL: Residential ({cell.row},{cell.col}) is {min_dist} "
                    f"cells from the nearest hub (max 3). "
                    f"Suggested fix: add a hub near ({cell.row},{cell.col}) "
                    f"or convert the cell to Open."
                )
    return errors


def check_hub_charging(grid: List[List[GridCell]]) -> List[str]:
    """
    R3: Every Drone Hub must have a Charging Pad within 2 Manhattan distance.
    """
    chargers = [(c.row, c.col) for row in grid for c in row if c.is_charging]
    errors = []
    for row in grid:
        for cell in row:
            if not cell.is_hub:
                continue
            min_dist = min(
                (manhattan(cell.pos, ch) for ch in chargers), default=999
            )
            if min_dist > 2:
                errors.append(
                    f"R3 FAIL: Hub ({cell.row},{cell.col}) has no charging pad "
                    f"within 2 cells (nearest = {min_dist}). "
                    f"Suggested fix: add a charging pad near ({cell.row},{cell.col})."
                )
    return errors


def check_medical_access(grid: List[List[GridCell]]) -> List[str]:
    """
    R4: At least one Hospital must have a Medical Pickup point within
    1 Manhattan distance.
    """
    hospitals = [(c.row, c.col) for row in grid for c in row if c.zone == "Hospital"]
    pickups = [(c.row, c.col) for row in grid for c in row if c.is_medical_pickup]
    errors = []

    if not hospitals:
        return ["R4 FAIL: No Hospital cells found on the grid."]
    if not pickups:
        return ["R4 FAIL: No Medical Pickup points found on the grid."]

    any_covered = False
    for h in hospitals:
        for p in pickups:
            if manhattan(h, p) <= 1:
                any_covered = True
                break
        if any_covered:
            break

    if not any_covered:
        errors.append(
            "R4 FAIL: No Hospital has a Medical Pickup within 1 cell. "
            "Suggested fix: place a Medical Pickup adjacent to a Hospital."
        )
    return errors


# ── Master validator ────────────────────────────────────────────────

RULE_CHECKERS = {
    "R1": ("Industrial Safety",       check_industrial_safety),
    "R2": ("Residential Coverage",    check_residential_coverage),
    "R3": ("Hub Charging Access",     check_hub_charging),
    "R4": ("Medical Pickup Access",   check_medical_access),
}


def validate_layout(grid: List[List[GridCell]]) -> Dict:
    """
    Run all four CSP rules and return a structured report.

    Returns
    -------
    dict with keys:
        valid       : bool
        passed      : list of rule IDs that passed
        failed      : list of rule IDs that failed
        errors      : list of human-readable error strings
        summary_str : printable summary
    """
    passed, failed, all_errors = [], [], []

    for rule_id, (name, checker) in RULE_CHECKERS.items():
        errs = checker(grid)
        if errs:
            failed.append(rule_id)
            all_errors.extend(errs)
        else:
            passed.append(rule_id)

    valid = len(failed) == 0

    lines = []
    lines.append(f"Layout validity = {valid}.")
    if passed:
        lines.append(f"  Passed: {', '.join(passed)}")
    if failed:
        lines.append(f"  Failed: {', '.join(failed)}")
    for e in all_errors:
        lines.append(f"  • {e}")

    return {
        "valid": valid,
        "passed": passed,
        "failed": failed,
        "errors": all_errors,
        "summary_str": "\n".join(lines),
    }


if __name__ == "__main__":
    from src.grid_model import build_default_grid
    grid = build_default_grid()
    report = validate_layout(grid)
    print(report["summary_str"])
