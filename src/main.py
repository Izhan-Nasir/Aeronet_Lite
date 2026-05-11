"""
main.py — CLI Entry Point for AeroNet Lite
==========================================
Runs all modules sequentially, generates visualizations, and prints logs.
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.grid_model import build_default_grid, grid_summary
from src.layout_validator import validate_layout
from src.fleet_selector import select_fleet_ga
from src.astar_planner import plan_delivery_route
from src.delivery_simulator import SimulationEngine
from src.ml_pipeline import run_full_ml_pipeline
from src.visualization import generate_all_figures


def main(budget: int = 10000):
    print("=" * 60)
    print("  AeroNet Lite — Autonomous Drone Delivery Simulation")
    print("=" * 60)

    # ── 1. Build Grid ───────────────────────────────────────────
    print("\n[1] Building 10x10 grid...")
    grid = build_default_grid()
    summary = grid_summary(grid)
    print(f"    Zones: {summary['zone_counts']}")
    print(f"    Hubs: {summary['hubs']}")
    print(f"    Charging: {summary['charging_pads']}")
    print(f"    No-fly: {summary['no_fly_zones']}")

    # ── 2. Validate Layout (CSP) ───────────────────────────────
    print("\n[2] Validating layout (CSP)...")
    report = validate_layout(grid)
    print(f"    {report['summary_str']}")

    # ── 3. Select Fleet (GA) ──────────────────────────────────
    print(f"\n[3] Selecting fleet (GA, budget=${budget})...")
    fleet = select_fleet_ga(grid, budget=budget)
    print(f"    Fleet: {fleet['n_light']} Light + {fleet['n_heavy']} Heavy")
    print(f"    Cost: ${fleet['total_cost']} / ${fleet['budget']}")
    print(f"    Coverage: {fleet['coverage_pct']}%")
    print(f"    Fitness: {fleet['fitness_score']}")

    # ── 4. Sample Route (A*) ──────────────────────────────────
    print("\n[4] Planning sample delivery route (A*)...")
    route = plan_delivery_route((1, 2), (4, 4), (6, 8), grid)
    print(f"    {route['message']}")
    routes = [route["path"]] if route["found"] else []

    # ── 5. Run Simulation (20 steps) ──────────────────────────
    print("\n[5] Running 20-step simulation...")
    sim = SimulationEngine(grid, fleet, budget=budget)
    log = sim.run_all()
    print(f"    Generated {len(log)} event log entries:")
    for entry in log:
        print(f"    Step {entry['step']:2d}: [{entry['type']:>10s}] {entry['message']}")

    # Collect routes from sim for visualization
    state = sim.get_state_snapshot()
    for d in state["drones"]:
        if d["route"]:
            routes.append(d["route"])

    # ── 6. ML Pipeline ────────────────────────────────────────
    print("\n[6] Running ML pipeline...")
    ml_results = run_full_ml_pipeline()

    for key in ("demand_bike", "demand_amazon"):
        r = ml_results[key]
        if "error" in r:
            print(f"    {r['dataset']}: {r['error']}")
            continue
        print(f"    {r['dataset']} ({r['n_samples']} samples)")
        for mname in ("linear_regression", "random_forest"):
            m = r[mname]
            print(f"      {mname}: MAE={m['mae']}, RMSE={m['rmse']}")

    a = ml_results["anomaly"]
    print(f"    Anomaly Detection — {a['dataset']} ({a['n_samples']} samples)")
    print(f"    Classes: {a['class_names']}")
    for name, res in a["classifiers"].items():
        bal = res.get("balanced_accuracy", res["accuracy"])
        print(f"      {name}: Accuracy={res['accuracy']:.2%}  Balanced-Acc={bal:.2%}")

    # ── 7. Generate Figures ───────────────────────────────────
    print("\n[7] Generating visualizations...")
    generate_all_figures(grid, fleet, routes, ml_results)

    print("\n" + "=" * 60)
    print("  AeroNet Lite — Run Complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AeroNet Lite CLI")
    parser.add_argument("--budget", type=int, default=10000,
                        help="Fleet budget in dollars (default: 10000)")
    args = parser.parse_args()
    main(budget=args.budget)
