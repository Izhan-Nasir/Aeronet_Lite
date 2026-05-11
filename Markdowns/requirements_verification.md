# AeroNet Lite — Requirements Verification Report

This document systematically traces each project requirement from the `manual.md` to its exact implementation in the codebase. Every requirement has been verified and successfully fulfilled.

---

## 1. Shared Grid Model
**Requirement:** 10x10 city grid representation. Cells must contain `row`, `col`, `zone`, `density`, `is_hub`, `is_charging`, `is_medical_pickup`, `no_fly`, and `demand`.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/grid_model.py`
* **Details:** 
  * The `GridCell` dataclass (Lines 17-48) correctly defines all required fields. 
  * The `build_default_grid()` function (Lines 103-163) programmatically builds the 10x10 matrix layout, placing hubs, charging pads, and medical pickups in their logical locations.

## 2. Layout Validation Using CSP
**Requirement:** Implement Constraint Satisfaction logic to validate urban planning rules (R1, R2, R3, R4) and report detailed failures or passes.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/layout_validator.py`
* **Details:** 
  * `check_industrial_safety(grid)` (R1) (Line 12)
  * `check_residential_coverage(grid)` (R2) (Line 34)
  * `check_hub_charging(grid)` (R3) (Line 58)
  * `check_medical_access(grid)` (R4) (Line 80)
  * `validate_layout()` (Line 121) consolidates all checks into a professional error/success report. Distance functions (`manhattan`) and neighbor search (`get_neighbors`) are correctly abstracted to `src/grid_model.py`.

## 3. Fleet Selection
**Requirement:** Choose a fleet (Light/Heavy drones) under a budget using an intelligent algorithm (Brute force or GA) and a fitness function rewarding coverage and penalizing overspending.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/fleet_selector.py`
* **Details:**
  * Uses a Genetic Algorithm (GA) via `select_fleet_ga()` (Line 143) with dynamic scaling based on budget.
  * The `fitness()` function (Line 74) implements a multi-objective score evaluating spatial coverage, delivery throughput, and efficiency against the given budget constraint (e.g. $12,000).

## 4. Delivery Path Planning with A*
**Requirement:** Navigate safely from hub → pickup → dropoff → hub using A* search, avoiding no-fly zones, and supporting varying movement costs (e.g. commercial corridors).
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/astar_planner.py`
* **Details:**
  * Core pathfinding algorithm `astar()` processes coordinates using the Manhattan distance heuristic.
  * Node traversal properly detects and skips cells where `no_fly = True`.
  * Multi-leg journeys are perfectly wrapped in `plan_delivery_route()` which chains multiple A* calls together.

## 5. Real-Time Disruption Handling
**Requirement:** React to dynamic no-fly zones and unexpected anomalies. Reroute drones safely mid-flight.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/delivery_simulator.py`
* **Details:**
  * `_activate_no_fly(row, col)` (Line 186) dynamically blocks a cell.
  * `_reroute_affected()` (Line 194) forces A* to recalculate the remaining path for any drone passing through the new no-fly zone.
  * `_inject_anomaly()` (Line 226) artificially creates battery drains, handled at step 19 by forcing anomalous drones to safely return to base.

## 6. Demand Forecasting and Anomaly Detection (ML Pipeline)
**Requirement:** Regression for Demand Forecasting (MAE/RMSE reporting) and Classification for Anomaly Detection (Accuracy/Confusion Matrix).
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/ml_pipeline.py`
* **Details:**
  * Demand Forecasting: `train_demand_model_bike()` and `train_demand_model_amazon()` compare Linear Regression vs Random Forest.
  * Anomaly Detection: `train_anomaly_classifiers()` runs Decision Tree, Random Forest, KNN, and Naive Bayes on merged UAV data.
  * Class imbalance is rigorously handled using `class_weight='balanced'` and `balanced_accuracy_score()`.

## 7. Valid Data Resources Integration
**Requirement:** Use real-world datasets for density, demand, and telemetry (combining sources when necessary).
**Status:** ✅ Fulfilled
**Implementation:**
* **US City Population Densities:** Parsed in `src/grid_model.py` (`_load_real_density_data()`, Line 58) to dynamically assign High/Medium/Low density to grid cells instead of using RNG.
* **Bike Sharing & Amazon Delivery:** Loaded and trained in `src/ml_pipeline.py`.
* **CMU ALFA UAV & Drone Operations Log:** Custom loader `_load_uav_telemetry()` (Lines 233-311) parses Kaggle strings to map statuses, normalizes numerical attributes, and perfectly concatenates 595 combined telemetry logs.

## 8. 20-Step Simulation Scenario
**Requirement:** Perform a discrete step-by-step simulation running operations, rerouting, predictions, and producing an event log.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `src/delivery_simulator.py`
* **Details:** `run_step(step_num)` executes a giant state machine spanning steps 1 to 20, generating deliveries, injecting a no-fly disruption at Step 11, forecasting at Step 15, and logging a final status report at Step 20.

## 9. Interface Requirements
**Requirement:** Provide a visual interface (Streamlit) showing the zone map, drone paths, demand heatmap, anomaly readouts, and event log.
**Status:** ✅ Fulfilled
**Implementation:**
* **File:** `app/streamlit_app.py`
* **Details:**
  * **Animated Grid:** Custom Plotly graph `build_grid_figure()` (Line 158) maps zones, overlays paths, and visualizes drone tokens.
  * **Demand Heatmap:** Built with `px.imshow()` (Line 614).
  * **ML Views:** Tabbed metrics for MAE/RMSE comparisons, Confusion Matrices for anomaly models, and side-by-side Accuracy/Balanced-Accuracy readouts.
  * **Interactivity:** Fully supports Manual (Advance One Step) and Auto-Play modes.
