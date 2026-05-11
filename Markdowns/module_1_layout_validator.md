# Module 1: Layout Validator (Constraint Satisfaction Problem)

## Overview
The Layout Validator acts as the foundational layer of the AeroNet Lite simulator. Before any drones take flight, this module verifies that the 10x10 city grid complies with strict urban planning constraints. It behaves identically to a **Constraint Satisfaction Problem (CSP)** solver, where the "variables" are grid cells, and the "constraints" are the rules governing their placement.

## How it Works

The module processes the 2D grid matrix and iterates over the cells, evaluating their `GridCell` dataclass attributes (`zone`, `is_hub`, `is_charging`, etc.) against four hardcoded logic rules.

### Rule 1: Industrial Proximity (R1)
* **Goal:** Ensure `Industrial` zones are never directly adjacent to `School` or `Hospital` zones to prevent noise and pollution hazards.
* **Mechanism:** The function `check_industrial_safety` loops through the grid. If it finds an Industrial cell, it calls `get_neighbors()` (which checks Up, Down, Left, Right). If any neighbor is a School or Hospital, it flags a violation.

### Rule 2: Residential Drone Coverage (R2)
* **Goal:** Ensure every `Residential` neighborhood is within reach of delivery services (specifically, within 3 Manhattan distance steps of a Drone Hub).
* **Mechanism:** `check_residential_coverage` locates all Residential cells and all Drone Hubs. It calculates the `manhattan(cell, hub)` distance. If the minimum distance for any Residential cell exceeds 3, the rule fails.

### Rule 3: Hub Charging Access (R3)
* **Goal:** Ensure Drone Hubs have access to a Charging Pad within 2 Manhattan distance steps.
* **Mechanism:** `check_hub_charging` iterates through all hubs and compares their coordinates to all active Charging Pads. If a hub is stranded further than 2 cells away from a charger, it is flagged.

### Rule 4: Medical Access (R4)
* **Goal:** Ensure at least one `Hospital` has immediate access to a `Medical Pickup` point (within 1 step, including diagonals).
* **Mechanism:** `check_medical_access` checks proximity between hospitals and medical pickup locations. 

## Outputs
If the module finds any violations, it aggregates the exact coordinates of the offending cells into an error report. If all checks pass, it returns a boolean `True`, allowing the simulation to proceed to Phase 2 (Fleet Selection).
