# Module 4: Disruption Handler & 20-Step Simulator

## Overview
The Delivery Simulator is the orchestrator of the entire AeroNet Lite application. It represents the "clock" of the world, advancing time in 20 discrete steps. Within this loop, the **Disruption Handler** ensures the system behaves dynamically by reacting to unexpected real-world events.

## The 20-Step Lifecycle
The `SimulationEngine` object maintains arrays of `Drone` and `Delivery` objects. When `run_step(step_num)` is called, the simulation triggers specific events:

* **Steps 1-3:** Bootup phase. The layout is validated (Module 1) and the fleet is purchased (Module 2).
* **Steps 4-6:** Delivery Generation. The system spawns random pickup/dropoff requests. The nearest available drone with sufficient payload capacity is dispatched, and its route is calculated via A* (Module 3).
* **Steps 7-10:** Routine Movement. Drones advance one cell per step along their planned routes, draining battery incrementally.

## Dynamic Disruptions (The Disruption Handler)

The simulator is designed to test the AI's ability to adapt.

### Event 1: Airspace Closure (Step 11)
At Step 11, the `_activate_no_fly(row, col)` function executes, abruptly flagging a random cell as restricted airspace.
* **Reaction:** The `_reroute_affected()` function instantly iterates through all active drones. It checks if their remaining planned path intersects with the newly closed cell.
* **Resolution:** If an intersection is detected, the drone throws away its old plan and executes a brand-new A* Search from its *current mid-air location* to its destination.

### Event 2: Predictive Demand Spike (Step 15)
At Step 15, the Machine Learning pipeline (Module 5) triggers a demand forecast. Predicting high traffic, the simulator preemptively spawns a bonus delivery to test system throughput.

### Event 3: Hardware Anomaly (Step 18)
At Step 18, `_inject_anomaly(drone_id)` introduces a critical hardware failure (e.g., a massive battery drain mimicking a faulty cell).
* **Reaction:** At Step 19, the Disruption Handler identifies the anomalous drone.
* **Resolution:** The drone aborts its delivery. A* calculates a direct emergency path back to the nearest Hub. 

At Step 20, the simulation terminates and returns a final log of completed, delayed, and failed metrics.
