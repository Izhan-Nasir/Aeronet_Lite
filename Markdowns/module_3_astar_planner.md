# Module 3: Path Planner (A* Search Algorithm)

## Overview
The Path Planner is responsible for safely navigating drones through the 10x10 city grid. It uses the **A* (A-Star) Search Algorithm**, a cornerstone of artificial intelligence for pathfinding, to calculate the shortest and most efficient route while actively avoiding hazardous areas (no-fly zones).

## How A* Works in AeroNet Lite

### 1. State and Action Space
* **State:** A drone's current position represented as a coordinate tuple `(row, col)`.
* **Actions:** A drone can move Up, Down, Left, or Right. Diagonal movement is restricted.

### 2. The Heuristic: Manhattan Distance
A* relies on an equation to determine which cell to explore next:
`f(n) = g(n) + h(n)`
* **g(n):** The actual cost from the starting hub to the current cell. Moving to a normal cell costs `1.0`. Moving to a `Commercial` zone costs only `0.8`, incentivizing drones to travel along main commercial corridors rather than cutting through residential backyards.
* **h(n):** The heuristic guess. This module uses the **Manhattan Distance** calculation `abs(r1 - r2) + abs(c1 - c2)`. Because the grid restricts diagonal movement, Manhattan distance is an *admissible* and *consistent* heuristic, guaranteeing A* will find the mathematically shortest path.

### 3. Obstacle Avoidance
As A* evaluates neighbors, it checks the `no_fly` attribute of the `GridCell`. If `no_fly == True`, the algorithm completely removes that cell from the priority queue, treating it as an impenetrable wall.

## The Route Chaining Implementation
In a real delivery, a drone doesn't just go from A to B. It must complete a full cycle. The wrapper function `plan_delivery_route()` executes three distinct A* searches sequentially:
1. **Hub to Pickup Point**
2. **Pickup Point to Dropoff Location**
3. **Dropoff Location back to Hub**

These three paths are concatenated together into a single master route. If any of the three legs fail (e.g., a no-fly zone traps the dropoff location), the entire delivery is safely marked as "failed" before the drone even takes off.
