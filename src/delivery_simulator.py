"""
delivery_simulator.py — 20-Step Simulation Engine (Module 4)
============================================================
Runs a 20-step simulation with delivery generation, drone movement,
no-fly disruptions, rerouting, anomaly injection, and event logging.
"""

import random
import copy
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from src.grid_model import GridCell, get_hubs, manhattan, DRONE_SPECS
from src.astar_planner import astar, plan_delivery_route


@dataclass
class Drone:
    drone_id: str
    drone_type: str          # "Light" or "Heavy"
    home_hub: Tuple[int, int]
    position: Tuple[int, int] = (0, 0)
    status: str = "idle"     # idle, en_route, returning, grounded
    route: List[Tuple[int, int]] = field(default_factory=list)
    route_idx: int = 0
    delivery_id: Optional[int] = None
    battery: float = 100.0
    anomaly: Optional[str] = None
    pickup_idx: int = -1
    dropoff_idx: int = -1

    def __post_init__(self):
        self.position = self.home_hub


@dataclass
class Delivery:
    delivery_id: int
    pickup: Tuple[int, int]
    dropoff: Tuple[int, int]
    weight_kg: float
    status: str = "pending"   # pending, assigned, in_transit, completed, delayed, failed
    assigned_drone: Optional[str] = None


class SimulationEngine:
    """
    Runs a 20-step discrete simulation of the AeroNet Lite system.
    Integrates all five modules through the shared grid model.
    """

    def __init__(self, grid: List[List[GridCell]], fleet: Dict,
                 budget: int = 10000, seed: int = 42):
        self.grid = copy.deepcopy(grid)
        self.fleet_info = fleet
        self.budget = budget
        self.step = 0
        self.event_log: List[Dict] = []
        self.drones: List[Drone] = []
        self.deliveries: List[Delivery] = []
        self.rng = random.Random(seed)
        self._init_fleet()

    def _init_fleet(self):
        """Create drone objects from fleet selection results."""
        hubs = get_hubs(self.grid)
        idx = 0
        for i in range(self.fleet_info.get("n_light", 0)):
            hub = hubs[idx % len(hubs)]
            self.drones.append(Drone(
                drone_id=f"D{len(self.drones)+1}",
                drone_type="Light",
                home_hub=hub,
            ))
            idx += 1
        for i in range(self.fleet_info.get("n_heavy", 0)):
            hub = hubs[idx % len(hubs)]
            self.drones.append(Drone(
                drone_id=f"D{len(self.drones)+1}",
                drone_type="Heavy",
                home_hub=hub,
            ))
            idx += 1

    def _log(self, message: str, event_type: str = "info"):
        entry = {"step": self.step, "message": message, "type": event_type}
        self.event_log.append(entry)
        return entry

    def _generate_deliveries(self, count: int = 10):
        """Generate random deliveries across the grid."""
        valid_cells = [
            (r, c)
            for r in range(10) for c in range(10)
            if not self.grid[r][c].no_fly and not self.grid[r][c].is_hub
        ]
        for i in range(count):
            pickup = self.rng.choice(valid_cells)
            dropoff = self.rng.choice([c for c in valid_cells if c != pickup])
            weight = round(self.rng.uniform(0.5, 4.5), 1)
            d = Delivery(
                delivery_id=i + 1,
                pickup=pickup,
                dropoff=dropoff,
                weight_kg=weight,
            )
            self.deliveries.append(d)

    def _assign_deliveries(self):
        """Assign pending deliveries to idle drones (nearest-drone)."""
        pending = [d for d in self.deliveries if d.status == "pending"]
        idle_drones = [d for d in self.drones if d.status == "idle"]

        for delivery in pending:
            if not idle_drones:
                break
            # Find nearest idle drone
            best_drone = min(
                idle_drones,
                key=lambda dr: manhattan(dr.position, delivery.pickup)
            )
            # Check payload
            max_payload = DRONE_SPECS[best_drone.drone_type]["payload_kg"]
            if delivery.weight_kg > max_payload:
                # Try to find a heavy drone
                heavy = [d for d in idle_drones if d.drone_type == "Heavy"]
                if heavy:
                    best_drone = min(heavy, key=lambda dr: manhattan(dr.position, delivery.pickup))
                else:
                    self._log(
                        f"Delivery {delivery.delivery_id} ({delivery.weight_kg}kg) "
                        f"too heavy for available drones — delayed.",
                        "warning"
                    )
                    delivery.status = "delayed"
                    continue

            # Plan route
            route_result = plan_delivery_route(
                best_drone.position, delivery.pickup,
                delivery.dropoff, self.grid
            )
            if route_result["found"]:
                best_drone.route = route_result["path"]
                best_drone.route_idx = 0
                best_drone.pickup_idx = route_result.get("pickup_idx", -1)
                best_drone.dropoff_idx = route_result.get("dropoff_idx", -1)
                best_drone.status = "en_route"
                best_drone.delivery_id = delivery.delivery_id
                delivery.assigned_drone = best_drone.drone_id
                delivery.status = "assigned"
                idle_drones.remove(best_drone)
                self._log(
                    f"Delivery {delivery.delivery_id} assigned to {best_drone.drone_id} "
                    f"(Pickup: {delivery.pickup} → Dropoff: {delivery.dropoff}) "
                    f"(route: {len(route_result['path'])} cells, cost: {route_result['cost']})",
                    "delivery"
                )
            else:
                delivery.status = "failed"
                self._log(
                    f"Delivery {delivery.delivery_id} failed — no safe route.",
                    "error"
                )

    def _move_drones(self):
        """Advance each en-route drone by one cell."""
        for drone in self.drones:
            if drone.status not in ("en_route", "returning"):
                continue
            if drone.route_idx < len(drone.route) - 1:
                drone.route_idx += 1
                drone.position = drone.route[drone.route_idx]
                drone.battery -= self.rng.uniform(1.5, 3.0)
                drone.battery = max(0, drone.battery)
                
                # Check if pickup cell reached
                if drone.route_idx == drone.pickup_idx and drone.delivery_id is not None:
                    for d in self.deliveries:
                        if d.delivery_id == drone.delivery_id and d.status == "assigned":
                            d.status = "in_transit"
                            self._log(
                                f"{drone.drone_id} picked up Delivery {d.delivery_id} "
                                f"at {d.pickup}. Now en route to {d.dropoff}.",
                                "delivery"
                            )
                            break

                # Check if dropoff cell reached
                if drone.route_idx == drone.dropoff_idx and drone.delivery_id is not None:
                    for d in self.deliveries:
                        if d.delivery_id == drone.delivery_id and d.status != "completed":
                            d.status = "completed"
                            self._log(
                                f"Delivery {d.delivery_id} COMPLETED! "
                                f"{drone.drone_id} delivered to {d.dropoff}.",
                                "success"
                            )
                            break
                            
            else:
                # Reached end of route (Back at hub)
                self._log(
                    f"{drone.drone_id} returned to hub {drone.home_hub}.",
                    "info"
                )
                drone.status = "idle"
                drone.delivery_id = None
                drone.route = []
                drone.route_idx = 0
                drone.pickup_idx = -1
                drone.dropoff_idx = -1

    def _activate_no_fly(self, row: int, col: int):
        """Activate a no-fly zone at the given cell."""
        self.grid[row][col].no_fly = True
        self._log(
            f"No-fly cell activated at ({row},{col}).",
            "disruption"
        )

    def _reroute_affected(self):
        """Reroute any drone whose remaining path crosses a no-fly cell.
        
        Rebuilds the correct multi-segment route based on where the drone
        is in the delivery lifecycle:
          - Pre-pickup:  current_pos → pickup → dropoff → hub
          - Carrying:    current_pos → dropoff → hub
          - Returning:   current_pos → hub
        """
        for drone in self.drones:
            if drone.status not in ("en_route", "returning"):
                continue
            remaining = drone.route[drone.route_idx:]
            blocked = any(self.grid[r][c].no_fly for r, c in remaining)
            if not blocked:
                continue

            # Find the delivery associated with this drone
            delivery = None
            if drone.delivery_id is not None:
                for d in self.deliveries:
                    if d.delivery_id == drone.delivery_id:
                        delivery = d
                        break

            # Build the correct multi-segment reroute
            if drone.status == "returning" or delivery is None:
                # Just go home
                new_route = astar(drone.position, drone.home_hub, self.grid)
                if new_route["found"]:
                    drone.route = new_route["path"]
                    drone.route_idx = 0
                    drone.pickup_idx = -1
                    drone.dropoff_idx = -1
                    self._log(
                        f"{drone.drone_id} rerouted to hub "
                        f"(new path: {len(new_route['path'])} cells).",
                        "reroute"
                    )
                else:
                    self._ground_drone(drone)
            elif delivery.status == "assigned":
                # Haven't picked up yet — rebuild: pos → pickup → dropoff → hub
                reroute = plan_delivery_route(
                    drone.position, delivery.pickup,
                    delivery.dropoff, self.grid
                )
                if reroute["found"]:
                    # Append return-to-hub segment
                    ret = astar(delivery.dropoff, drone.home_hub, self.grid)
                    if ret["found"]:
                        full_path = reroute["path"] + ret["path"][1:]
                        drone.route = full_path
                        drone.route_idx = 0
                        drone.pickup_idx = reroute.get("pickup_idx", -1)
                        drone.dropoff_idx = reroute.get("dropoff_idx", -1)
                        self._log(
                            f"{drone.drone_id} rerouted to pickup {delivery.pickup} "
                            f"(new path: {len(full_path)} cells).",
                            "reroute"
                        )
                    else:
                        self._ground_drone(drone, delivery)
                else:
                    self._ground_drone(drone, delivery)
            elif delivery.status == "in_transit":
                # Already picked up — rebuild: pos → dropoff → hub
                seg1 = astar(drone.position, delivery.dropoff, self.grid)
                seg2 = astar(delivery.dropoff, drone.home_hub, self.grid)
                if seg1["found"] and seg2["found"]:
                    full_path = seg1["path"] + seg2["path"][1:]
                    drone.route = full_path
                    drone.route_idx = 0
                    drone.pickup_idx = -1  # Already picked up
                    drone.dropoff_idx = len(seg1["path"]) - 1
                    self._log(
                        f"{drone.drone_id} rerouted to dropoff {delivery.dropoff} "
                        f"(new path: {len(full_path)} cells).",
                        "reroute"
                    )
                else:
                    self._ground_drone(drone, delivery)

    def _ground_drone(self, drone, delivery=None):
        """Ground a drone and fail its delivery."""
        drone.status = "grounded"
        if delivery:
            delivery.status = "failed"
        self._log(
            f"{drone.drone_id} cannot reach destination safely — grounded.",
            "error"
        )

    def _inject_anomaly(self, drone_id: str, anomaly_type: str):
        """Inject an anomaly into a specific drone."""
        for drone in self.drones:
            if drone.drone_id == drone_id:
                drone.anomaly = anomaly_type
                if anomaly_type == "battery":
                    drone.battery = max(0, drone.battery - 40)
                self._log(
                    f"{anomaly_type.capitalize()} anomaly detected for {drone_id}.",
                    "anomaly"
                )
                break

    def run_step(self, step_num: int) -> List[Dict]:
        """Execute a single simulation step and return new log entries."""
        self.step = step_num
        log_before = len(self.event_log)

        if step_num == 1:
            self._log("Simulation initialized. Grid loaded.", "system")
        elif step_num == 2:
            from src.layout_validator import validate_layout
            report = validate_layout(self.grid)
            status = "passed" if report["valid"] else "FAILED"
            self._log(f"Layout validation {status}.", "system")
        elif step_num == 3:
            self._log(
                f"Fleet selected: {self.fleet_info['n_light']} light, "
                f"{self.fleet_info['n_heavy']} heavy drones "
                f"(${self.fleet_info['total_cost']}/{self.budget}).",
                "system"
            )
        elif step_num == 4:
            self._generate_deliveries(10)
            self._log(f"Generated {len(self.deliveries)} deliveries.", "delivery")
        elif step_num in (5, 6):
            self._assign_deliveries()
        elif step_num in range(7, 11):
            self._move_drones()
        elif step_num == 11:
            # Activate no-fly disruption
            self._activate_no_fly(4, 5)
        elif step_num in (12, 13, 14):
            self._reroute_affected()
            self._move_drones()
        elif step_num in (15, 16, 17):
            self._move_drones()
            if step_num == 15:
                self._log("Demand forecast model predicts high demand in residential zones.", "forecast")
            if step_num == 16:
                # Add a bonus delivery from forecast
                pickup = self.rng.choice([(0, 0), (0, 1), (4, 8)])
                dropoff = self.rng.choice([(5, 5), (3, 4)])
                new_d = Delivery(
                    delivery_id=len(self.deliveries) + 1,
                    pickup=pickup, dropoff=dropoff,
                    weight_kg=1.5,
                )
                self.deliveries.append(new_d)
                self._log(f"Forecast-driven Delivery {new_d.delivery_id} added.", "forecast")
                self._assign_deliveries()
        elif step_num == 18:
            # Inject anomaly
            active = [d for d in self.drones if d.status in ("en_route", "returning")]
            if active:
                target = self.rng.choice(active)
                self._inject_anomaly(target.drone_id, "battery")
            else:
                # Pick any drone
                if self.drones:
                    self._inject_anomaly(self.drones[0].drone_id, "battery")
        elif step_num == 19:
            # Force anomalous drones to return
            for drone in self.drones:
                if drone.anomaly and drone.status == "en_route":
                    ret = astar(drone.position, drone.home_hub, self.grid)
                    if ret["found"]:
                        drone.route = ret["path"]
                        drone.route_idx = 0
                        drone.status = "returning"
                        self._log(f"{drone.drone_id} returning to hub due to anomaly.", "reroute")
                    else:
                        drone.status = "grounded"
                        self._log(f"{drone.drone_id} grounded — no return path.", "error")
            self._move_drones()
        elif step_num == 20:
            self._move_drones()
            # Final summary
            completed = sum(1 for d in self.deliveries if d.status == "completed")
            delayed = sum(1 for d in self.deliveries if d.status == "delayed")
            failed = sum(1 for d in self.deliveries if d.status == "failed")
            pending = sum(1 for d in self.deliveries if d.status in ("pending", "assigned", "in_transit"))
            self._log(
                f"Simulation complete. {completed} completed, "
                f"{delayed} delayed, {failed} failed, {pending} in-progress.",
                "summary"
            )

        return self.event_log[log_before:]

    def run_all(self) -> List[Dict]:
        """Run all 20 steps and return the complete event log."""
        for s in range(1, 21):
            self.run_step(s)
        return self.event_log

    def get_state_snapshot(self) -> Dict:
        """Return a snapshot of the current simulation state."""
        return {
            "step": self.step,
            "drones": [
                {
                    "id": d.drone_id, "type": d.drone_type,
                    "pos": d.position, "status": d.status,
                    "battery": round(d.battery, 1),
                    "delivery_id": d.delivery_id,
                    "anomaly": d.anomaly,
                    "route": d.route, "route_idx": d.route_idx,
                }
                for d in self.drones
            ],
            "deliveries": [
                {
                    "id": d.delivery_id, "pickup": d.pickup,
                    "dropoff": d.dropoff, "weight_kg": d.weight_kg,
                    "status": d.status, "drone": d.assigned_drone,
                }
                for d in self.deliveries
            ],
            "no_fly_zones": [
                (r, c) for r in range(10) for c in range(10)
                if self.grid[r][c].no_fly
            ],
        }


if __name__ == "__main__":
    from src.grid_model import build_default_grid
    from src.fleet_selector import select_fleet_ga
    grid = build_default_grid()
    fleet = select_fleet_ga(grid, budget=10000)
    sim = SimulationEngine(grid, fleet)
    log = sim.run_all()
    for entry in log:
        print(f"Step {entry['step']:2d}: [{entry['type']:>10s}] {entry['message']}")
