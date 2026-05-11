# AeroNet Lite — Final Report

**BS Data Science — AI Semester Project**

---

## 1. Introduction

AeroNet Lite is a drone delivery simulator that models a city as a 10×10 grid. The system validates the city layout using Constraint Satisfaction, selects an optimal drone fleet using a Genetic Algorithm, plans delivery routes using A* Search, handles real-time disruptions through replanning, and applies machine learning for demand forecasting and anomaly detection.

---

## 2. System Architecture

The system consists of five integrated modules sharing a common grid model:

1. **Layout Validator (CSP)** — Checks four operating constraints
2. **Fleet Selector (GA)** — Optimises fleet composition under budget
3. **Path Planner (A\*)** — Finds shortest safe delivery routes
4. **Disruption Handler** — Reroutes drones when no-fly zones activate
5. **ML Pipeline** — Predicts demand and detects flight anomalies

All modules communicate through a shared 10×10 grid model where each cell stores zone type, population density, facility flags, and no-fly status.

---

## 3. Grid Design

The 10×10 grid features:
- **Residential clusters** in the top-left and centre-right areas
- **Commercial corridor** through the centre
- **Hospitals** on the west and south edges
- **Industrial zone** in the bottom-centre (safely distant from schools and hospitals)
- **2 Drone Hubs**, **2 Charging Pads**, **1 Medical Pickup**, **1 No-Fly Zone**

All four CSP constraints are satisfied by the default layout.

---

## 4. Module Details

### 4.1 Layout Validation (CSP)

Four constraint rules are checked:
- **R1**: Industrial cells cannot be adjacent to Schools or Hospitals
- **R2**: Every Residential cell must be within 3 Manhattan distance of a Hub
- **R3**: Every Hub must have a Charging Pad within 2 Manhattan distance
- **R4**: At least one Hospital must have a Medical Pickup within 1 Manhattan distance

The validator reports all violations with cell coordinates and suggested fixes.

### 4.2 Fleet Selection (Genetic Algorithm)

- **Chromosome**: `[n_light, n_heavy]`
- **Population**: 40 individuals over 80 generations
- **Selection**: Tournament selection (size 3)
- **Crossover**: Single-point crossover (rate 0.7)
- **Mutation**: Random increment/decrement (rate 0.3)
- **Elitism**: Top 2 individuals preserved
- **Fitness**: `0.75 × coverage% − 0.25 × budget_used%`

The budget is configurable via slider in the web app.

### 4.3 Path Planning (A\*)

- **State space**: Grid coordinates (row, col)
- **Actions**: 4-directional movement (up, down, left, right)
- **Cost**: 1.0 per normal cell, 0.8 for commercial corridors
- **Heuristic**: Manhattan distance (admissible)
- **Blocked**: Cells with `no_fly = True`

Full delivery routes follow: Hub → Pickup → Dropoff → Hub.

### 4.4 Disruption Handling

At simulation step 11, a no-fly zone is activated. All drones whose remaining routes cross the affected cell are rerouted using A* from their current position.

### 4.5 ML Pipeline

**Demand Forecasting:**
- Trained on Bike Sharing Demand and Amazon Delivery datasets
- Models: Linear Regression and Random Forest Regressor
- Metrics: MAE and RMSE

**Anomaly Detection:**
- Trained on CMU KiltHub UAV telemetry (or synthetic fallback)
- Classes: Normal, Battery, Route, Sensor
- Models: Decision Tree, Random Forest, KNN, Naive Bayes
- Metrics: Accuracy and Confusion Matrix

---

## 5. 20-Step Simulation

| Steps | Events |
|-------|--------|
| 1–3 | Initialise grid, validate layout, select fleet |
| 4–6 | Generate 10 deliveries, assign to drones |
| 7–10 | Move drones along planned paths |
| 11 | Activate no-fly disruption |
| 12–14 | Reroute affected drones, continue movement |
| 15–17 | Run demand forecast, add forecast-driven delivery |
| 18 | Inject battery anomaly |
| 19 | Force anomalous drone to return |
| 20 | Final summary |

---

## 6. Visualizations

The project generates the following visualizations:
1. Zone Map — Coloured grid with zone types and facility markers
2. Route Map — Delivery paths overlaid on the grid
3. Demand Heatmap — Heat intensity by cell
4. Fleet Composition — Pie and bar charts
5. GA Fitness Convergence — Line chart over generations
6. Demand Model Comparison — MAE/RMSE bar charts
7. Confusion Matrices — 4 classifier heatmaps
8. Classifier Accuracy — Comparison bar chart

---

## 7. Web Application

Built with Streamlit, the web app features:
- Animated grid map with real-time drone positions and routes
- Budget slider for dynamic fleet reconfiguration
- Auto-play and step-by-step simulation modes
- Dashboard with delivery status donut chart and battery levels
- Color-coded event log
- ML results panel with interactive charts

---

## 8. Assumptions

- The 10×10 grid is a simplified representation of a city
- Drone movement is discrete (one cell per step)
- Demand values are derived from population density with random variation
- Synthetic data is used when real datasets are unavailable
- Commercial corridors have reduced movement cost (0.8 vs 1.0)

---

## 9. Conclusion

AeroNet Lite successfully demonstrates five AI techniques (CSP, Genetic Algorithm, A* Search, Regression, and Classification) integrated through a shared grid model. The 20-step simulation showcases the full lifecycle from layout validation through fleet selection, path planning, disruption handling, and ML-based insights.

---

*Report generated for AeroNet Lite v1.0*
