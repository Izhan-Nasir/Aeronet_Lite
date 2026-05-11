# Module 5: ML Pipeline (Regression & Classification)

## Overview
The Machine Learning Pipeline provides AeroNet Lite with predictive capabilities. Instead of relying on hardcoded heuristics, the AI uses historical data to predict future package demand (Regression) and detect hardware failures mid-flight (Classification).

## 1. Demand Forecasting (Regression)
**Goal:** Predict the volume of delivery requests based on environmental factors to preemptively stage drones.

### Datasets Used
* Kaggle Bike Sharing Demand Dataset (used as a proxy for urban delivery logistics).
* Kaggle Amazon Delivery Dataset (used as a proxy for package volume).

### Workflow
1. The data is loaded via Pandas and filtered to relevant numeric columns (e.g., hour of day, temperature, humidity).
2. The dataset is split into 80% training and 20% testing sets using `train_test_split`.
3. The module trains two distinct regression models:
   * **Linear Regression:** A simple, highly interpretable baseline model.
   * **Random Forest Regressor:** A complex ensemble model capable of capturing non-linear patterns (e.g., demand spiking at 5 PM but crashing at 2 AM).
4. **Evaluation:** The models are evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

## 2. Anomaly Detection (Classification)
**Goal:** Monitor live telemetry data from active drones to classify flights as "Normal" or categorize them into specific fault states (e.g., Engine, Aileron, Rudder failures).

### Datasets Used
To create a robust training set, the system merges two real-world datasets:
* CMU KiltHub ALFA UAV Telemetry Logs (47 highly detailed engineering fault logs).
* Kaggle Drone Operations Log (A massive dataset of 500+ commercial flights).

### The Imbalance Problem
When merging these datasets, the resulting file contains 595 flights, but ~93% of them are perfectly "Normal." This introduces severe **Class Imbalance**. If an AI simply guesses "Normal" for every single flight, it achieves a 93% accuracy without learning anything about engine failures.

### Workflow & Solution
1. The telemetry features (Battery Drop, Speed, Altitude deviation) are extracted.
2. The module trains four different classification algorithms to compare their effectiveness:
   * **Decision Tree (DT)**
   * **Random Forest Classifier (RF)**
   * **K-Nearest Neighbors (KNN)**
   * **Naive Bayes (NB)**
3. To combat the class imbalance, tree-based algorithms are instantiated with `class_weight='balanced'`, mathematically forcing the AI to pay extreme attention to the rare engine failure cases.
4. **Evaluation:** The system reports two metrics:
   * **Raw Accuracy:** Highly inflated by the 93% "Normal" cases.
   * **Balanced Accuracy:** This calculates the recall of *each individual class* (Engine, Rudder, Normal) and averages them together. This guarantees that an AI model only receives a high score if it can accurately predict the rare anomalies just as well as the normal flights.
