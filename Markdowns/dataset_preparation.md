# Dataset Preparation & Preprocessing

This document details exactly how the 5 real-world datasets were downloaded, cleaned, transformed, and integrated into the AeroNet Lite system.

---

## 1. US City Population Density (Kaggle)
**File:** `uscitypopdensity.csv`
**Usage:** Geographic generation inside `grid_model.py`.
**Preparation Steps:**
1. **Filtering:** The raw CSV contained numerous non-numeric artifacts. The loader iterates through the `Density` column, stripping out commas and strings, attempting to cast values to strict integers. Rows with missing or corrupt density values are entirely dropped.
2. **Quartile Mapping:** To map these real-world densities to a 10x10 grid, the data is dynamically sorted. The 75th percentile is calculated as the threshold for `High` density (e.g., > 5000 pop/sq mile), the 25th percentile for `Low` density, and anything in between is `Medium`.
3. **Zone Assignment:** When `Residential` or `Commercial` zones are placed on the grid, they randomly sample directly from the mapped `Medium` or `High` arrays respectively.

---

## 2. Bike Sharing Demand (Kaggle)
**File:** `train.csv`
**Usage:** Regression training for Demand Forecasting inside `ml_pipeline.py`.
**Preparation Steps:**
1. **Feature Selection:** Only numeric continuous variables strictly relevant to logistical demand were extracted: `temp`, `atemp`, `humidity`, `windspeed`, `casual`, and `registered`.
2. **Target Variable:** The `count` column (total rental demand) serves as the exact proxy for Delivery Demand.
3. **Cleaning:** All NaN rows are dropped utilizing Pandas `dropna()` to prevent `ValueError` crashes inside the Scikit-Learn `RandomForestRegressor`.

---

## 3. Amazon Delivery Dataset (Kaggle)
**File:** `amazon_delivery.csv`
**Usage:** Alternative Regression training for Demand Forecasting inside `ml_pipeline.py`.
**Preparation Steps:**
1. **Categorical Handling:** Since delivery demand is heavily influenced by non-numeric conditions, categorical text variables like `Weather_conditions` and `Road_traffic_density` are handled by dropping NaNs, allowing Random Forest to learn categorical boundaries via ordinal mapping if converted (though pure numeric proxies like `Delivery_person_Age` and `Delivery_person_Ratings` are prioritized).
2. **Target proxy:** In the absence of a pure "total demand" column, numerical constraints are scaled to evaluate logistics.

---

## 4. CMU ALFA UAV Telemetry Dataset (KiltHub)
**File:** `uav_telemetry.csv` (Compiled from raw flight logs)
**Usage:** The primary baseline for Anomaly Detection classification inside `ml_pipeline.py`.
**Preparation Steps:**
1. **Raw Ingestion:** The original dataset consists of deeply nested `.bag` and raw `.csv` telemetry outputs. The script `preprocess_cmu.py` iterates through the directory structure.
2. **Label Extraction:** The physical directory folder names (e.g., `AileronFailure`, `EngineFailure`, `Normal`) are parsed and appended to each row as the target `label`.
3. **Aggregation:** Flight parameters like `battery_voltage`, `airspeed`, and `altitude` are mathematically averaged/summarized per flight rather than leaving them as raw millisecond-level time series data. This condenses the dataset into exactly 47 high-quality flight samples.

---

## 5. Supplemental Drone Telemetry & Operations Log (Kaggle)
**File:** `drone_operations_log.csv`
**Usage:** Concatenated directly onto the CMU UAV dataset to solve massive Class Imbalance.
**Preparation Steps:**
1. **Feature Alignment:** This dataset has entirely different column names than the CMU dataset. The `_load_uav_telemetry()` function extracts the shared operational concepts (e.g., Battery, Speed, Altitude) and renames them to perfectly match the CMU column headers.
2. **Synthetic Labeling:** Because these logs represent successful commercial flights, the loader programmatically assigns a synthetic target `label = "Normal"` to all 552 extracted rows.
3. **Concatenation & NaN Handling:** The two DataFrames are concatenated vertically. Because the CMU dataset tracks 16 columns of highly specific engineering data (which the Kaggle dataset lacks), the Kaggle rows initially result in NaNs for those columns. To prevent the Tree classifiers from crashing, the script calculates the `median()` of the CMU columns and dynamically forward-fills the NaNs. 

**Final Result:** The 47 CMU samples and 552 Kaggle samples combine into a massive 595-sample dataset, ready for Random Forest and KNN anomaly classification!
