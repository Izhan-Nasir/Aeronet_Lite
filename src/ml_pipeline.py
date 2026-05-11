"""
ml_pipeline.py — Demand Forecasting & Anomaly Detection (Module 5)
==================================================================
• Demand forecasting: trains Linear Regression + Random Forest on
  Bike Sharing and Amazon Delivery datasets, compares MAE / RMSE.
• Anomaly detection: trains Decision Tree, Random Forest, KNN, and
  Naive Bayes on CMU KiltHub UAV data (or synthetic fallback).
"""

import os
import warnings
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, confusion_matrix, classification_report,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


# ═══════════════════════════════════════════════════════════════════
# 1. DEMAND FORECASTING
# ═══════════════════════════════════════════════════════════════════

def _load_bike_sharing() -> Optional[pd.DataFrame]:
    """Load Bike Sharing Demand dataset (Kaggle)."""
    for fname in ("train.csv", "hour.csv", "bike_sharing.csv"):
        path = os.path.join(RAW_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df
    return None


def _load_amazon_delivery() -> Optional[pd.DataFrame]:
    """Load Amazon Delivery Dataset (Kaggle)."""
    for fname in ("amazon_delivery.csv", "delivery.csv", "Amazon_Delivery.csv"):
        path = os.path.join(RAW_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df
    return None


def _generate_synthetic_demand(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic demand data as fallback."""
    rng = np.random.RandomState(seed)
    hours = rng.randint(0, 24, n)
    days = rng.randint(0, 7, n)
    temp = rng.uniform(5, 40, n)
    weather = rng.choice([1, 2, 3, 4], n, p=[0.5, 0.3, 0.15, 0.05])
    demand = (
        20 + 5 * np.sin(hours * np.pi / 12)
        + 3 * temp / 10
        - 8 * (weather - 1)
        + rng.normal(0, 5, n)
    ).clip(0)
    return pd.DataFrame({
        "hour": hours, "day": days, "temp": temp,
        "weather": weather, "demand": demand.round(1),
    })


def train_demand_model_bike(df: Optional[pd.DataFrame] = None) -> Dict:
    """Train demand models on Bike Sharing data."""
    if df is None:
        df = _load_bike_sharing()
    dataset_name = "Bike Sharing"

    if df is None:
        df = _generate_synthetic_demand()
        dataset_name = "Synthetic (Bike Sharing proxy)"

    # Feature selection — adapt to available columns
    feature_candidates = ["hour", "day", "temp", "weather",
                          "season", "holiday", "workingday", "humidity",
                          "windspeed", "atemp", "hr", "weekday",
                          "mnth", "yr"]
    target_candidates = ["count", "cnt", "demand", "total"]

    features = [f for f in feature_candidates if f in df.columns]
    target = None
    for t in target_candidates:
        if t in df.columns:
            target = t
            break

    if not features or target is None:
        # Fallback: use synthetic
        df = _generate_synthetic_demand()
        dataset_name = "Synthetic (Bike Sharing proxy)"
        features = ["hour", "day", "temp", "weather"]
        target = "demand"

    df = df.dropna(subset=features + [target])
    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model 1: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

    # Model 2: Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

    return {
        "dataset": dataset_name,
        "features": features,
        "target": target,
        "n_samples": len(df),
        "linear_regression": {
            "model": lr, "mae": round(lr_mae, 3), "rmse": round(lr_rmse, 3),
            "predictions": lr_pred, "actuals": y_test,
        },
        "random_forest": {
            "model": rf, "mae": round(rf_mae, 3), "rmse": round(rf_rmse, 3),
            "predictions": rf_pred, "actuals": y_test,
            "feature_importance": dict(zip(features, rf.feature_importances_.round(4))),
        },
    }


def train_demand_model_amazon(df: Optional[pd.DataFrame] = None) -> Dict:
    """Train demand models on Amazon Delivery data."""
    if df is None:
        df = _load_amazon_delivery()
    dataset_name = "Amazon Delivery"

    if df is None:
        # Generate Amazon-style synthetic data
        rng = np.random.RandomState(99)
        n = 2000
        df = pd.DataFrame({
            "order_hour": rng.randint(0, 24, n),
            "order_day": rng.randint(1, 31, n),
            "distance_km": rng.uniform(1, 30, n).round(1),
            "vehicle_type": rng.choice(["bike", "scooter", "car"], n),
            "delivery_time_min": (
                15 + rng.uniform(0, 1, n) * 60 + rng.normal(0, 5, n)
            ).clip(5).round(1),
        })
        dataset_name = "Synthetic (Amazon proxy)"

    # Encode categoricals
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # Find numeric columns for features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Pick target: prefer delivery time related
    target = None
    for t in ["delivery_time_min", "delivery_time", "Time_taken(min)",
              "time_taken", "actual_time", "count", "demand"]:
        if t in df.columns:
            target = t
            break
    if target is None and len(numeric_cols) > 1:
        target = numeric_cols[-1]  # Last numeric column

    features = [c for c in numeric_cols if c != target][:6]

    if not features or target is None:
        return {"dataset": "Amazon Delivery", "error": "Could not identify features/target"}

    df = df.dropna(subset=features + [target])
    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

    return {
        "dataset": dataset_name,
        "features": features,
        "target": target,
        "n_samples": len(df),
        "linear_regression": {
            "model": lr, "mae": round(lr_mae, 3), "rmse": round(lr_rmse, 3),
            "predictions": lr_pred, "actuals": y_test,
        },
        "random_forest": {
            "model": rf, "mae": round(rf_mae, 3), "rmse": round(rf_rmse, 3),
            "predictions": rf_pred, "actuals": y_test,
            "feature_importance": dict(zip(features, rf.feature_importances_.round(4))),
        },
    }


# ═══════════════════════════════════════════════════════════════════
# 2. ANOMALY DETECTION / CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════

def _load_uav_telemetry() -> Optional[pd.DataFrame]:
    """Load and merge CMU KiltHub ALFA UAV + Kaggle Drone Operations Log.

    Both datasets are processed into a common feature space:
      - CMU UAV:         battery/airspeed/IMU/nav features + fault label
      - Drone Ops Log:   altitude/battery/gps/wind/weight features + status label
    Each is built as a standalone labelled DataFrame, then concatenated.
    """
    frames = []
    with open("debug_ml.txt", "a") as f: f.write("STARTING LOAD\n")

    # ── Source 1: CMU preprocessed telemetry ─────────────────────────
    primary = os.path.join(RAW_DIR, "uav_telemetry.csv")
    if os.path.exists(primary):
        try:
            df_cmu = pd.read_csv(primary)
            if len(df_cmu) >= 10 and "label" in df_cmu.columns:
                # Keep only numeric features + label
                feat_cols = [c for c in df_cmu.columns
                             if c != "label" and pd.api.types.is_numeric_dtype(df_cmu[c])]
                frames.append(df_cmu[feat_cols + ["label"]].copy())
                with open("debug_ml.txt", "a") as f: f.write(f"CMU frames: {len(frames[0])}\n")
        except Exception as e:
            with open("debug_ml.txt", "a") as f: f.write(f"CMU EXCEPTION: {e}\n")

    # ── Source 2: Kaggle Drone Operations Log ─────────────────────────
    ops_path = os.path.join(RAW_DIR, "drone_operations_log.csv")
    if os.path.exists(ops_path):
        try:
            with open("debug_ml.txt", "a") as f: f.write(f"OPS PATH EXISTS: {ops_path}\n")
            df_ops = pd.read_csv(ops_path, on_bad_lines="skip")

            # Map Flight Status → label
            def _map_status(s: str) -> str:
                s = str(s).lower()
                if "complete" in s or "success" in s:
                    return "Normal"
                elif "abort" in s or "fail" in s or "crash" in s:
                    return "Engine"
                elif "partial" in s or "warning" in s or "emergency" in s:
                    return "Aileron"
                elif "unexpect" in s or "landed" in s:
                    return "Engine"
                return "Normal"

            if "Flight Status" not in df_ops.columns:
                raise ValueError("No 'Flight Status' column")

            # Build clean feature frame
            col_map = {
                "Altitude (meters)":          "altitude_m",
                "Flight Duration (minutes)":  "flight_duration_min",
                "Distance Flown (km)":        "distance_km",
                "Battery Remaining (%)":      "battery_pct",
                "GPS Accuracy (meters)":      "gps_accuracy_m",
                "Wind Speed (m/s)":           "wind_speed_ms",
                "Actual Carry Weight (kg)":   "carry_weight_kg",
                "Max Carry Weight (kg)":      "max_carry_kg",
            }
            avail = {k: v for k, v in col_map.items() if k in df_ops.columns}
            df_feat = df_ops[list(avail.keys())].rename(columns=avail).copy()

            # Convert to numeric, drop bad rows
            for col in df_feat.columns:
                df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce")
            df_feat = df_feat.dropna()

            df_feat["label"] = df_ops.loc[df_feat.index, "Flight Status"].apply(_map_status)

            if len(df_feat) >= 10:
                frames.append(df_feat.reset_index(drop=True))
                with open("debug_ml.txt", "a") as f: f.write(f"OPS frames: {len(frames[-1])}\n")
        except Exception as e:
            with open("debug_ml.txt", "a") as f: f.write(f"OPS EXCEPTION: {e}\n")
            import traceback
            traceback.print_exc()

    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]

    # Concatenate — outer join, keep ALL columns (tree models handle NaN via median fill)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    # Drop only columns that are ENTIRELY NaN across all rows
    combined = combined.dropna(axis=1, how="all")
    # Fill remaining NaN with column median (safe for tree-based models)
    for col in combined.select_dtypes(include=[np.number]).columns:
        combined[col] = combined[col].fillna(combined[col].median())
    with open("debug_ml.txt", "a") as f: f.write(f"COMBINED length: {len(combined)}\n")
    return combined


def _generate_synthetic_anomaly_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic flight telemetry with anomaly labels.
    Ranges intentionally overlap to produce realistic (non-perfect) accuracy."""
    rng = np.random.RandomState(seed)
    labels = rng.choice(
        ["Normal", "Battery", "Route", "Sensor"],
        n, p=[0.6, 0.15, 0.15, 0.10],
    )
    data = []
    for label in labels:
        if label == "Normal":
            row = {
                "battery_drop": rng.uniform(1, 8) + rng.normal(0, 1.5),
                "speed": rng.uniform(7, 16) + rng.normal(0, 2),
                "route_deviation": rng.uniform(0, 4) + rng.normal(0, 1),
                "altitude_change": rng.uniform(0, 5) + rng.normal(0, 1),
                "speed_change": rng.uniform(0, 4) + rng.normal(0, 1),
            }
        elif label == "Battery":
            row = {
                "battery_drop": rng.uniform(10, 35) + rng.normal(0, 4),
                "speed": rng.uniform(4, 13) + rng.normal(0, 2),
                "route_deviation": rng.uniform(0, 5) + rng.normal(0, 1.5),
                "altitude_change": rng.uniform(0, 6) + rng.normal(0, 1.5),
                "speed_change": rng.uniform(0, 5) + rng.normal(0, 1),
            }
        elif label == "Route":
            row = {
                "battery_drop": rng.uniform(2, 10) + rng.normal(0, 2),
                "speed": rng.uniform(5, 15) + rng.normal(0, 2),
                "route_deviation": rng.uniform(5, 20) + rng.normal(0, 3),
                "altitude_change": rng.uniform(0, 7) + rng.normal(0, 2),
                "speed_change": rng.uniform(0, 5) + rng.normal(0, 1.5),
            }
        else:  # Sensor
            row = {
                "battery_drop": rng.uniform(2, 10) + rng.normal(0, 2),
                "speed": rng.uniform(4, 18) + rng.normal(0, 3),
                "route_deviation": rng.uniform(0, 7) + rng.normal(0, 2),
                "altitude_change": rng.uniform(6, 25) + rng.normal(0, 4),
                "speed_change": rng.uniform(5, 18) + rng.normal(0, 3),
            }
        # Clip negatives
        row = {k: max(0, v) if isinstance(v, float) else v for k, v in row.items()}
        row["label"] = label
        data.append(row)
    return pd.DataFrame(data)


def train_anomaly_classifiers(df: Optional[pd.DataFrame] = None) -> Dict:
    """
    Train 4 classifiers (Decision Tree, Random Forest, KNN, Naive Bayes)
    on anomaly data and compare.
    """
    uav_df = _load_uav_telemetry() if df is None else df
    dataset_name = "CMU KiltHub UAV Telemetry"

    if uav_df is not None and len(uav_df) >= 10 and "label" in uav_df.columns:
        # Real CMU data
        df = uav_df.copy()

        # Merge small classes (< 3 samples) into "Other_Fault"
        counts = df["label"].value_counts()
        small_classes = counts[counts < 3].index.tolist()
        if small_classes:
            df["label"] = df["label"].replace(
                {c: "Other_Fault" for c in small_classes}
            )
            # If Other_Fault is still too small, merge into nearest large fault class
            if df["label"].value_counts().get("Other_Fault", 0) < 3:
                df["label"] = df["label"].replace({"Other_Fault": "Engine"})

        target = "label"
        # Use all numeric columns as features
        features = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c != target]
        # Fill any NaN with column median
        for col in features:
            df[col] = df[col].fillna(df[col].median())

    elif uav_df is not None and len(uav_df) >= 10:
        # Generic CSV without 'label' column
        df = uav_df.copy()
        for col in df.select_dtypes(include="object").columns:
            le_tmp = LabelEncoder()
            df[col] = le_tmp.fit_transform(df[col].astype(str))
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 3:
            df = _generate_synthetic_anomaly_data()
            dataset_name = "Synthetic UAV Telemetry"
            features = ["battery_drop", "speed", "route_deviation",
                         "altitude_change", "speed_change"]
            target = "label"
        else:
            target = numeric_cols[-1]
            features = numeric_cols[:-1][:6]
    else:
        df = _generate_synthetic_anomaly_data()
        dataset_name = "Synthetic UAV Telemetry"
        features = ["battery_drop", "speed", "route_deviation",
                     "altitude_change", "speed_change"]
        target = "label"

    le = LabelEncoder()
    if df[target].dtype == object:
        y = le.fit_transform(df[target])
        class_names = le.classes_.tolist()
    else:
        y = df[target].values
        class_names = [str(c) for c in sorted(df[target].unique())]

    X = df[features].values

    # Adjust test size and KNN neighbors for small datasets
    n_samples = len(X)
    test_size = 0.3 if n_samples < 100 else 0.2
    min_class_count = min(np.bincount(y))
    k_neighbors = min(5, max(1, min_class_count - 1))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # class_weight='balanced' corrects for majority-class dominance
    classifiers = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=k_neighbors),
        "Naive Bayes": GaussianNB(),
    }

    from sklearn.metrics import balanced_accuracy_score

    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
        report = classification_report(y_test, y_pred,
                                       labels=np.arange(len(class_names)),
                                       target_names=class_names,
                                       output_dict=True, zero_division=0)
        results[name] = {
            "model": clf,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "confusion_matrix": cm,
            "classification_report": report,
            "predictions": y_pred,
            "actuals": y_test,
        }

    return {
        "dataset": dataset_name,
        "features": features,
        "target": target,
        "class_names": class_names,
        "n_samples": len(df),
        "classifiers": results,
        "X_test": X_test,
        "y_test": y_test,
    }


# ═══════════════════════════════════════════════════════════════════
# 3. HIGH-LEVEL RUNNERS
# ═══════════════════════════════════════════════════════════════════

def run_full_ml_pipeline() -> Dict:
    """Run the complete ML pipeline and return all results."""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    bike_results = train_demand_model_bike()
    amazon_results = train_demand_model_amazon()
    anomaly_results = train_anomaly_classifiers()

    return {
        "demand_bike": bike_results,
        "demand_amazon": amazon_results,
        "anomaly": anomaly_results,
    }


if __name__ == "__main__":
    results = run_full_ml_pipeline()

    for key in ("demand_bike", "demand_amazon"):
        r = results[key]
        print(f"\n{'='*50}")
        print(f"DEMAND FORECASTING — {r['dataset']}")
        print(f"  Samples: {r['n_samples']}, Features: {r['features']}")
        for model_key in ("linear_regression", "random_forest"):
            m = r[model_key]
            print(f"  {model_key}: MAE={m['mae']}, RMSE={m['rmse']}")

    a = results["anomaly"]
    print(f"\n{'='*50}")
    print(f"ANOMALY DETECTION — {a['dataset']}")
    print(f"  Classes: {a['class_names']}")
    for name, res in a["classifiers"].items():
        print(f"  {name}: Accuracy={res['accuracy']}")
