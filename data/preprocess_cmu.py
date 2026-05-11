"""
preprocess_cmu.py - Build unified anomaly CSV from CMU ALFA UAV dataset
======================================================================
Reads per-flight telemetry (battery, IMU, airspeed, errors) from the
processed/ folder structure, extracts summary features per flight, and
labels each sample by the fault type encoded in the folder name.

Output: data/raw/uav_telemetry.csv
"""

import os
import re
import numpy as np
import pandas as pd

CMU_DIR = r"D:\University Semesters\6th Semester\Ai\Project\Markdown Manual\data\raw\processed"
OUTPUT = os.path.join(os.path.dirname(__file__), "raw", "uav_telemetry.csv")


def classify_folder(name: str) -> str:
    """Map folder name to anomaly label."""
    name_lower = name.lower()
    if "no_failure" in name_lower:
        return "Normal"
    elif "engine_failure" in name_lower:
        return "Engine"
    elif "elevator_failure" in name_lower or "elevator" in name_lower:
        return "Elevator"
    elif "aileron" in name_lower:
        return "Aileron"
    elif "rudder" in name_lower:
        return "Rudder"
    elif "no_ground_truth" in name_lower:
        return "Normal"   # treat as normal flight
    else:
        return "Other"


def safe_read(path: str) -> pd.DataFrame:
    """Read CSV ignoring bad lines."""
    try:
        df = pd.read_csv(path, on_bad_lines="skip")
        return df
    except Exception:
        return pd.DataFrame()


def extract_features(flight_dir: str) -> dict:
    """Extract summary telemetry features from a flight folder."""
    features = {}

    # --- Battery ---
    bat_files = [f for f in os.listdir(flight_dir) if "battery" in f.lower()]
    if bat_files:
        df = safe_read(os.path.join(flight_dir, bat_files[0]))
        numeric = df.select_dtypes(include=[np.number])
        if not numeric.empty:
            # voltage is typically the first or second numeric column
            cols = numeric.columns.tolist()
            if len(cols) >= 2:
                features["battery_voltage_mean"] = numeric[cols[1]].mean()
                features["battery_voltage_std"] = numeric[cols[1]].std()
                features["battery_drop"] = numeric[cols[1]].iloc[0] - numeric[cols[1]].iloc[-1] if len(numeric) > 1 else 0
            if len(cols) >= 3:
                features["battery_current_mean"] = numeric[cols[2]].mean()

    # --- Airspeed ---
    air_files = [f for f in os.listdir(flight_dir) if "airspeed" in f.lower()]
    if air_files:
        df = safe_read(os.path.join(flight_dir, air_files[0]))
        numeric = df.select_dtypes(include=[np.number])
        if not numeric.empty:
            cols = numeric.columns.tolist()
            speed_col = cols[1] if len(cols) > 1 else cols[0]
            features["airspeed_mean"] = numeric[speed_col].mean()
            features["airspeed_std"] = numeric[speed_col].std()
            features["airspeed_max"] = numeric[speed_col].max()

    # --- IMU data ---
    imu_files = [f for f in os.listdir(flight_dir) if "imu-data" in f.lower() and "raw" not in f.lower()]
    if imu_files:
        df = safe_read(os.path.join(flight_dir, imu_files[0]))
        numeric = df.select_dtypes(include=[np.number])
        if not numeric.empty and len(numeric.columns) >= 4:
            cols = numeric.columns.tolist()
            # Angular velocity columns (typically cols 1-3)
            features["angular_vel_x_std"] = numeric[cols[1]].std() if len(cols) > 1 else 0
            features["angular_vel_y_std"] = numeric[cols[2]].std() if len(cols) > 2 else 0
            features["angular_vel_z_std"] = numeric[cols[3]].std() if len(cols) > 3 else 0

    # --- Nav errors ---
    err_files = [f for f in os.listdir(flight_dir) if "errors" in f.lower()]
    if err_files:
        df = safe_read(os.path.join(flight_dir, err_files[0]))
        numeric = df.select_dtypes(include=[np.number])
        if not numeric.empty:
            cols = numeric.columns.tolist()
            if len(cols) >= 2:
                features["nav_error_mean"] = numeric[cols[1]].abs().mean()
                features["nav_error_std"] = numeric[cols[1]].std()
                features["nav_error_max"] = numeric[cols[1]].abs().max()

    # --- RPY (roll, pitch, yaw) ---
    rpy_files = [f for f in os.listdir(flight_dir) if "rpy" in f.lower()]
    if rpy_files:
        df = safe_read(os.path.join(flight_dir, rpy_files[0]))
        numeric = df.select_dtypes(include=[np.number])
        if not numeric.empty and len(numeric.columns) >= 4:
            cols = numeric.columns.tolist()
            features["roll_std"] = numeric[cols[1]].std() if len(cols) > 1 else 0
            features["pitch_std"] = numeric[cols[2]].std() if len(cols) > 2 else 0
            features["yaw_std"] = numeric[cols[3]].std() if len(cols) > 3 else 0

    return features


def main():
    if not os.path.exists(CMU_DIR):
        print(f"CMU dataset not found at: {CMU_DIR}")
        return

    print(f"Processing CMU ALFA UAV dataset from: {CMU_DIR}")

    rows = []
    folders = sorted(os.listdir(CMU_DIR))
    for folder in folders:
        flight_dir = os.path.join(CMU_DIR, folder)
        if not os.path.isdir(flight_dir):
            continue

        label = classify_folder(folder)
        if label == "Other":
            continue

        feats = extract_features(flight_dir)
        if len(feats) < 3:
            print(f"  Skipping {folder} (insufficient data)")
            continue

        feats["label"] = label
        feats["flight"] = folder
        rows.append(feats)
        print(f"  {folder} -> {label} ({len(feats)-2} features)")

    if not rows:
        print("No data extracted!")
        return

    df = pd.DataFrame(rows)

    # Fill NaN with column medians
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Drop flight name before saving (keep label)
    df_save = df.drop(columns=["flight"], errors="ignore")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    df_save.to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(df)} flight samples to {OUTPUT}")
    print(f"Labels: {df['label'].value_counts().to_dict()}")
    print(f"Features: {[c for c in df_save.columns if c != 'label']}")


if __name__ == "__main__":
    main()
