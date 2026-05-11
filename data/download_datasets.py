"""
download_datasets.py — Dataset Download Script & Instructions
=============================================================
Downloads required datasets for AeroNet Lite.
Falls back to synthetic data generation if downloads fail.

Required datasets:
  1. Bike Sharing Demand (Kaggle)
  2. Amazon Delivery Dataset (Kaggle)
  3. CMU KiltHub ALFA UAV Fault Detection (manual download)
"""

import os
import sys
import zipfile
import shutil

DATA_DIR = os.path.dirname(__file__)
RAW_DIR = os.path.join(DATA_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def download_with_kaggle_api(dataset_slug: str, competition: bool = False):
    """Attempt download via Kaggle CLI."""
    try:
        import kaggle
        if competition:
            os.system(f'kaggle competitions download -c {dataset_slug} -p "{RAW_DIR}"')
        else:
            os.system(f'kaggle datasets download -d {dataset_slug} -p "{RAW_DIR}" --unzip')
        return True
    except Exception as e:
        print(f"  Kaggle API failed: {e}")
        return False


def extract_zips():
    """Extract any zip files in raw/ directory."""
    for f in os.listdir(RAW_DIR):
        if f.endswith(".zip"):
            path = os.path.join(RAW_DIR, f)
            try:
                with zipfile.ZipFile(path, "r") as z:
                    z.extractall(RAW_DIR)
                os.remove(path)
                print(f"  Extracted: {f}")
            except Exception as e:
                print(f"  Failed to extract {f}: {e}")


def download_all():
    """Attempt to download all required datasets."""
    print("=" * 60)
    print("  AeroNet Lite — Dataset Download")
    print("=" * 60)

    # 1. Bike Sharing Demand
    print("\n[1] Bike Sharing Demand...")
    if any("train.csv" in f or "bike" in f.lower()
           for f in os.listdir(RAW_DIR)):
        print("  Already exists - skipping.")
    else:
        ok = download_with_kaggle_api("bike-sharing-demand", competition=True)
        if not ok:
            print("  MANUAL DOWNLOAD REQUIRED:")
            print("  -> https://www.kaggle.com/c/bike-sharing-demand/data")
            print(f"  -> Place train.csv in: {RAW_DIR}")

    # 2. Amazon Delivery Dataset
    print("\n[2] Amazon Delivery Dataset...")
    if any("amazon" in f.lower() or "delivery" in f.lower()
           for f in os.listdir(RAW_DIR)):
        print("  Already exists - skipping.")
    else:
        ok = download_with_kaggle_api("sujalsuthar/amazon-delivery-dataset")
        if not ok:
            print("  MANUAL DOWNLOAD REQUIRED:")
            print("  -> https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset")
            print(f"  -> Place CSV file in: {RAW_DIR}")

    # 3. CMU KiltHub UAV Data
    print("\n[3] CMU KiltHub ALFA UAV Fault Detection...")
    if any("alfa" in f.lower() or "uav" in f.lower() or "fault" in f.lower()
           for f in os.listdir(RAW_DIR)):
        print("  Already exists - skipping.")
    else:
        print("  MANUAL DOWNLOAD REQUIRED (click-through agreement):")
        print("  -> https://kilthub.cmu.edu/articles/dataset/"
              "ALFA_A_Dataset_for_UAV_Fault_and_Anomaly_Detection/12707963")
        print(f"  -> Download and extract CSV files into: {RAW_DIR}")
        print("  -> If unavailable, synthetic anomaly data will be used automatically.")

    extract_zips()

    print("\n" + "=" * 60)
    print("  Download complete. Missing datasets will use synthetic fallback.")
    print("=" * 60)


def generate_synthetic_fallback():
    """Generate synthetic datasets so the project works without downloads."""
    import numpy as np
    import pandas as pd

    print("\nGenerating synthetic fallback datasets...")
    rng = np.random.RandomState(42)

    # Synthetic Bike Sharing
    n = 5000
    df_bike = pd.DataFrame({
        "hour": rng.randint(0, 24, n),
        "day": rng.randint(0, 7, n),
        "temp": rng.uniform(5, 40, n).round(1),
        "weather": rng.choice([1, 2, 3, 4], n, p=[0.5, 0.3, 0.15, 0.05]),
        "season": rng.choice([1, 2, 3, 4], n),
        "holiday": rng.choice([0, 1], n, p=[0.95, 0.05]),
        "workingday": rng.choice([0, 1], n, p=[0.3, 0.7]),
    })
    df_bike["count"] = (
        20 + 5 * np.sin(df_bike["hour"] * np.pi / 12)
        + 3 * df_bike["temp"] / 10
        - 8 * (df_bike["weather"] - 1)
        + 15 * df_bike["workingday"]
        + rng.normal(0, 8, n)
    ).clip(0).round(0).astype(int)
    df_bike.to_csv(os.path.join(RAW_DIR, "train.csv"), index=False)
    print(f"  Created train.csv ({n} rows) — Bike Sharing proxy")

    # Synthetic Amazon Delivery
    n2 = 3000
    df_amz = pd.DataFrame({
        "order_hour": rng.randint(0, 24, n2),
        "order_day": rng.randint(1, 31, n2),
        "distance_km": rng.uniform(1, 30, n2).round(1),
        "vehicle_type": rng.choice(["bike", "scooter", "car"], n2),
        "weather_conditions": rng.choice(["Sunny", "Cloudy", "Rainy", "Stormy"], n2,
                                          p=[0.4, 0.3, 0.2, 0.1]),
        "traffic_density": rng.choice(["Low", "Medium", "High"], n2, p=[0.3, 0.45, 0.25]),
    })
    df_amz["delivery_time_min"] = (
        10 + df_amz["distance_km"] * 2
        + rng.normal(0, 5, n2)
    ).clip(5).round(1)
    df_amz.to_csv(os.path.join(RAW_DIR, "amazon_delivery.csv"), index=False)
    print(f"  Created amazon_delivery.csv ({n2} rows) — Amazon Delivery proxy")

    # Synthetic UAV telemetry (overlapping ranges for realistic accuracy)
    n3 = 2000
    labels = rng.choice(["Normal", "Battery", "Route", "Sensor"],
                         n3, p=[0.6, 0.15, 0.15, 0.10])
    rows = []
    for label in labels:
        if label == "Normal":
            row = dict(battery_drop=max(0, rng.uniform(1, 8) + rng.normal(0, 1.5)),
                       speed=max(0, rng.uniform(7, 16) + rng.normal(0, 2)),
                       route_deviation=max(0, rng.uniform(0, 4) + rng.normal(0, 1)),
                       altitude_change=max(0, rng.uniform(0, 5) + rng.normal(0, 1)),
                       speed_change=max(0, rng.uniform(0, 4) + rng.normal(0, 1)))
        elif label == "Battery":
            row = dict(battery_drop=max(0, rng.uniform(10, 35) + rng.normal(0, 4)),
                       speed=max(0, rng.uniform(4, 13) + rng.normal(0, 2)),
                       route_deviation=max(0, rng.uniform(0, 5) + rng.normal(0, 1.5)),
                       altitude_change=max(0, rng.uniform(0, 6) + rng.normal(0, 1.5)),
                       speed_change=max(0, rng.uniform(0, 5) + rng.normal(0, 1)))
        elif label == "Route":
            row = dict(battery_drop=max(0, rng.uniform(2, 10) + rng.normal(0, 2)),
                       speed=max(0, rng.uniform(5, 15) + rng.normal(0, 2)),
                       route_deviation=max(0, rng.uniform(5, 20) + rng.normal(0, 3)),
                       altitude_change=max(0, rng.uniform(0, 7) + rng.normal(0, 2)),
                       speed_change=max(0, rng.uniform(0, 5) + rng.normal(0, 1.5)))
        else:
            row = dict(battery_drop=max(0, rng.uniform(2, 10) + rng.normal(0, 2)),
                       speed=max(0, rng.uniform(4, 18) + rng.normal(0, 3)),
                       route_deviation=max(0, rng.uniform(0, 7) + rng.normal(0, 2)),
                       altitude_change=max(0, rng.uniform(6, 25) + rng.normal(0, 4)),
                       speed_change=max(0, rng.uniform(5, 18) + rng.normal(0, 3)))
        row["label"] = label
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RAW_DIR, "uav_telemetry.csv"), index=False)
    print(f"  Created uav_telemetry.csv ({n3} rows) — UAV anomaly proxy")


if __name__ == "__main__":
    download_all()
    # Always generate synthetic fallback so the project works out-of-the-box
    generate_synthetic_fallback()
