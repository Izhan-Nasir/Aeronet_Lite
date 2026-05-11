"""
visualization.py — Static Visualizations for AeroNet Lite
==========================================================
matplotlib-based plots for zone map, routes, demand heatmap,
fleet composition, ML results, and confusion matrices.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from src.grid_model import GridCell, ZONE_COLORS


FIGURES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "report", "figures"
)
os.makedirs(FIGURES_DIR, exist_ok=True)


def _zone_color_rgb(zone: str):
    """Convert hex colour to (R,G,B) tuple 0-1."""
    h = ZONE_COLORS.get(zone, "#FDFEFE").lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255 for i in (0, 2, 4))


# ────────────────────────────────────────────────────────────────────
# 1. Zone Map
# ────────────────────────────────────────────────────────────────────

def plot_zone_map(grid: List[List[GridCell]], save: bool = True) -> plt.Figure:
    """Coloured grid showing zone types, hubs, charging pads, and no-fly."""
    fig, ax = plt.subplots(figsize=(10, 10))
    for r in range(10):
        for c in range(10):
            cell = grid[r][c]
            color = _zone_color_rgb(cell.zone)
            if cell.no_fly:
                color = (0.15, 0.15, 0.15)
            rect = plt.Rectangle((c, 9 - r), 1, 1,
                                 facecolor=color, edgecolor="#B0B0B0", lw=0.8)
            ax.add_patch(rect)
            # Labels
            label = cell.zone[:4]
            if cell.is_hub:        label = "HUB"
            elif cell.is_charging: label = "CHG"
            elif cell.is_medical_pickup: label = "MED"
            elif cell.no_fly:      label = "NFZ"
            ax.text(c + 0.5, 9.5 - r, label,
                    ha="center", va="center", fontsize=7, fontweight="bold",
                    color="white" if cell.no_fly else "#333")

    # Legend
    patches = [mpatches.Patch(color=_zone_color_rgb(z), label=z) for z in ZONE_COLORS]
    patches.append(mpatches.Patch(color=(0.15, 0.15, 0.15), label="No-Fly"))
    ax.legend(handles=patches, loc="upper left", bbox_to_anchor=(1.01, 1),
              fontsize=8, frameon=True)

    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(range(10)); ax.set_yticklabels(range(9, -1, -1))
    ax.set_xlabel("Column"); ax.set_ylabel("Row")
    ax.set_title("AeroNet Lite — Zone Map", fontsize=14, fontweight="bold")
    ax.set_aspect("equal")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "zone_map.png"), dpi=150,
                    bbox_inches="tight")
    return fig


# ────────────────────────────────────────────────────────────────────
# 2. Route Map
# ────────────────────────────────────────────────────────────────────

def plot_route_map(grid: List[List[GridCell]],
                   routes: List[List[Tuple[int, int]]],
                   save: bool = True) -> plt.Figure:
    """Zone map overlaid with delivery routes."""
    fig = plot_zone_map(grid, save=False)
    ax = fig.axes[0]
    colors = plt.cm.tab10.colors
    for i, route in enumerate(routes):
        if not route:
            continue
        xs = [c + 0.5 for _, c in route]
        ys = [9.5 - r for r, _ in route]
        ax.plot(xs, ys, "-o", color=colors[i % 10], markersize=4,
                linewidth=2, alpha=0.8, label=f"Route {i+1}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 0.6), fontsize=7)
    ax.set_title("AeroNet Lite — Delivery Routes", fontsize=14, fontweight="bold")
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "route_map.png"), dpi=150,
                    bbox_inches="tight")
    return fig


# ────────────────────────────────────────────────────────────────────
# 3. Demand Heatmap
# ────────────────────────────────────────────────────────────────────

def plot_demand_heatmap(grid: List[List[GridCell]], save: bool = True) -> plt.Figure:
    """Heatmap of delivery demand by cell."""
    data = np.array([[grid[r][c].demand for c in range(10)] for r in range(10)])
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(data, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, linecolor="#ccc", ax=ax,
                cbar_kws={"label": "Demand"})
    ax.set_xlabel("Column"); ax.set_ylabel("Row")
    ax.set_title("AeroNet Lite — Demand Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "demand_heatmap.png"), dpi=150)
    return fig


# ────────────────────────────────────────────────────────────────────
# 4. Fleet Composition
# ────────────────────────────────────────────────────────────────────

def plot_fleet_composition(fleet: Dict, save: bool = True) -> plt.Figure:
    """Pie + bar chart of selected fleet."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    labels = ["Light Drones", "Heavy Drones"]
    sizes = [fleet["n_light"], fleet["n_heavy"]]
    colors_pie = ["#5DADE2", "#E74C3C"]
    ax1.pie(sizes, labels=labels, autopct="%1.0f%%", colors=colors_pie,
            startangle=90, textprops={"fontsize": 11})
    ax1.set_title("Fleet Composition", fontsize=13, fontweight="bold")

    # Bar chart
    metrics = ["Budget Used ($)", "Coverage (%)"]
    values = [fleet["total_cost"], fleet["coverage_pct"]]
    bars = ax2.bar(metrics, values, color=["#48C9B0", "#AF7AC5"], width=0.5)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{val}", ha="center", fontsize=11, fontweight="bold")
    ax2.set_title("Fleet Metrics", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Value")

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fleet_composition.png"), dpi=150)
    return fig


# ────────────────────────────────────────────────────────────────────
# 5. GA Fitness History
# ────────────────────────────────────────────────────────────────────

def plot_ga_history(history: List, save: bool = True) -> plt.Figure:
    """Plot GA fitness over generations."""
    gens = [g for g, _ in history]
    fits = [f for _, f in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(gens, fits, "-", color="#2E86C1", linewidth=2)
    ax.fill_between(gens, fits, alpha=0.15, color="#2E86C1")
    ax.set_xlabel("Generation"); ax.set_ylabel("Best Fitness")
    ax.set_title("Genetic Algorithm — Fitness Convergence", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "ga_fitness.png"), dpi=150)
    return fig


# ────────────────────────────────────────────────────────────────────
# 6. Demand Forecast Comparison
# ────────────────────────────────────────────────────────────────────

def plot_demand_comparison(bike_res: Dict, amazon_res: Dict,
                           save: bool = True) -> plt.Figure:
    """Bar chart comparing MAE and RMSE across datasets and models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    datasets = []
    for res in (bike_res, amazon_res):
        if "error" in res:
            continue
        datasets.append(res)

    # MAE comparison
    labels, lr_mae, rf_mae = [], [], []
    for r in datasets:
        labels.append(r["dataset"][:20])
        lr_mae.append(r["linear_regression"]["mae"])
        rf_mae.append(r["random_forest"]["mae"])

    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w/2, lr_mae, w, label="Linear Regression", color="#5DADE2")
    ax1.bar(x + w/2, rf_mae, w, label="Random Forest", color="#48C9B0")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("MAE"); ax1.set_title("MAE Comparison", fontweight="bold")
    ax1.legend()

    # RMSE comparison
    lr_rmse, rf_rmse = [], []
    for r in datasets:
        lr_rmse.append(r["linear_regression"]["rmse"])
        rf_rmse.append(r["random_forest"]["rmse"])
    ax2.bar(x - w/2, lr_rmse, w, label="Linear Regression", color="#5DADE2")
    ax2.bar(x + w/2, rf_rmse, w, label="Random Forest", color="#48C9B0")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("RMSE"); ax2.set_title("RMSE Comparison", fontweight="bold")
    ax2.legend()

    plt.suptitle("Demand Forecasting — Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "demand_comparison.png"), dpi=150)
    return fig


# ────────────────────────────────────────────────────────────────────
# 7. Confusion Matrices
# ────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(anomaly_res: Dict, save: bool = True) -> plt.Figure:
    """2×2 grid of confusion matrices for all four classifiers."""
    classifiers = anomaly_res["classifiers"]
    class_names = anomaly_res["class_names"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    for ax, (name, res) in zip(axes.ravel(), classifiers.items()):
        cm = res["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
        ax.set_title(f"{name} (Acc: {res['accuracy']:.2%})", fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    plt.suptitle("Anomaly Detection — Confusion Matrices",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "confusion_matrices.png"), dpi=150)
    return fig


# ────────────────────────────────────────────────────────────────────
# 8. Classifier Accuracy Comparison
# ────────────────────────────────────────────────────────────────────

def plot_classifier_comparison(anomaly_res: Dict, save: bool = True) -> plt.Figure:
    """Bar chart comparing classifier accuracies."""
    names = list(anomaly_res["classifiers"].keys())
    accs = [anomaly_res["classifiers"][n]["accuracy"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#5DADE2", "#48C9B0", "#AF7AC5", "#F5B041"]
    bars = ax.bar(names, accs, color=colors[:len(names)], width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{acc:.2%}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy"); ax.set_title("Anomaly Classifier Comparison",
                                             fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "classifier_comparison.png"), dpi=150)
    return fig


def generate_all_figures(grid, fleet, routes, ml_results):
    """Generate and save all visualizations."""
    figs = {}
    figs["zone_map"] = plot_zone_map(grid)
    if routes:
        figs["route_map"] = plot_route_map(grid, routes)
    figs["demand_heatmap"] = plot_demand_heatmap(grid)
    figs["fleet"] = plot_fleet_composition(fleet)
    if fleet.get("generation_history"):
        figs["ga_history"] = plot_ga_history(fleet["generation_history"])

    if ml_results:
        bike = ml_results.get("demand_bike", {})
        amazon = ml_results.get("demand_amazon", {})
        anomaly = ml_results.get("anomaly", {})

        if bike and amazon:
            figs["demand_cmp"] = plot_demand_comparison(bike, amazon)
        if anomaly and "classifiers" in anomaly:
            figs["cm"] = plot_confusion_matrices(anomaly)
            figs["clf_cmp"] = plot_classifier_comparison(anomaly)

    plt.close("all")
    print(f"Saved {len(figs)} figures to {FIGURES_DIR}")
    return figs
