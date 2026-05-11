"""
streamlit_app.py — AeroNet Lite Interactive Dashboard
=====================================================
Animated grid map + side dashboard with charts, metrics, and event log.
Supports both auto-play and step-by-step simulation modes.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.grid_model import build_default_grid, ZONE_COLORS, grid_summary, GridCell
from src.layout_validator import validate_layout
from src.fleet_selector import select_fleet_ga
from src.delivery_simulator import SimulationEngine
from src.ml_pipeline import run_full_ml_pipeline

# ═══════════════════════════════════════════════════════════════════
# Page config & custom CSS
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AeroNet Lite — Drone Delivery Simulation",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="st-"] { font-family: 'Inter', sans-serif; }
    .main .block-container { padding-top: 1.5rem; max-width: 1400px; }

    /* Header */
    .hero-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.2rem; font-weight: 700; margin-bottom: 0;
    }
    .hero-sub { color: #6c757d; font-size: 0.95rem; margin-top: -0.5rem; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #eef1ff 100%);
        border-radius: 12px; padding: 1rem 1.2rem;
        border: 1px solid #e0e4f5; margin-bottom: 0.5rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(102,126,234,0.15);
    }
    .metric-label { font-size: 0.75rem; color: #8e99b5; text-transform: uppercase;
                    letter-spacing: 0.05em; font-weight: 600; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #2d3748; }

    /* Event log */
    .log-entry {
        padding: 0.35rem 0.7rem; margin: 0.15rem 0;
        border-radius: 6px; font-size: 0.82rem;
        border-left: 3px solid; transition: background 0.3s ease;
    }
    .log-system      { border-left-color: #667eea; background: #f0f1ff; }
    .log-delivery     { border-left-color: #48c9b0; background: #eafaf6; }
    .log-success      { border-left-color: #27ae60; background: #e8f8f0; }
    .log-disruption   { border-left-color: #e74c3c; background: #fdecea; }
    .log-reroute      { border-left-color: #f39c12; background: #fef5e7; }
    .log-anomaly      { border-left-color: #9b59b6; background: #f4ecf7; }
    .log-error        { border-left-color: #c0392b; background: #fdedec; }
    .log-warning      { border-left-color: #e67e22; background: #fef0e1; }
    .log-forecast     { border-left-color: #2ecc71; background: #eafaf1; }
    .log-summary      { border-left-color: #2c3e50; background: #ebedef;
                        font-weight: 600; }
    .log-info         { border-left-color: #bdc3c7; background: #f8f9fa; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9ff 0%, #eef1ff 100%);
    }
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stSelectbox label {
        font-weight: 600; color: #4a5568;
    }

    /* Plotly chart container */
    .stPlotlyChart { border-radius: 12px; overflow: hidden; }

    /* Step badge */
    .step-badge {
        display: inline-block; background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; padding: 0.3rem 1rem; border-radius: 20px;
        font-weight: 600; font-size: 1.1rem;
    }
    /* Disable Streamlit's stale-element fade during Auto-Play */
    [data-stale="true"] {
        opacity: 1 !important;
    }
    /* Fix broken Material Symbols icon rendering in expanders */
    [data-testid="stExpanderToggleIcon"] {
        overflow: hidden !important;
        width: 20px !important;
        height: 20px !important;
        display: inline-block !important;
        font-size: 20px !important;
        line-height: 20px !important;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# Session state initialisation
# ═══════════════════════════════════════════════════════════════════

def init_state():
    if "initialised" not in st.session_state:
        st.session_state.initialised = True
        st.session_state.sim_step = 0
        st.session_state.auto_play = False
        st.session_state.speed = 1.0
        st.session_state.budget = 12000
        st.session_state.grid = None
        st.session_state.sim = None
        st.session_state.fleet = None
        st.session_state.ml_results_v2 = None
        st.session_state.event_log = []
        st.session_state.all_snapshots = []

init_state()


def reset_simulation():
    """Rebuild grid & simulation from scratch."""
    grid = build_default_grid()
    b = st.session_state.get("budget", 12000)
    fleet = select_fleet_ga(grid, budget=b)
    sim = SimulationEngine(grid, fleet, budget=b)
    st.session_state.grid = grid
    st.session_state.fleet = fleet
    st.session_state.sim = sim
    st.session_state.sim_step = 0
    st.session_state.event_log = []
    st.session_state.all_snapshots = []

def advance_simulation():
    """Advance simulation by 1 step, updating state."""
    if st.session_state.sim_step < 20 and st.session_state.sim is not None:
        st.session_state.sim_step += 1
        new_events = st.session_state.sim.run_step(st.session_state.sim_step)
        st.session_state.event_log.extend(new_events)
        st.session_state.all_snapshots.append(st.session_state.sim.get_state_snapshot())


# ═══════════════════════════════════════════════════════════════════
# Plotly grid builder
# ═══════════════════════════════════════════════════════════════════

ZONE_PLOTLY_COLORS = {
    "Residential": "#AED6F1", "Commercial": "#FAD7A0",
    "Hospital": "#F5B7B1",    "School": "#D5F5E3",
    "Industrial": "#D7DBDD",  "Open": "#FDFEFE",
}

STATUS_EMOJI = {
    "idle": "🟢", "en_route": "✈️", "returning": "🔙",
    "grounded": "🔴",
}


def build_grid_figure(sim: SimulationEngine, step: int):
    """Create a plotly figure of the animated grid."""
    grid = sim.grid
    fig = go.Figure()

    # Zone tiles as rectangles
    for r in range(10):
        for c in range(10):
            cell = grid[r][c]
            color = ZONE_PLOTLY_COLORS.get(cell.zone, "#FDFEFE")
            if cell.no_fly:
                color = "rgba(44,62,80,0.85)"

            fig.add_shape(
                type="rect", x0=c, y0=r, x1=c+1, y1=r+1,
                fillcolor=color, line=dict(color="#c0c8d8", width=1),
                layer="below",
            )

            # Cell label
            label = cell.zone[:3]
            font_color = "#444"
            if cell.is_hub:
                label = "HUB"; font_color = "#1a5276"
            elif cell.is_charging:
                label = "CHG"; font_color = "#0e6655"
            elif cell.is_medical_pickup:
                label = "MED"; font_color = "#922b21"
            elif cell.no_fly:
                label = "NFZ"; font_color = "#fff"

            fig.add_annotation(
                x=c+0.5, y=r+0.5, text=label, showarrow=False,
                font=dict(size=9, color=font_color, family="Inter"),
            )

    # Drone positions
    snapshot = sim.get_state_snapshot()
    drone_x, drone_y, drone_text, drone_colors = [], [], [], []
    for d in snapshot["drones"]:
        r, c = d["pos"]
        drone_x.append(c + 0.5)
        drone_y.append(r + 0.5)
        emoji = STATUS_EMOJI.get(d["status"], "🟡")
        drone_text.append(f"{emoji} {d['id']}<br>🔋{d['battery']:.0f}%")
        if d["anomaly"]:
            drone_colors.append("#e74c3c")
        elif d["status"] == "en_route":
            drone_colors.append("#2980b9")
        elif d["status"] == "returning":
            drone_colors.append("#f39c12")
        else:
            drone_colors.append("#27ae60")

    if drone_x:
        fig.add_trace(go.Scatter(
            x=drone_x, y=drone_y, mode="markers+text",
            marker=dict(size=22, color=drone_colors, symbol="diamond",
                        line=dict(width=2, color="white")),
            text=[d["id"] for d in snapshot["drones"]],
            textposition="top center",
            textfont=dict(size=10, color="#2d3748", family="Inter"),
            hovertext=drone_text, hoverinfo="text",
            name="Drones",
        ))
    # Active Pickups
    pick_x, pick_y, pick_text = [], [], []
    for d in snapshot["deliveries"]:
        if d["status"] == "assigned":
            r, c = d["pickup"]
            pick_x.append(c + 0.5)
            pick_y.append(r + 0.5)
            pick_text.append(f"📦 Pickup: Delivery {d['id']}")

    if pick_x:
        fig.add_trace(go.Scatter(
            x=pick_x, y=pick_y, mode="markers",
            marker=dict(size=12, color="#f39c12", symbol="square",
                        line=dict(width=2, color="white")),
            hovertext=pick_text, hoverinfo="text",
            name="Pickups",
        ))

    # Active Destinations
    dest_x, dest_y, dest_text = [], [], []
    for d in snapshot["deliveries"]:
        if d["status"] in ("assigned", "in_transit"):
            r, c = d["dropoff"]
            dest_x.append(c + 0.5)
            dest_y.append(r + 0.5)
            dest_text.append(f"🎯 Dropoff: Delivery {d['id']}")

    if dest_x:
        fig.add_trace(go.Scatter(
            x=dest_x, y=dest_y, mode="markers",
            marker=dict(size=14, color="#e74c3c", symbol="x",
                        line=dict(width=2, color="#c0392b")),
            hovertext=dest_text, hoverinfo="text",
            name="Destinations",
        ))

    # Active routes
    colors_route = px.colors.qualitative.Set2
    for i, d in enumerate(snapshot["drones"]):
        route = d["route"]
        if route and d["status"] in ("en_route", "returning"):
            remaining = route[d["route_idx"]:]
            if len(remaining) > 1:
                rx = [c + 0.5 for _, c in remaining]
                ry = [r + 0.5 for r, _ in remaining]
                fig.add_trace(go.Scatter(
                    x=rx, y=ry, mode="lines",
                    line=dict(color=colors_route[i % len(colors_route)],
                              width=3, dash="dot"),
                    opacity=0.7, showlegend=False,
                    hoverinfo="skip",
                ))

    fig.update_layout(
        width=580, height=580,
        xaxis=dict(range=[0, 10], dtick=1, showgrid=False,
                   zeroline=False, title="Column"),
        yaxis=dict(range=[10, 0], dtick=1, showgrid=False,
                   zeroline=False, title="Row"),
        plot_bgcolor="white",
        margin=dict(l=40, r=20, t=40, b=40),
        title=dict(text=f"<b>City Grid — Step {step}/20</b>",
                   font=dict(size=15, family="Inter")),
        showlegend=False,
        uirevision="constant",  # Prevents Plotly from completely redrawing/flashing the iframe
    )
    return fig


# ═══════════════════════════════════════════════════════════════════
# Dashboard charts
# ═══════════════════════════════════════════════════════════════════

def delivery_status_chart(sim):
    """Donut chart of delivery statuses."""
    snap = sim.get_state_snapshot()
    statuses = [d["status"] for d in snap["deliveries"]]
    if not statuses:
        return None
    counts = pd.Series(statuses).value_counts()
    colors_map = {
        "completed": "#27ae60", "in_transit": "#2980b9", "assigned": "#8e44ad",
        "pending": "#bdc3c7", "delayed": "#f39c12", "failed": "#e74c3c",
    }
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        hole=0.55,
        marker_colors=[colors_map.get(s, "#95a5a6") for s in counts.index],
        textinfo="label+value",
        textfont=dict(size=11, family="Inter"),
    ))
    fig.update_layout(
        height=250, margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text="<b>Deliveries</b>", font=dict(size=13, family="Inter")),
        showlegend=False,
    )
    return fig


def battery_chart(sim):
    """Bar chart of drone battery levels."""
    snap = sim.get_state_snapshot()
    if not snap["drones"]:
        return None
    ids = [d["id"] for d in snap["drones"]]
    batts = [d["battery"] for d in snap["drones"]]
    colors = ["#e74c3c" if b < 30 else "#f39c12" if b < 60 else "#27ae60"
              for b in batts]
    fig = go.Figure(go.Bar(
        x=ids, y=batts, marker_color=colors,
        text=[f"{b:.0f}%" for b in batts], textposition="outside",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        height=250, margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(range=[0, 110], title="Battery %"),
        title=dict(text="<b>Drone Battery</b>", font=dict(size=13, family="Inter")),
        plot_bgcolor="white",
    )
    return fig


# ═══════════════════════════════════════════════════════════════════
# Main app
# ═══════════════════════════════════════════════════════════════════

def main():
    # ── Header ──────────────────────────────────────────────────
    st.markdown('<p class="hero-title">🚁 AeroNet Lite</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Autonomous Drone Delivery Simulation — '
                'CSP · Genetic Algorithm · A* · ML Pipeline</p>',
                unsafe_allow_html=True)
    st.markdown("---")

    # ── Sidebar ─────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Controls")

        budget = st.slider("💰 Fleet Budget ($)", 3000, 20000, 12000, 500,
                           key="budget_slider")
        if budget != st.session_state.get("budget", 12000):
            st.session_state.budget = budget
            reset_simulation()

        st.markdown("---")
        st.markdown("### 🎮 Simulation Mode")

        mode = st.radio("Mode", ["Step-by-Step", "Auto-Play"],
                        horizontal=True, key="mode_radio")

        if mode == "Auto-Play":
            speed = st.slider("⏩ Speed (steps/sec)", 0.5, 3.0, 1.0, 0.25)
            st.session_state.speed = speed
            st.session_state.auto_play = True
        else:
            st.session_state.auto_play = False

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.button("▶ Next Step", use_container_width=False,
                      disabled=st.session_state.sim_step >= 20,
                      on_click=advance_simulation, key="sidebar_step_btn")
        with col2:
            st.button("🔄 Reset", use_container_width=False, on_click=reset_simulation)

        st.markdown("---")
        st.markdown("### 📊 ML Pipeline")
        if st.button("🧠 Run ML Analysis", use_container_width=False):
            with st.spinner("Training models..."):
                st.session_state.ml_results_v2 = run_full_ml_pipeline()
            st.success(f"ML pipeline complete! Computed {st.session_state.ml_results_v2['anomaly']['n_samples']} samples.")

        # Fleet info
        if st.session_state.get("fleet"):
            f = st.session_state.get("fleet")
            st.markdown("---")
            st.markdown("### 🛸 Fleet")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Light Drones</div>
                <div class="metric-value">{f['n_light']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Heavy Drones</div>
                <div class="metric-value">{f['n_heavy']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Total Cost</div>
                <div class="metric-value">${f['total_cost']:,}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Coverage</div>
                <div class="metric-value">{f['coverage_pct']}%</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Initialise simulation ───────────────────────────────────
    if st.session_state.sim is None:
        reset_simulation()

    sim = st.session_state.sim

    # Auto-play loop is handled at the bottom of the script to ensure UI renders first

    # ── Step indicator ──────────────────────────────────────────
    step = st.session_state.sim_step
    progress = step / 20
    st.progress(progress, text=f"Simulation Progress: Step {step}/20")

    # ── Main layout ─────────────────────────────────────────────
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        # Step button in main area for step-by-step mode
        if not st.session_state.auto_play:
            btn_cols = st.columns([1, 3, 1])
            with btn_cols[1]:
                if step < 20:
                    st.button("▶️ Advance One Step", use_container_width=False,
                              key="main_step_btn", on_click=advance_simulation)
                else:
                    st.button("🔄 Restart Simulation", use_container_width=False,
                              key="main_restart_btn", on_click=reset_simulation)

        # Grid
        grid_fig = build_grid_figure(sim, step)
        st.plotly_chart(grid_fig, use_container_width=False)

        # Validation report
        if step >= 2:
            report = validate_layout(sim.grid)
            if report["valid"]:
                st.success("✅ Layout validation passed — all 4 CSP rules satisfied.")
            else:
                st.error(f"❌ Layout validation failed: {', '.join(report['failed'])}")
                for e in report["errors"]:
                    st.warning(f"• {e}")

    with right_col:
        # Delivery status chart
        tab1, tab2, tab3 = st.tabs(["📦 Deliveries", "🔋 Battery", "📈 GA Fitness"])

        with tab1:
            del_fig = delivery_status_chart(sim)
            if del_fig:
                st.plotly_chart(del_fig, use_container_width=False)
            else:
                st.info("Deliveries will appear after Step 4.")

        with tab2:
            bat_fig = battery_chart(sim)
            if bat_fig:
                st.plotly_chart(bat_fig, use_container_width=False)
            else:
                st.info("Battery data available after fleet initialisation.")

        with tab3:
            if st.session_state.get("fleet") and st.session_state.get("fleet").get("generation_history"):
                hist = st.session_state.get("fleet")["generation_history"]
                df_hist = pd.DataFrame(hist, columns=["Generation", "Fitness"])
                fig_ga = px.area(df_hist, x="Generation", y="Fitness",
                                 title="<b>GA Fitness Convergence</b>",
                                 color_discrete_sequence=["#667eea"])
                fig_ga.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_ga, use_container_width=False)

        # Event Log
        st.markdown("### 📋 Event Log")
        log_container = st.container(height=350)
        with log_container:
            for entry in reversed(st.session_state.event_log):
                css_class = f"log-{entry['type']}"
                st.markdown(
                    f'<div class="log-entry {css_class}">'
                    f'<b>Step {entry["step"]}</b> — {entry["message"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── ML Results Section ──────────────────────────────────────
    if st.session_state.get("ml_results_v2"):
        st.markdown("---")
        st.markdown("## 🧠 Machine Learning Results")

        ml = st.session_state.ml_results_v2
        ml_tab1, ml_tab2, ml_tab3 = st.tabs([
            "📊 Demand Forecasting", "🔍 Anomaly Detection", "📈 Comparisons"
        ])

        with ml_tab1:
            for key, label in [("demand_bike", "Bike Sharing"),
                               ("demand_amazon", "Amazon Delivery")]:
                r = ml[key]
                if "error" in r:
                    st.warning(f"{label}: {r['error']}")
                    continue
                st.markdown(f"#### {r['dataset']}")
                cols = st.columns(4)
                cols[0].metric("Samples", r["n_samples"])
                cols[1].metric("LR MAE", r["linear_regression"]["mae"])
                cols[2].metric("RF MAE", r["random_forest"]["mae"])
                cols[3].metric("RF RMSE", r["random_forest"]["rmse"])

                # Actual vs Predicted scatter
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(
                    x=r["random_forest"]["actuals"][:200],
                    y=r["random_forest"]["predictions"][:200],
                    mode="markers", marker=dict(size=5, opacity=0.5,
                                                 color="#667eea"),
                    name="RF Predictions",
                ))
                max_val = max(r["random_forest"]["actuals"][:200].max(),
                              r["random_forest"]["predictions"][:200].max())
                fig_pred.add_trace(go.Scatter(
                    x=[0, max_val], y=[0, max_val],
                    mode="lines", line=dict(dash="dash", color="#ccc"),
                    name="Perfect",
                ))
                fig_pred.update_layout(
                    height=300, title=f"<b>Actual vs Predicted — {label}</b>",
                    xaxis_title="Actual", yaxis_title="Predicted",
                    margin=dict(l=40, r=20, t=40, b=40),
                )
                st.plotly_chart(fig_pred, use_container_width=False)

        with ml_tab2:
            a = ml["anomaly"]
            st.markdown(f"**Dataset:** {a['dataset']} | **Samples:** {a['n_samples']} "
                        f"| **Classes:** {', '.join(a['class_names'])}")

            # Show both raw accuracy and balanced accuracy
            st.markdown("##### Classifier Accuracy")
            acc_cols = st.columns(4)
            for i, (name, res) in enumerate(a["classifiers"].items()):
                bal = res.get("balanced_accuracy", res["accuracy"])
                acc_cols[i].metric(
                    label=name,
                    value=f"{res['accuracy']:.1%}",
                    delta=f"Balanced: {bal:.1%}",
                    delta_color="normal",
                )

            st.caption(
                "⚠️ Raw accuracy is inflated by class imbalance (93% Normal). "
                "**Balanced accuracy** averages per-class recall — use this for "
                "true model comparison."
            )

            # Confusion matrices with dynamic class labels
            st.markdown("##### Confusion Matrices")
            cm_cols = st.columns(2)
            for i, (name, res) in enumerate(a["classifiers"].items()):
                with cm_cols[i % 2]:
                    cm = res["confusion_matrix"]
                    bal = res.get("balanced_accuracy", res["accuracy"])
                    fig_cm = px.imshow(
                        cm, text_auto=True, color_continuous_scale="Blues",
                        x=a["class_names"], y=a["class_names"],
                        title=f"<b>{name}</b> (Bal-Acc: {bal:.1%})",
                    )
                    fig_cm.update_layout(
                        height=300, margin=dict(l=10, r=10, t=40, b=10),
                        xaxis_title="Predicted", yaxis_title="Actual",
                    )
                    st.plotly_chart(fig_cm, use_container_width=False)

        with ml_tab3:
            # MAE/RMSE comparison
            comparison_data = []
            for key, label in [("demand_bike", "Bike Sharing"),
                               ("demand_amazon", "Amazon Delivery")]:
                r = ml[key]
                if "error" in r:
                    continue
                for mname in ("linear_regression", "random_forest"):
                    m = r[mname]
                    comparison_data.append({
                        "Dataset": label, "Model": mname.replace("_", " ").title(),
                        "MAE": m["mae"], "RMSE": m["rmse"],
                    })
            if comparison_data:
                df_cmp = pd.DataFrame(comparison_data)
                fig_mae = px.bar(df_cmp, x="Dataset", y="MAE", color="Model",
                                  barmode="group", title="<b>MAE Comparison</b>",
                                  color_discrete_sequence=["#5DADE2", "#48C9B0"])
                fig_mae.update_layout(height=300)
                fig_rmse = px.bar(df_cmp, x="Dataset", y="RMSE", color="Model",
                                   barmode="group", title="<b>RMSE Comparison</b>",
                                   color_discrete_sequence=["#5DADE2", "#48C9B0"])
                fig_rmse.update_layout(height=300)

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(fig_mae, use_container_width=False)
                with c2:
                    st.plotly_chart(fig_rmse, use_container_width=False)

            # Classifier accuracy comparison
            clf_names = list(a["classifiers"].keys())
            clf_accs = [a["classifiers"][n]["accuracy"] for n in clf_names]
            fig_clf = px.bar(
                x=clf_names, y=clf_accs,
                color=clf_names,
                title="<b>Anomaly Classifier Accuracy</b>",
                color_discrete_sequence=["#5DADE2", "#48C9B0", "#AF7AC5", "#F5B041"],
            )
            fig_clf.update_layout(
                height=350, yaxis=dict(range=[0, 1.05], title="Accuracy"),
                showlegend=False,
            )
            st.plotly_chart(fig_clf, use_container_width=False)

    # ── Demand Heatmap ──────────────────────────────────────────
    if step >= 1:
        st.markdown("---")
        st.markdown("### 🗺️ Demand Heatmap")
        demand_data = np.array([
            [sim.grid[r][c].demand for c in range(10)] for r in range(10)
        ])
        fig_heat = px.imshow(
            demand_data, color_continuous_scale="YlOrRd",
            title="<b>Delivery Demand by Cell</b>"
        )
        fig_heat.update_xaxes(title_text="Column (0-9)")
        fig_heat.update_yaxes(title_text="Row (0-9)")
        fig_heat.update_layout(height=450, margin=dict(l=40, r=20, t=50, b=40))
        st.plotly_chart(fig_heat, use_container_width=False)

    # ── Auto-play ticker (MUST BE AT END) ───────────────────────
    if st.session_state.auto_play and st.session_state.sim_step < 20:
        time.sleep(1.0 / st.session_state.speed)
        advance_simulation()
        st.rerun()


if __name__ == "__main__":
    main()
