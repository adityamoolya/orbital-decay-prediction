"""
visuals.py

Plotly visualization builders for the Orbital Decay Telemetry Dashboard.
Includes:
  1. Satellite Approach & Re-entry Diagram (orbital ellipse + inward decay spiral)
  2. Altitude Decay Profile (Apogee / Perigee over UTC Epoch + projected descent)
  3. Orbital Speedup & Drag Acceleration (MEAN_MOTION, BSTAR, periapsis_rate)
  4. Predicted vs. Actual Lifetime Countdown (test-set replay accuracy)
"""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EARTH_RADIUS_KM = 6371.0
REENTRY_INTERFACE_KM = 120.0
DENSE_DRAG_TOP_KM = 300.0


def get_regime_style(days_pred: float) -> dict[str, str]:
    """Return consistent label and aerospace color tokens for each decay regime."""
    if days_pred < 30.0:
        return {
            "label": "Terminal Re-entry (<30d)",
            "short": "TERMINAL",
            "color": "#DC2626",
            "bg": "#FEF2F2",
            "border": "#FECACA",
            "trajectory_color": "#EF4444",
        }
    if days_pred < 180.0:
        return {
            "label": "Short-Term Decay (30-180d)",
            "short": "ACTIVE DECAY",
            "color": "#D97706",
            "bg": "#FFFBEB",
            "border": "#FDE68A",
            "trajectory_color": "#F59E0B",
        }
    if days_pred < 365.0:
        return {
            "label": "Medium-Term Decay (180-365d)",
            "short": "MODERATE DECAY",
            "color": "#0284C7",
            "bg": "#F0F9FF",
            "border": "#BAE6FD",
            "trajectory_color": "#38BDF8",
        }
    return {
        "label": "Long-Term Operational (>365d)",
        "short": "NOMINAL LEO",
        "color": "#0F766E",
        "bg": "#F0FDFA",
        "border": "#99F6E4",
        "trajectory_color": "#2DD4BF",
    }


def _alt_to_vis_r(alt_km: np.ndarray | float, max_alt_km: float) -> np.ndarray | float:
    """Map physical altitude (km) to normalized radial coordinate outside Earth (r=1.0)."""
    return 1.0 + 1.35 * (np.clip(alt_km, 0.0, max_alt_km) / max_alt_km)


def build_reentry_diagram(
    perigee_km: float,
    apogee_km: float,
    eccentricity: float,
    predicted_days: float,
    periapsis_rate_km_day: float,
    bstar: float,
    sat_label: str = "Target Satellite",
) -> go.Figure:
    """
    Build a 2D orbital cross-section and spiral re-entry diagram showing Earth,
    atmospheric drag shells, the satellite's current elliptical orbit, and its
    projected inward decay trajectory toward the 120 km re-entry interface.
    """
    style = get_regime_style(predicted_days)
    perigee_km = max(float(perigee_km), 80.0)
    apogee_km = max(float(apogee_km), perigee_km)
    max_alt_km = max(apogee_km * 1.18, 650.0)

    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    fig = go.Figure()

    # 1. Atmospheric drag shells (outer to inner)
    r_leo = _alt_to_vis_r(min(max_alt_km * 0.96, 800.0), max_alt_km)
    fig.add_trace(
        go.Scatter(
            x=r_leo * np.cos(theta),
            y=r_leo * np.sin(theta),
            mode="lines",
            line=dict(color="rgba(56, 189, 248, 0.18)", width=1, dash="dot"),
            fill="toself",
            fillcolor="rgba(14, 165, 233, 0.06)",
            name="LEO Corridor",
            hoverinfo="skip",
        )
    )

    if max_alt_km > DENSE_DRAG_TOP_KM:
        r_drag = _alt_to_vis_r(DENSE_DRAG_TOP_KM, max_alt_km)
        fig.add_trace(
            go.Scatter(
                x=r_drag * np.cos(theta),
                y=r_drag * np.sin(theta),
                mode="lines",
                line=dict(color="rgba(245, 158, 11, 0.45)", width=1.2, dash="dash"),
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.10)",
                name="Dense Drag Zone (<300 km)",
                hoverinfo="skip",
            )
        )

    # 2. Re-entry interface (120 km)
    r_reentry = _alt_to_vis_r(REENTRY_INTERFACE_KM, max_alt_km)
    fig.add_trace(
        go.Scatter(
            x=r_reentry * np.cos(theta),
            y=r_reentry * np.sin(theta),
            mode="lines",
            line=dict(color="#EF4444", width=1.8, dash="dash"),
            fill="toself",
            fillcolor="rgba(239, 68, 68, 0.12)",
            name="Re-entry Interface (120 km)",
            hoverinfo="skip",
        )
    )

    # 3. Earth sphere (r = 1.0)
    r_earth = 1.0
    fig.add_trace(
        go.Scatter(
            x=r_earth * np.cos(theta),
            y=r_earth * np.sin(theta),
            mode="lines",
            line=dict(color="#38BDF8", width=2.2),
            fill="toself",
            fillcolor="#0C3559",
            name="Earth (R = 6,371 km)",
            hovertemplate="Earth Surface (0 km altitude)<extra></extra>",
        )
    )

    # 4. Current elliptical orbit computed from perigee and apogee
    r_p_phys = EARTH_RADIUS_KM + perigee_km
    r_a_phys = EARTH_RADIUS_KM + apogee_km
    a_phys = 0.5 * (r_p_phys + r_a_phys)
    e_phys = (r_a_phys - r_p_phys) / (r_a_phys + r_p_phys) if (r_a_phys + r_p_phys) > 0 else 0.0
    # Slight rotation so perigee sits cleanly in lower-left/right presentation angle
    omega_rot = -0.35
    orb_r_phys = (a_phys * (1.0 - e_phys ** 2)) / (1.0 + e_phys * np.cos(theta))
    orb_alt_km = orb_r_phys - EARTH_RADIUS_KM
    orb_r_vis = _alt_to_vis_r(orb_alt_km, max_alt_km)
    orb_x = orb_r_vis * np.cos(theta + omega_rot)
    orb_y = orb_r_vis * np.sin(theta + omega_rot)

    fig.add_trace(
        go.Scatter(
            x=orb_x,
            y=orb_y,
            mode="lines",
            line=dict(color="#38BDF8", width=2.2),
            name=f"Current Orbit ({perigee_km:.0f}-{apogee_km:.0f} km)",
            customdata=orb_alt_km,
            hovertemplate="Current Orbit Altitude: %{customdata:.1f} km<extra></extra>",
        )
    )

    # 5. Projected inward spiral decay trajectory toward 120 km interface
    theta_sat = 0.35 * np.pi
    sat_r_phys = (a_phys * (1.0 - e_phys ** 2)) / (1.0 + e_phys * np.cos(theta_sat))
    sat_alt_km = max(float(sat_r_phys - EARTH_RADIUS_KM), REENTRY_INTERFACE_KM + 5.0)
    sat_r_vis = float(_alt_to_vis_r(sat_alt_km, max_alt_km))
    sat_x = sat_r_vis * np.cos(theta_sat + omega_rot)
    sat_y = sat_r_vis * np.sin(theta_sat + omega_rot)

    if predicted_days < 30.0:
        n_turns = 1.15
    elif predicted_days < 180.0:
        n_turns = 1.85
    elif predicted_days < 365.0:
        n_turns = 2.40
    else:
        n_turns = 3.00

    n_pts = 260
    t_frac = np.linspace(0.0, 1.0, n_pts)
    spiral_angles = (theta_sat + omega_rot) + n_turns * 2.0 * np.pi * t_frac
    target_alt = min(REENTRY_INTERFACE_KM, sat_alt_km - 1.0)
    spiral_alt_km = sat_alt_km - (sat_alt_km - target_alt) * (t_frac ** 1.55)
    spiral_r_vis = _alt_to_vis_r(spiral_alt_km, max_alt_km)
    spiral_x = spiral_r_vis * np.cos(spiral_angles)
    spiral_y = spiral_r_vis * np.sin(spiral_angles)

    fig.add_trace(
        go.Scatter(
            x=spiral_x,
            y=spiral_y,
            mode="lines",
            line=dict(color=style["trajectory_color"], width=2.4, dash="solid"),
            name="Projected Inward Decay",
            customdata=np.column_stack([spiral_alt_km, predicted_days * (1.0 - t_frac)]),
            hovertemplate=(
                "Projected Altitude: %{customdata[0]:.1f} km<br>"
                "Est. Time to Re-entry: %{customdata[1]:.1f} days<extra></extra>"
            ),
        )
    )

    # 6. Satellite current marker
    fig.add_trace(
        go.Scatter(
            x=[sat_x],
            y=[sat_y],
            mode="markers+text",
            marker=dict(
                size=12,
                color="#FFFFFF",
                symbol="diamond",
                line=dict(color=style["trajectory_color"], width=2.5),
            ),
            text=[f"  {sat_label}"],
            textposition="top right",
            textfont=dict(color="#F8FAFC", size=11),
            name="Current Satellite Position",
            hovertemplate=(
                f"<b>{sat_label}</b><br>"
                f"Perigee: {perigee_km:.1f} km | Apogee: {apogee_km:.1f} km<br>"
                f"Decay Rate: {periapsis_rate_km_day:+.3f} km/day<br>"
                f"Remaining: {predicted_days:.1f} days<extra></extra>"
            ),
        )
    )

    # 7. Re-entry interface touchdown marker
    entry_x = float(spiral_x[-1])
    entry_y = float(spiral_y[-1])
    fig.add_trace(
        go.Scatter(
            x=[entry_x],
            y=[entry_y],
            mode="markers",
            marker=dict(size=10, color="#EF4444", symbol="x", line=dict(width=1.5, color="#FFFFFF")),
            name="Projected Entry Point (120 km)",
            hovertemplate=f"120 km Entry Interface<br>T - {predicted_days:.1f} days<extra></extra>",
        )
    )

    # Labels inside space canvas
    fig.add_annotation(
        x=0,
        y=0,
        text=f"<b>EARTH</b><br>R = 6,371 km",
        showarrow=False,
        font=dict(color="#BAE6FD", size=11),
    )
    fig.add_annotation(
        x=0,
        y=-r_reentry - 0.11,
        text="120 km Re-entry Interface",
        showarrow=False,
        font=dict(color="#FCA5A5", size=10),
    )

    bound = 2.58
    fig.update_layout(
        title=dict(
            text=(
                "Orbital Approach & Re-entry Trajectory"
                "<br><span style='font-size:11px;color:#94A3B8;'>"
                "Altitude layers scaled relative to Earth radius (6,371 km) for trajectory clarity"
                "</span>"
            ),
            font=dict(color="#F8FAFC", size=15),
            x=0.02,
            y=0.96,
        ),
        paper_bgcolor="#08101E",
        plot_bgcolor="#08101E",
        font=dict(color="#E2E8F0", size=11),
        height=460,
        margin=dict(l=16, r=16, t=64, b=16),
        xaxis=dict(
            range=[-bound, bound],
            scaleanchor="y",
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            range=[-bound, bound],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(15, 23, 42, 0.75)",
            font=dict(size=10, color="#CBD5E1"),
        ),
    )
    return fig


def build_altitude_decay_chart(
    history_df: pd.DataFrame,
    current_epoch: pd.Timestamp,
    current_perigee: float,
    current_apogee: float,
    predicted_days: float,
    future_truth_df: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Plot historical APOAPSIS and PERIAPSIS over UTC Epoch time up to the selected
    epoch, plus a projected descent curve to the 120 km re-entry interface.
    """
    style = get_regime_style(predicted_days)
    fig = go.Figure()

    epochs = pd.to_datetime(history_df["EPOCH"], utc=True)

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history_df["APOAPSIS"],
            mode="lines",
            name="Apogee Altitude (km)",
            line=dict(color="#0284C7", width=2.0),
            hovertemplate="Epoch: %{x|%Y-%m-%d %H:%M UTC}<br>Apogee: %{y:.1f} km<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history_df["PERIAPSIS"],
            mode="lines",
            name="Perigee Altitude (km)",
            line=dict(color="#0F766E", width=2.2),
            fill="tonexty",
            fillcolor="rgba(2, 132, 199, 0.08)",
            hovertemplate="Epoch: %{x|%Y-%m-%d %H:%M UTC}<br>Perigee: %{y:.1f} km<extra></extra>",
        )
    )

    if future_truth_df is not None and len(future_truth_df) > 1:
        fut_epochs = pd.to_datetime(future_truth_df["EPOCH"], utc=True)
        fig.add_trace(
            go.Scatter(
                x=fut_epochs,
                y=future_truth_df["PERIAPSIS"],
                mode="lines",
                name="Actual Future Perigee (Truth)",
                line=dict(color="#94A3B8", width=1.6, dash="dot"),
                hovertemplate="Actual Date: %{x|%Y-%m-%d}<br>True Perigee: %{y:.1f} km<extra></extra>",
            )
        )

    # Projected descent from current observation epoch to predicted re-entry date
    if predicted_days >= 0.0:
        proj_days = max(float(predicted_days), 0.25)
        reentry_dt = current_epoch + pd.to_timedelta(proj_days, unit="D")
        t_frac = np.linspace(0.0, 1.0, 40)
        proj_dates = [current_epoch + pd.to_timedelta(proj_days * f, unit="D") for f in t_frac]
        target_alt = min(REENTRY_INTERFACE_KM, current_perigee)
        proj_perigee = current_perigee - (current_perigee - target_alt) * (t_frac ** 1.45)

        fig.add_trace(
            go.Scatter(
                x=proj_dates,
                y=proj_perigee,
                mode="lines",
                name=f"Projected Descent ({proj_days:.1f}d)",
                line=dict(color=style["color"], width=2.2, dash="dash"),
                hovertemplate="Projected Date: %{x|%Y-%m-%d}<br>Est. Perigee: %{y:.1f} km<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[reentry_dt],
                y=[target_alt],
                mode="markers+text",
                marker=dict(size=9, color="#DC2626", symbol="x"),
                text=[f" Est. Re-entry ({reentry_dt.strftime('%Y-%m-%d')})"],
                textposition="top left",
                textfont=dict(size=10, color="#B91C1C"),
                name="Predicted Re-entry Date",
                hovertemplate=f"Predicted Re-entry: {reentry_dt.strftime('%Y-%m-%d %H:%M UTC')}<extra></extra>",
            )
        )

    # Current observation marker
    fig.add_trace(
        go.Scatter(
            x=[current_epoch],
            y=[current_perigee],
            mode="markers",
            marker=dict(size=10, color="#0F172A", line=dict(color="#FFFFFF", width=2)),
            name="Selected Observation Epoch",
            hovertemplate=(
                f"Observation Epoch: {current_epoch.strftime('%Y-%m-%d %H:%M UTC')}<br>"
                f"Perigee: {current_perigee:.1f} km | Apogee: {current_apogee:.1f} km<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=REENTRY_INTERFACE_KM,
        line_dash="dot",
        line_color="#DC2626",
        annotation_text="Re-entry Interface (120 km)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#DC2626"),
    )

    fig.update_layout(
        title=dict(
            text="Altitude Decay Profile vs. Epoch Time (UTC)",
            font=dict(color="#0F172A", size=15),
            x=0.01,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=11),
        height=460,
        margin=dict(l=48, r=20, t=56, b=40),
        xaxis=dict(title="Observation Epoch (UTC)", gridcolor="#E2E8F0", showline=True, linecolor="#CBD5E1"),
        yaxis=dict(title="Altitude (km)", gridcolor="#E2E8F0", showline=True, linecolor="#CBD5E1"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=10),
        ),
        hovermode="x unified",
    )
    return fig


def build_drag_acceleration_chart(history_df: pd.DataFrame, current_epoch: pd.Timestamp) -> go.Figure:
    """Plot MEAN_MOTION speedup and BSTAR / periapsis_rate decay dynamics over Epoch Time."""
    epochs = pd.to_datetime(history_df["EPOCH"], utc=True)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Orbital Speedup: MEAN_MOTION (rev/day)",
            "Decay Rate & Drag: periapsis_rate (km/day) and BSTAR",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history_df["MEAN_MOTION"],
            mode="lines",
            name="MEAN_MOTION (rev/day)",
            line=dict(color="#0284C7", width=2.0),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history_df["periapsis_rate"],
            mode="lines",
            name="periapsis_rate (km/day)",
            line=dict(color="#DC2626", width=1.8),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history_df["BSTAR"],
            mode="lines",
            name="BSTAR (1/earth-radii)",
            line=dict(color="#D97706", width=1.6, dash="dot"),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    fig.add_vline(
        x=current_epoch.timestamp() * 1000.0,
        line_dash="dash",
        line_color="#0F172A",
        line_width=1.2,
    )

    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=11),
        height=440,
        margin=dict(l=52, r=52, t=54, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0.0, font=dict(size=10)),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#E2E8F0", showline=True, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", showline=True, linecolor="#CBD5E1")
    fig.update_yaxes(title_text="rev/day", row=1, col=1)
    fig.update_yaxes(title_text="km/day", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="BSTAR", row=2, col=1, secondary_y=True)
    return fig


def build_countdown_comparison_chart(
    sat_df: pd.DataFrame,
    current_epoch: pd.Timestamp,
) -> go.Figure:
    """
    Plot Variant D predicted days_to_decay (and true days_to_decay when present)
    across a satellite's trajectory, highlighting the <30-day terminal re-entry zone.
    """
    epochs = pd.to_datetime(sat_df["EPOCH"], utc=True)

    fig = go.Figure()
    fig.add_hrect(
        y0=0,
        y1=30,
        fillcolor="rgba(239, 68, 68, 0.08)",
        line_width=0,
        annotation_text="Terminal Zone (<30 days | 2.44d Benchmark MAE)",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#B91C1C"),
    )

    if "days_to_decay" in sat_df.columns and sat_df["days_to_decay"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=sat_df["days_to_decay"],
                mode="lines",
                name="Actual Remaining Lifetime (days)",
                line=dict(color="#0F172A", width=2.2, dash="dash"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=sat_df["predicted_days_to_decay"],
            mode="lines+markers",
            marker=dict(size=6, color="#0284C7"),
            name="HF Space Predicted Lifetime (days)",
            line=dict(color="#0284C7", width=2.2),
            connectgaps=True,
        )
    )

    fig.add_vline(
        x=current_epoch.timestamp() * 1000.0,
        line_dash="dot",
        line_color="#DC2626",
        line_width=1.5,
    )

    fig.update_layout(
        title=dict(
            text="Trajectory Prediction Over Epoch History (Hugging Face Variant D)",
            font=dict(color="#0F172A", size=14),
            x=0.01,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=11),
        height=390,
        margin=dict(l=52, r=20, t=54, b=40),
        xaxis=dict(title="Observation Epoch (UTC)", gridcolor="#E2E8F0"),
        yaxis=dict(title="Remaining Days", gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=10)),
        hovermode="x unified",
    )
    return fig
