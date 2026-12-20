"""
app.py

Aerospace Mission-Control Dashboard for Variant D Satellite Orbital Decay Prediction.
Connects to the deployed Hugging Face Gradio Space API (with optional local joblib
fallback) and addresses Phase 2 review requirements:
  - Explicit decay rate KPIs (km/day, rev/day^2, BSTAR drag)
  - UTC Epoch timeline and estimated re-entry timestamp
  - Interactive altitude and drag acceleration graphs over Epoch Time
  - Orbital approach and inward spiral re-entry diagram toward Earth
"""

from __future__ import annotations

from datetime import datetime, time, timezone
import os
import time as pytime

import numpy as np
import pandas as pd
import streamlit as st

from data_helpers import (
    MANUAL_SNAPSHOTS,
    build_synthetic_demo_trajectory,
    format_utc,
    load_replay_dataset,
)
from hf_client import (
    ORDERED_INPUT_NAMES,
    classify_horizon_bucket,
    connect_hf_space,
    find_local_model_path,
    load_local_model,
    normalize_space_id,
    predict_local,
    predict_local_batch,
    predict_via_hf_space,
)
from visuals import (
    build_altitude_decay_chart,
    build_countdown_comparison_chart,
    build_drag_acceleration_chart,
    build_reentry_diagram,
    get_regime_style,
)

st.set_page_config(
    page_title="Orbital Decay & Re-entry Telemetry",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean aerospace light-slate CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }
        .header-panel {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0284C7;
            border-radius: 8px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .header-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .header-subtitle {
            font-size: 0.88rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .pill-group {
            display: flex;
            gap: 0.5rem;
            align-items: center;
            flex-wrap: wrap;
        }
        .status-pill {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            border: 1px solid #CBD5E1;
            background: #F8FAFC;
            color: #0F172A;
            white-space: nowrap;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #64748B;
            margin-top: 0.4rem;
            font-variant-numeric: tabular-nums;
        }
        .timeline-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.95rem 1.2rem;
            margin-top: 0.75rem;
            margin-bottom: 0.95rem;
        }
        .timeline-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 0.55rem;
        }
        .timeline-title {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
        }
        .timeline-meta {
            font-size: 0.82rem;
            color: #334155;
            font-variant-numeric: tabular-nums;
        }
        .progress-track {
            width: 100%;
            height: 10px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .progress-fill {
            height: 100%;
            border-radius: 999px;
        }
        .stage-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.5rem;
            margin-top: 0.65rem;
        }
        .stage-box {
            border-radius: 6px;
            padding: 0.5rem 0.65rem;
            border: 1px solid #CBD5E1;
            background: #F8FAFC;
            text-align: center;
        }
        .stage-name {
            font-size: 0.72rem;
            font-weight: 700;
            color: #334155;
        }
        .stage-range {
            font-size: 0.70rem;
            color: #64748B;
            margin-top: 0.1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_replay_data() -> tuple[pd.DataFrame, str]:
    return load_replay_dataset()


@st.cache_resource(show_spinner=False)
def get_cached_local_model():
    return load_local_model()


@st.cache_resource(show_spinner=False)
def get_cached_hf_client(space_id: str, hf_token: str):
    return connect_hf_space(space_id, hf_token=hf_token or None)


@st.cache_data(show_spinner=False, ttl=300)
def cached_hf_predict(space_id: str, hf_token: str, ordered_values: tuple[float, ...]) -> dict:
    client, endpoint_kwargs = get_cached_hf_client(space_id, hf_token)
    features = dict(zip(ORDERED_INPUT_NAMES, ordered_values))
    return predict_via_hf_space(client, endpoint_kwargs, features)


def run_inference(
    features: dict[str, float],
    backend_mode: str,
    space_id: str,
    hf_token: str,
) -> tuple[dict, float]:
    """Execute prediction through selected backend and measure latency in ms."""
    t0 = pytime.perf_counter()
    if backend_mode == "Hugging Face Space API (Gradio)":
        ordered_values = tuple(float(features[k]) for k in ORDERED_INPUT_NAMES)
        res = cached_hf_predict(space_id, hf_token, ordered_values)
    else:
        model = get_cached_local_model()
        res = predict_local(model, features)
    latency_ms = (pytime.perf_counter() - t0) * 1000.0
    return res, latency_ms


def build_manual_pseudo_history(
    features: dict[str, float],
    obs_epoch: pd.Timestamp,
) -> pd.DataFrame:
    """
    Reconstruct a short recent orbital curve from the 20/10/5/3/current rolling
    window values so manual snapshot mode renders a coherent altitude and drag plot.
    """
    offsets_days = [-30.0, -15.0, -7.0, -3.0, 0.0]
    epochs = [obs_epoch + pd.Timedelta(days=d) for d in offsets_days]
    peri_vals = [
        features["periapsis_roll20"],
        features["periapsis_roll10"],
        features["periapsis_roll5"],
        features["periapsis_roll3"],
        features["PERIAPSIS"],
    ]
    spread = max(features["APOAPSIS"] - features["PERIAPSIS"], 0.0)
    apo_vals = [p + spread for p in peri_vals[:-1]] + [features["APOAPSIS"]]
    mm_vals = [
        features["mean_motion_roll20"],
        features["mean_motion_roll10"],
        features["mean_motion_roll5"],
        features["mean_motion_roll3"],
        features["MEAN_MOTION"],
    ]
    bstar_vals = [
        features["bstar_roll20"],
        features["bstar_roll10"],
        features["bstar_roll5"],
        features["bstar_roll3"],
        features["BSTAR"],
    ]
    return pd.DataFrame(
        {
            "EPOCH": epochs,
            "PERIAPSIS": peri_vals,
            "APOAPSIS": apo_vals,
            "MEAN_MOTION": mm_vals,
            "BSTAR": bstar_vals,
            "periapsis_rate": [features["periapsis_rate"]] * len(offsets_days),
        }
    )


def render_kpi_strip(
    predicted_days: float,
    obs_epoch: pd.Timestamp,
    features: dict[str, float],
    actual_days: float | None = None,
) -> None:
    """Render the 4 primary mission-control KPI cards."""
    reentry_dt = obs_epoch + pd.to_timedelta(max(predicted_days, 0.0), unit="D")
    style = get_regime_style(predicted_days)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        actual_note = (
            f" | Actual: {actual_days:.2f} d (Err: {abs(predicted_days - actual_days):.2f} d)"
            if actual_days is not None
            else ""
        )
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid {style['color']};">
                <div class="kpi-label">Predicted Remaining Lifetime</div>
                <div class="kpi-value" style="color: {style['color']};">{predicted_days:,.2f} days</div>
                <div class="kpi-sub">Est. Re-entry: {format_utc(reentry_dt)}{actual_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        peri_rate = features["periapsis_rate"]
        mm_rate = features["mean_motion_rate"]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Altitude Decay Rate</div>
                <div class="kpi-value">{peri_rate:+.3f} km/day</div>
                <div class="kpi-sub">Mean Motion Rate: {mm_rate:+.5f} rev/day^2</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        peri = features["PERIAPSIS"]
        apo = features["APOAPSIS"]
        period = features["PERIOD"]
        ecc = features["ECCENTRICITY"]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Current Orbit (Perigee / Apogee)</div>
                <div class="kpi-value">{peri:,.1f} / {apo:,.1f} km</div>
                <div class="kpi-sub">Period: {period:.1f} min | Eccentricity: {ecc:.5f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        bstar = features["BSTAR"]
        elapsed = features["days_since_first_epoch"]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Observation Epoch (UTC)</div>
                <div class="kpi-value" style="font-size: 1.25rem; padding-top: 0.2rem;">{format_utc(obs_epoch)}</div>
                <div class="kpi-sub">BSTAR Drag: {bstar:.5f} | Elapsed: {elapsed:,.1f} d</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_mission_timeline(
    first_epoch: pd.Timestamp,
    obs_epoch: pd.Timestamp,
    predicted_days: float,
) -> None:
    """Render the UTC Epoch progression bar from first TLE to estimated re-entry."""
    elapsed_days = max((obs_epoch - first_epoch).total_seconds() / 86400.0, 0.0)
    total_est_days = max(elapsed_days + max(predicted_days, 0.0), 1e-6)
    pct_elapsed = min(max((elapsed_days / total_est_days) * 100.0, 0.0), 100.0)
    reentry_dt = obs_epoch + pd.to_timedelta(max(predicted_days, 0.0), unit="D")
    style = get_regime_style(predicted_days)

    st.markdown(
        f"""
        <div class="timeline-card">
            <div class="timeline-row">
                <div class="timeline-title">Mission Epoch Timeline (UTC)</div>
                <div class="timeline-meta">
                    <b>First TLE:</b> {format_utc(first_epoch)}
                    &nbsp;|&nbsp;
                    <b>Current Epoch:</b> {format_utc(obs_epoch)} ({elapsed_days:,.1f} d elapsed)
                    &nbsp;|&nbsp;
                    <b>Est. Re-entry:</b> {format_utc(reentry_dt)} ({pct_elapsed:.1f}% lifecycle complete)
                </div>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {pct_elapsed:.2f}%; background: linear-gradient(90deg, #0284C7 0%, {style['color']} 100%);"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_terminal_stage_strip(predicted_days: float) -> None:
    """Render a 4-stage horizontal regime tracker highlighting proximity to last 30 days."""
    stages = [
        ("Nominal LEO", "> 365 days", predicted_days >= 365.0, "#0F766E", "#F0FDFA"),
        ("Moderate Decay", "180 - 365 days", 180.0 <= predicted_days < 365.0, "#0284C7", "#F0F9FF"),
        ("Active Decay", "30 - 180 days", 30.0 <= predicted_days < 180.0, "#D97706", "#FFFBEB"),
        ("Terminal Re-entry", "< 30 days", predicted_days < 30.0, "#DC2626", "#FEF2F2"),
    ]
    cards_html = []
    for name, rng, active, accent, bg in stages:
        border = f"2px solid {accent}" if active else "1px solid #CBD5E1"
        card_bg = bg if active else "#F8FAFC"
        title_color = accent if active else "#64748B"
        tag = " (ACTIVE)" if active else ""
        cards_html.append(
            f"""
            <div class="stage-box" style="border: {border}; background: {card_bg};">
                <div class="stage-name" style="color: {title_color};">{name}{tag}</div>
                <div class="stage-range">{rng}</div>
            </div>
            """
        )
    st.markdown(f'<div class="stage-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def main() -> None:
    inject_custom_css()

    # Load dataset and check available local model
    replay_df, dataset_source = get_replay_data()
    local_model_path = find_local_model_path()
    default_space_id = os.environ.get("HF_SPACE_ID", "")

    # Sidebar: Backend + Mode Configuration
    with st.sidebar:
        st.header("Telemetry Configuration")

        backend_options = ["Hugging Face Space API (Gradio)"]
        if local_model_path is not None:
            backend_options.append("Local Variant D Model (joblib)")

        default_idx = 0 if default_space_id else (1 if local_model_path is not None else 0)
        backend_mode = st.radio(
            "Inference Backend",
            options=backend_options,
            index=default_idx,
            help="Call the deployed Hugging Face Space via gradio_client or run local Variant D inference.",
        )

        space_id_input = ""
        hf_token_input = ""
        if backend_mode == "Hugging Face Space API (Gradio)":
            space_id_input = st.text_input(
                "Hugging Face Space ID or URL",
                value=default_space_id,
                placeholder="username/orbital-decay-prediction",
                help="Enter your HF Space slug (owner/space-name) or full Space URL.",
            )
            hf_token_input = st.text_input(
                "HF Access Token (optional, private Spaces only)",
                value=os.environ.get("HF_TOKEN", ""),
                type="password",
            )
            if st.button("Verify HF API Connection", width="stretch"):
                try:
                    with st.spinner("Connecting to Hugging Face Space..."):
                        slug = normalize_space_id(space_id_input)
                        _, ep = get_cached_hf_client(slug, hf_token_input)
                    st.success(f"Connected to {slug} (endpoint: {ep})")
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")
        else:
            st.caption(f"Local model: {local_model_path.name if local_model_path else 'Not found'}")

        st.divider()
        operating_mode = st.radio(
            "Dashboard Mode",
            options=[
                "Satellite Decay Replay (Test Set)",
                "Custom Telemetry / Snapshot",
            ],
        )

    # Prepare active telemetry state depending on mode
    actual_days: float | None = None
    full_sat_df: pd.DataFrame | None = None

    if operating_mode == "Satellite Decay Replay (Test Set)":
        sat_meta = (
            replay_df.groupby("NORAD_CAT_ID")
            .agg(
                OBJECT_NAME=("OBJECT_NAME", "first"),
                n_epochs=("EPOCH", "count"),
                min_days=("days_to_decay", "min"),
                max_days=("days_to_decay", "max"),
            )
            .reset_index()
        )
        sat_options = {
            int(row["NORAD_CAT_ID"]): (
                f"NORAD {int(row['NORAD_CAT_ID'])} - {row['OBJECT_NAME']} "
                f"({int(row['n_epochs'])} epochs, span {row['max_days']:.0f}d)"
            )
            for _, row in sat_meta.iterrows()
        }

        with st.sidebar:
            selected_sat_id = st.selectbox(
                "Select Held-Out Satellite",
                options=list(sat_options.keys()),
                format_func=lambda k: sat_options[k],
            )
            show_full_truth = st.checkbox(
                "Overlay Ground-Truth Future Curve",
                value=True,
                help="Show actual remaining lifetime and future decay curve for presentation verification.",
            )

        full_sat_df = (
            replay_df[replay_df["NORAD_CAT_ID"] == selected_sat_id]
            .sort_values("EPOCH")
            .reset_index(drop=True)
        )
        sat_name = str(full_sat_df["OBJECT_NAME"].iloc[0])
        sat_label = f"NORAD {selected_sat_id} ({sat_name})"

        n_epochs = len(full_sat_df)
        session_key = f"epoch_idx_{selected_sat_id}"
        if session_key not in st.session_state:
            # Default to ~20 days before decay so terminal behavior is immediately visible
            term_candidates = full_sat_df.index[full_sat_df["days_to_decay"] <= 25.0].tolist()
            st.session_state[session_key] = int(term_candidates[0]) if term_candidates else max(n_epochs - 1, 0)

        with st.sidebar:
            st.markdown("**Quick Epoch Jump**")
            b1, b2 = st.columns(2)
            b3, b4 = st.columns(2)

            def _jump_to(target_idx: int) -> None:
                st.session_state[session_key] = target_idx

            b1.button(
                "Mid-Life",
                width="stretch",
                on_click=_jump_to,
                args=(max(n_epochs // 2, 0),),
            )
            idx_120 = int((full_sat_df["days_to_decay"] - 120.0).abs().idxmin())
            b2.button(
                "~120 Days Left",
                width="stretch",
                on_click=_jump_to,
                args=(idx_120,),
            )
            idx_30 = int((full_sat_df["days_to_decay"] - 22.0).abs().idxmin())
            b3.button(
                "Last 30 Days",
                width="stretch",
                on_click=_jump_to,
                args=(idx_30,),
            )
            idx_7 = int((full_sat_df["days_to_decay"] - 5.0).abs().idxmin())
            b4.button(
                "Final 7 Days",
                width="stretch",
                on_click=_jump_to,
                args=(idx_7,),
            )

        st.session_state[session_key] = min(int(st.session_state[session_key]), max(n_epochs - 1, 0))
        selected_idx = st.slider(
            "Scrub Observation Epoch Index (Chronological TLE History)",
            min_value=0,
            max_value=max(n_epochs - 1, 0),
            key=session_key,
        )

        row_series = full_sat_df.iloc[selected_idx]
        obs_epoch = pd.Timestamp(row_series["EPOCH"])
        first_epoch = pd.Timestamp(full_sat_df["EPOCH"].iloc[0])
        actual_days = float(row_series["days_to_decay"])
        features = {col: float(row_series[col]) for col in ORDERED_INPUT_NAMES}
        history_df = full_sat_df.iloc[: selected_idx + 1].copy()
        future_truth_df = full_sat_df.iloc[selected_idx:].copy() if show_full_truth else None

        # Precompute batch predictions for test replay verification tab if local model exists
        if local_model_path is not None:
            local_m = get_cached_local_model()
            full_sat_df["predicted_days_to_decay"] = predict_local_batch(local_m, full_sat_df)

    else:
        show_full_truth = False
        with st.sidebar:
            snapshot_name = st.selectbox(
                "Load Example LEO Snapshot",
                options=list(MANUAL_SNAPSHOTS.keys()),
                index=0,
            )
            obs_date = st.date_input("Observation Epoch Date (UTC)", value=datetime(2026, 12, 20).date())
            obs_time = st.time_input("Observation Epoch Time (UTC)", value=time(12, 0))

        base_features = dict(MANUAL_SNAPSHOTS[snapshot_name])
        sat_label = f"Custom LEO Target ({snapshot_name.split('(')[0].strip()})"
        obs_epoch = pd.Timestamp(datetime.combine(obs_date, obs_time, tzinfo=timezone.utc))

        with st.expander("Adjust Orbital, Decay Rate, and Rolling Telemetry Inputs", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown("**Instantaneous Elements**")
                base_features["PERIAPSIS"] = st.number_input("PERIAPSIS (km)", value=float(base_features["PERIAPSIS"]), step=5.0)
                base_features["APOAPSIS"] = st.number_input("APOAPSIS (km)", value=float(base_features["APOAPSIS"]), step=5.0)
                base_features["MEAN_MOTION"] = st.number_input("MEAN_MOTION (rev/day)", value=float(base_features["MEAN_MOTION"]), format="%.4f", step=0.05)
                base_features["ECCENTRICITY"] = st.number_input("ECCENTRICITY", value=float(base_features["ECCENTRICITY"]), format="%.6f", step=0.0001)
                base_features["BSTAR"] = st.number_input("BSTAR (1/earth-radii)", value=float(base_features["BSTAR"]), format="%.6f", step=0.0001)
            with col_b:
                st.markdown("**Decay Rates & Acceleration**")
                base_features["periapsis_rate"] = st.number_input("periapsis_rate (km/day)", value=float(base_features["periapsis_rate"]), format="%.4f", step=0.1)
                base_features["mean_motion_rate"] = st.number_input("mean_motion_rate (rev/day^2)", value=float(base_features["mean_motion_rate"]), format="%.6f", step=0.001)
                base_features["MEAN_MOTION_DOT"] = st.number_input("MEAN_MOTION_DOT (rev/day^2)", value=float(base_features["MEAN_MOTION_DOT"]), format="%.6f", step=0.0005)
                base_features["PERIOD"] = st.number_input("PERIOD (min)", value=float(base_features["PERIOD"]), format="%.2f", step=0.5)
                base_features["SEMIMAJOR_AXIS"] = st.number_input("SEMIMAJOR_AXIS (km)", value=float(base_features["SEMIMAJOR_AXIS"]), format="%.1f", step=5.0)
            with col_c:
                st.markdown("**Lifecycle & 20-Epoch Rolling Context**")
                base_features["days_since_first_epoch"] = st.number_input("days_since_first_epoch (days)", value=float(base_features["days_since_first_epoch"]), min_value=0.0, step=10.0)
                base_features["lifetime_fraction"] = st.slider("lifetime_fraction (0 to 1)", min_value=0.0, max_value=1.0, value=float(base_features["lifetime_fraction"]), step=0.01)
                base_features["periapsis_roll20"] = st.number_input("periapsis_roll20 (km)", value=float(base_features["periapsis_roll20"]), step=5.0)
                base_features["mean_motion_roll20"] = st.number_input("mean_motion_roll20 (rev/day)", value=float(base_features["mean_motion_roll20"]), format="%.4f", step=0.05)
                base_features["bstar_roll20"] = st.number_input("bstar_roll20 (1/earth-radii)", value=float(base_features["bstar_roll20"]), format="%.6f", step=0.0001)

        features = base_features
        first_epoch = obs_epoch - pd.to_timedelta(features["days_since_first_epoch"], unit="D")
        history_df = build_manual_pseudo_history(features, obs_epoch)
        future_truth_df = None

    # Execute inference
    prediction_error: str | None = None
    if backend_mode == "Hugging Face Space API (Gradio)" and not normalize_space_id(space_id_input):
        prediction_error = (
            "Enter your Hugging Face Space ID in the sidebar (for example: username/orbital-decay-prediction) "
            "or switch Inference Backend to Local Variant D Model."
        )
        pred_result = {
            "predicted_days": 0.0,
            "horizon_bucket": "Awaiting HF Space ID",
            "raw_log1p": 0.0,
            "source": "Disconnected",
        }
        latency_ms = 0.0
    else:
        try:
            spinner_msg = (
                "Querying Hugging Face Space API (may take 30-60s if Space is waking from sleep)..."
                if backend_mode == "Hugging Face Space API (Gradio)"
                else "Running Variant D inference..."
            )
            with st.spinner(spinner_msg):
                pred_result, latency_ms = run_inference(
                    features=features,
                    backend_mode=backend_mode,
                    space_id=normalize_space_id(space_id_input),
                    hf_token=hf_token_input,
                )
        except Exception as exc:
            prediction_error = f"Inference request failed: {exc}"
            pred_result = {
                "predicted_days": 0.0,
                "horizon_bucket": "Error",
                "raw_log1p": 0.0,
                "source": "Error",
            }
            latency_ms = 0.0

    predicted_days = float(pred_result["predicted_days"])
    regime_style = get_regime_style(predicted_days)

    # Top Header Banner
    st.markdown(
        f"""
        <div class="header-panel">
            <div>
                <div class="header-title">LEO Satellite Orbital Decay & Re-entry Telemetry</div>
                <div class="header-subtitle">
                    Target: <b>{sat_label}</b> &nbsp;|&nbsp;
                    Model: Variant D HistGradientBoosting (2.44d MAE in &lt;30d terminal regime) &nbsp;|&nbsp;
                    Data Source: {dataset_source}
                </div>
            </div>
            <div class="pill-group">
                <span class="status-pill" style="background: {regime_style['bg']}; border-color: {regime_style['border']}; color: {regime_style['color']};">
                    {regime_style['label']}
                </span>
                <span class="status-pill">
                    Backend: {pred_result['source']} ({latency_ms:.0f} ms)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if prediction_error:
        st.warning(prediction_error)

    # Row 1: Core KPI Strip
    render_kpi_strip(
        predicted_days=predicted_days,
        obs_epoch=obs_epoch,
        features=features,
        actual_days=actual_days,
    )

    # Row 2: Mission Timeline Bar
    render_mission_timeline(
        first_epoch=first_epoch,
        obs_epoch=obs_epoch,
        predicted_days=predicted_days,
    )

    # Row 3: Centerpiece Visuals (Earth Approach Diagram + Altitude Decay Profile)
    left_col, right_col = st.columns([1.08, 1.0], gap="medium")

    with left_col:
        diagram_fig = build_reentry_diagram(
            perigee_km=features["PERIAPSIS"],
            apogee_km=features["APOAPSIS"],
            eccentricity=features["ECCENTRICITY"],
            predicted_days=predicted_days,
            periapsis_rate_km_day=features["periapsis_rate"],
            bstar=features["BSTAR"],
            sat_label=sat_label,
        )
        st.plotly_chart(diagram_fig, width="stretch")
        render_terminal_stage_strip(predicted_days)

    with right_col:
        alt_fig = build_altitude_decay_chart(
            history_df=history_df,
            current_epoch=obs_epoch,
            current_perigee=features["PERIAPSIS"],
            current_apogee=features["APOAPSIS"],
            predicted_days=predicted_days,
            future_truth_df=future_truth_df,
        )
        st.plotly_chart(alt_fig, width="stretch")

    # Row 4: Detailed Telemetry & Verification Tabs
    st.markdown("### Detailed Telemetry & Model Verification")
    tab_drag, tab_accuracy, tab_payload = st.tabs(
        [
            "Orbital Speedup & Drag Acceleration",
            "Test Replay Accuracy (Predicted vs. Actual)",
            "API Feature Payload (35 Features)",
        ]
    )

    with tab_drag:
        drag_fig = build_drag_acceleration_chart(history_df=history_df, current_epoch=obs_epoch)
        st.plotly_chart(drag_fig, width="stretch")

    with tab_accuracy:
        if full_sat_df is not None and "predicted_days_to_decay" in full_sat_df.columns and show_full_truth:
            sat_mae = float((full_sat_df["days_to_decay"] - full_sat_df["predicted_days_to_decay"]).abs().mean())
            term_df = full_sat_df[full_sat_df["days_to_decay"] < 30.0]
            term_mae = (
                float((term_df["days_to_decay"] - term_df["predicted_days_to_decay"]).abs().mean())
                if len(term_df) > 0
                else None
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Satellite Overall MAE", f"{sat_mae:.2f} days")
            m2.metric("Terminal (<30d) MAE", f"{term_mae:.2f} days" if term_mae is not None else "N/A")
            m3.metric("Tracked Epochs", f"{len(full_sat_df):,}")

            countdown_fig = build_countdown_comparison_chart(full_sat_df, current_epoch=obs_epoch)
            st.plotly_chart(countdown_fig, width="stretch")
        else:
            st.info(
                "Predicted vs. Actual countdown verification is available in Satellite Decay Replay mode "
                "when the local Variant D model is present and ground-truth overlay is enabled."
            )

    with tab_payload:
        payload_df = pd.DataFrame(
            {
                "Feature": ORDERED_INPUT_NAMES,
                "Value": [features[name] for name in ORDERED_INPUT_NAMES],
            }
        )
        p1, p2 = st.columns([2, 1])
        with p1:
            st.dataframe(payload_df, width="stretch", height=340, hide_index=True)
        with p2:
            st.markdown("**Inference Output Summary**")
            st.json(
                {
                    "backend": pred_result["source"],
                    "predicted_days_to_decay": pred_result["predicted_days"],
                    "predicted_horizon_bucket": pred_result["horizon_bucket"],
                    "raw_log1p_prediction": pred_result["raw_log1p"],
                    "observation_epoch_utc": format_utc(obs_epoch),
                    "estimated_reentry_utc": format_utc(
                        obs_epoch + pd.to_timedelta(max(predicted_days, 0.0), unit="D")
                    ),
                }
            )


if __name__ == "__main__":
    main()
