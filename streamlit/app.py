"""
app.py

Aerospace Mission-Control Dashboard for Variant D Satellite Orbital Decay Prediction.
Runs 100% of model inference remotely through the deployed Hugging Face Gradio Space:
  https://huggingface.co/spaces/adityamoolya/orbital-decay-prediction

Modes:
  1. Paste TLE / CelesTrak GP History: paste 2+ (20+ recommended) TLEs or CelesTrak
     CSV rows one after another or in bulk, with a real STARLINK-1171 placeholder.
  2. Satellite Decay Replay (Test Set): scrub real held-out test satellites epoch-by-epoch.
"""

from __future__ import annotations

import hashlib
import os
import time as pytime

import numpy as np
import pandas as pd
import streamlit as st

from data_helpers import format_utc, load_replay_dataset
from hf_client import (
    DEFAULT_HF_SPACE_ID,
    HF_SPACE_URL,
    ORDERED_INPUT_NAMES,
    connect_hf_space,
    normalize_space_id,
    predict_batch_via_hf_space,
    predict_via_hf_space,
)
from tle_parser import (
    MIN_EPOCHS_REQUIRED,
    REAL_PLACEHOLDER_META,
    REAL_TLE_PLACEHOLDER,
    RECOMMENDED_EPOCHS,
    SAMPLE_CELESTRAK_CSV,
    SPACE_TRACK_JSON_EXAMPLE,
    append_telemetry_text,
    build_variant_d_trajectory,
    parse_telemetry_text,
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
            padding-top: 1.15rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }
        .header-panel {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0284C7;
            border-radius: 8px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 0.9rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .header-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .header-subtitle {
            font-size: 0.87rem;
            color: #475569;
            margin-top: 0.22rem;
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
            padding: 0.30rem 0.75rem;
            border-radius: 999px;
            border: 1px solid #CBD5E1;
            background: #F8FAFC;
            color: #0F172A;
            white-space: nowrap;
        }
        .hf-sidebar-card {
            background: #F0F9FF;
            border: 1px solid #BAE6FD;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.65rem;
        }
        .hf-sidebar-title {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0369A1;
        }
        .hf-sidebar-slug {
            font-size: 0.86rem;
            font-weight: 600;
            color: #0F172A;
            margin-top: 0.2rem;
            word-break: break-all;
        }
        .epoch-guide-box {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0284C7;
            border-radius: 6px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.75rem;
            font-size: 0.86rem;
            color: #1E293B;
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
            font-size: 1.55rem;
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
            padding: 0.9rem 1.15rem;
            margin-top: 0.7rem;
            margin-bottom: 0.9rem;
        }
        .timeline-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 0.5rem;
        }
        .timeline-title {
            font-size: 0.75rem;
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
            margin-top: 0.6rem;
        }
        .stage-box {
            border-radius: 6px;
            padding: 0.48rem 0.6rem;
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
def get_cached_hf_client(space_id: str, hf_token: str):
    return connect_hf_space(space_id, hf_token=hf_token or None)


@st.cache_data(show_spinner=False, ttl=600)
def cached_hf_predict(space_id: str, hf_token: str, ordered_values: tuple[float, ...]) -> dict:
    client, endpoints = get_cached_hf_client(space_id, hf_token)
    features = dict(zip(ORDERED_INPUT_NAMES, ordered_values))
    return predict_via_hf_space(client, endpoints, features)


def run_hf_inference(
    features: dict[str, float],
    space_id: str,
    hf_token: str,
) -> tuple[dict, float]:
    """Execute prediction strictly through Hugging Face Space API and measure latency."""
    t0 = pytime.perf_counter()
    ordered_values = tuple(float(features[k]) for k in ORDERED_INPUT_NAMES)
    res = cached_hf_predict(space_id, hf_token, ordered_values)
    latency_ms = (pytime.perf_counter() - t0) * 1000.0
    return res, latency_ms


def _render_hf_error(exc: Exception) -> None:
    msg = str(exc)
    if "ZeroGPU quota" in msg or "exceeded" in msg.lower():
        st.warning(
            "Hugging Face Space anonymous ZeroGPU quota reached for this IP. "
            "Paste a free Hugging Face Access Token under **Connection Options** in the sidebar to continue."
        )
    else:
        st.error(f"Hugging Face Space inference failed: {msg}")


def render_kpi_strip(
    predicted_days: float | None,
    obs_epoch: pd.Timestamp,
    features: dict[str, float],
    actual_days: float | None = None,
) -> None:
    """Render the 4 primary mission-control KPI cards."""
    if predicted_days is None:
        style = {"color": "#64748B"}
        pred_display = "Pending"
        reentry_sub = "Click Predict via Hugging Face Space"
    else:
        style = get_regime_style(predicted_days)
        reentry_dt = obs_epoch + pd.to_timedelta(max(predicted_days, 0.0), unit="D")
        pred_display = f"{predicted_days:,.2f} days"
        actual_note = (
            f" | Actual: {actual_days:.2f} d (Err: {abs(predicted_days - actual_days):.2f} d)"
            if actual_days is not None
            else ""
        )
        reentry_sub = f"Est. Re-entry: {format_utc(reentry_dt)}{actual_note}"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid {style['color']};">
                <div class="kpi-label">Predicted Remaining Lifetime</div>
                <div class="kpi-value" style="color: {style['color']};">{pred_display}</div>
                <div class="kpi-sub">{reentry_sub}</div>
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
                <div class="kpi-value" style="font-size: 1.22rem; padding-top: 0.2rem;">{format_utc(obs_epoch)}</div>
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


def render_telemetry_visuals(
    sat_label: str,
    obs_epoch: pd.Timestamp,
    first_epoch: pd.Timestamp,
    features: dict[str, float],
    history_df: pd.DataFrame,
    predicted_days: float | None,
    pred_result: dict,
    latency_ms: float,
    actual_days: float | None = None,
    future_truth_df: pd.DataFrame | None = None,
    batch_eval_df: pd.DataFrame | None = None,
    on_evaluate_trajectory=None,
    trajectory_button_label: str = "Evaluate HF Predictions Across Timeline",
) -> None:
    """Shared mission-control visual layout for both Replay and Pasted TLE modes."""
    effective_days = predicted_days if predicted_days is not None else 0.0
    regime_style = (
        get_regime_style(predicted_days)
        if predicted_days is not None
        else {"label": "Awaiting Inference", "color": "#475569", "bg": "#F8FAFC", "border": "#CBD5E1"}
    )

    render_kpi_strip(
        predicted_days=predicted_days,
        obs_epoch=obs_epoch,
        features=features,
        actual_days=actual_days,
    )

    if predicted_days is not None:
        render_mission_timeline(
            first_epoch=first_epoch,
            obs_epoch=obs_epoch,
            predicted_days=predicted_days,
        )

    left_col, right_col = st.columns([1.06, 1.0], gap="medium")

    with left_col:
        diagram_fig = build_reentry_diagram(
            perigee_km=features["PERIAPSIS"],
            apogee_km=features["APOAPSIS"],
            eccentricity=features["ECCENTRICITY"],
            predicted_days=effective_days,
            periapsis_rate_km_day=features["periapsis_rate"],
            bstar=features["BSTAR"],
            sat_label=sat_label,
        )
        st.plotly_chart(diagram_fig, width="stretch")
        if predicted_days is not None:
            render_terminal_stage_strip(predicted_days)

    with right_col:
        alt_fig = build_altitude_decay_chart(
            history_df=history_df,
            current_epoch=obs_epoch,
            current_perigee=features["PERIAPSIS"],
            current_apogee=features["APOAPSIS"],
            predicted_days=predicted_days if predicted_days is not None else -1.0,
            future_truth_df=future_truth_df,
        )
        st.plotly_chart(alt_fig, width="stretch")

    st.markdown("### Detailed Telemetry & Hugging Face Trajectory Analysis")
    tab_drag, tab_countdown, tab_payload = st.tabs(
        [
            "Orbital Speedup & Drag Acceleration",
            "Predicted Decay Countdown (HF Space)",
            "Parsed Telemetry & 35-Feature Payload",
        ]
    )

    with tab_drag:
        drag_fig = build_drag_acceleration_chart(history_df=history_df, current_epoch=obs_epoch)
        st.plotly_chart(drag_fig, width="stretch")

    with tab_countdown:
        if on_evaluate_trajectory is not None:
            if st.button(trajectory_button_label, type="secondary"):
                on_evaluate_trajectory()

        if batch_eval_df is not None and "predicted_days_to_decay" in batch_eval_df.columns:
            has_truth = "days_to_decay" in batch_eval_df.columns and batch_eval_df["days_to_decay"].notna().any()
            if has_truth:
                valid = batch_eval_df.dropna(subset=["days_to_decay", "predicted_days_to_decay"])
                sat_mae = float((valid["days_to_decay"] - valid["predicted_days_to_decay"]).abs().mean())
                m1, m2 = st.columns(2)
                m1.metric("Sampled Trajectory MAE (HF Space)", f"{sat_mae:.2f} days")
                m2.metric("Evaluated Epochs", f"{len(valid):,}")
            countdown_fig = build_countdown_comparison_chart(batch_eval_df, current_epoch=obs_epoch)
            st.plotly_chart(countdown_fig, width="stretch")
        else:
            st.info(
                "Click the evaluation button above to run multi-epoch trajectory predictions directly on "
                "Hugging Face Space and plot the remaining-lifetime countdown curve."
            )

    with tab_payload:
        p1, p2 = st.columns([1.6, 1.0])
        with p1:
            payload_df = pd.DataFrame(
                {
                    "Feature": ORDERED_INPUT_NAMES,
                    "Value": [features[name] for name in ORDERED_INPUT_NAMES],
                }
            )
            st.dataframe(payload_df, width="stretch", height=340, hide_index=True)
        with p2:
            st.markdown("**Hugging Face Space Inference Summary**")
            st.json(
                {
                    "space_id": DEFAULT_HF_SPACE_ID,
                    "endpoint": HF_SPACE_URL,
                    "status": regime_style["label"],
                    "latency_ms": round(latency_ms, 1),
                    "predicted_days_to_decay": pred_result.get("predicted_days"),
                    "predicted_horizon_bucket": pred_result.get("horizon_bucket"),
                    "raw_log1p_prediction": pred_result.get("raw_log1p"),
                    "observation_epoch_utc": format_utc(obs_epoch),
                    "estimated_reentry_utc": (
                        format_utc(obs_epoch + pd.to_timedelta(max(predicted_days, 0.0), unit="D"))
                        if predicted_days is not None
                        else None
                    ),
                }
            )


def _init_paste_state() -> None:
    if "tle_buffer" not in st.session_state:
        st.session_state["tle_buffer"] = REAL_TLE_PLACEHOLDER
    if "prior_days_tracked" not in st.session_state:
        st.session_state["prior_days_tracked"] = float(REAL_PLACEHOLDER_META["prior_days_tracked"])
    if "lifetime_fraction_end" not in st.session_state:
        st.session_state["lifetime_fraction_end"] = float(REAL_PLACEHOLDER_META["lifetime_fraction"])
    if "append_tle_box" not in st.session_state:
        st.session_state["append_tle_box"] = ""


def _load_real_tle_example() -> None:
    st.session_state["tle_buffer"] = REAL_TLE_PLACEHOLDER
    st.session_state["prior_days_tracked"] = float(REAL_PLACEHOLDER_META["prior_days_tracked"])
    st.session_state["lifetime_fraction_end"] = float(REAL_PLACEHOLDER_META["lifetime_fraction"])
    st.session_state.pop("paste_batch_df", None)


def _load_json_example() -> None:
    st.session_state["tle_buffer"] = SPACE_TRACK_JSON_EXAMPLE
    st.session_state["prior_days_tracked"] = float(REAL_PLACEHOLDER_META["prior_days_tracked"])
    st.session_state["lifetime_fraction_end"] = float(REAL_PLACEHOLDER_META["lifetime_fraction"])
    st.session_state.pop("paste_batch_df", None)


def _load_csv_example() -> None:
    st.session_state["tle_buffer"] = SAMPLE_CELESTRAK_CSV
    st.session_state["prior_days_tracked"] = 0.0
    st.session_state["lifetime_fraction_end"] = 0.50
    st.session_state.pop("paste_batch_df", None)


def _clear_tle_buffer() -> None:
    st.session_state["tle_buffer"] = ""
    st.session_state["prior_days_tracked"] = 0.0
    st.session_state["lifetime_fraction_end"] = 0.50
    st.session_state.pop("paste_hf_result", None)
    st.session_state.pop("paste_batch_df", None)


def _append_single_tle() -> None:
    addition = st.session_state.get("append_tle_box", "").strip()
    if not addition:
        return
    current = st.session_state.get("tle_buffer", "")
    st.session_state["tle_buffer"] = append_telemetry_text(current, addition)
    st.session_state["append_tle_box"] = ""
    st.session_state.pop("paste_batch_df", None)


def render_paste_tle_mode(space_id: str, hf_token: str) -> None:
    """Interactive mode where users paste Space-Track JSON, TLEs, or CelesTrak GP CSV rows."""
    _init_paste_state()

    st.markdown(
        f"""
        <div class="epoch-guide-box">
            <b>Paste Space-Track JSON (recommended), 2/3-Line TLEs, or CelesTrak GP CSV:</b><br>
            <b>Epoch History Needed:</b> Minimum <b>{MIN_EPOCHS_REQUIRED} chronological records</b> (to compute decay rates <code>Δ/Δt</code>),
            <b>{RECOMMENDED_EPOCHS}+ records recommended</b> (fills the 3-, 5-, 10-, and 20-epoch rolling averages &amp; <code>BSTAR</code> volatility).<br>
            <b>Space-Track JSON Tip:</b> Paste either a full JSON array <code>[&#123;...&#125;, &#123;...&#125;]</code> or comma-separated objects <code>&#123;...&#125;, &#123;...&#125;,</code> directly from Space-Track API output. <code>LAUNCH_DATE</code> is not required.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Example: How Space-Track JSON Should Look (Click to Preview Format)", expanded=False):
        st.caption(
            "Model reads `EPOCH`, `MEAN_MOTION`, `ECCENTRICITY`, `INCLINATION`, `BSTAR`, `MEAN_MOTION_DOT`, `MEAN_MOTION_DDOT`, "
            "`SEMIMAJOR_AXIS`, `PERIOD`, `APOAPSIS`, `PERIAPSIS` (auto-derived if absent), plus optional `NORAD_CAT_ID`, `OBJECT_NAME`, `GP_ID`. "
            "Extra Space-Track metadata fields (`CCSDS_OMM_VERS`, `RA_OF_ASC_NODE`, `LAUNCH_DATE`, `TLE_LINE1`, etc.) are accepted cleanly and ignored."
        )
        st.code(SPACE_TRACK_JSON_EXAMPLE, language="json")

    with st.expander("Telemetry Input Buffer & Sequential Append", expanded=True):
        btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([1.45, 1.15, 1.15, 0.85])
        btn_col1.button(
            "Load Default (20 JSON Epochs: STARLINK-1171)",
            width="stretch",
            on_click=_load_real_tle_example,
        )
        btn_col2.button(
            "Load 2-Epoch JSON Example",
            width="stretch",
            on_click=_load_json_example,
        )
        btn_col3.button(
            "Load CelesTrak CSV Demo",
            width="stretch",
            on_click=_load_csv_example,
        )
        btn_col4.button(
            "Clear Buffer",
            width="stretch",
            on_click=_clear_tle_buffer,
        )

        left_in, right_in = st.columns([1.45, 1.0], gap="medium")
        with left_in:
            st.text_area(
                "Space-Track JSON / TLE Sequence (pre-loaded with 20 real STARLINK-1171 JSON epochs)",
                key="tle_buffer",
                height=240,
                help="Paste Space-Track OMM JSON ([{...}, {...}] or {...}, {...},), 2-line/3-line TLEs, or CelesTrak GP CSV rows.",
            )
        with right_in:
            st.text_area(
                "Paste & Append Next JSON Object / TLE One After Another",
                key="append_tle_box",
                height=120,
                placeholder='Paste 1+ Space-Track JSON objects {"EPOCH": ...}, a 2-line TLE, or 1 CSV row...',
            )
            st.button("Append Epoch(s) to Sequence (+)", width="stretch", on_click=_append_single_tle)

            lc1, lc2 = st.columns(2)
            with lc1:
                prior_days = st.number_input(
                    "Prior Tracked Days",
                    key="prior_days_tracked",
                    min_value=0.0,
                    step=30.0,
                    help="Days tracked before the first pasted TLE (e.g. 2426.8d for STARLINK-1171; leave 0 if full history is pasted).",
                )
            with lc2:
                life_frac = st.slider(
                    "Lifecycle Fraction",
                    key="lifetime_fraction_end",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    help="Estimated fraction of orbital life elapsed (0 = launch/start, 1 = re-entry). Note: unknown in advance for active satellites.",
                )

    parsed_df, warnings = parse_telemetry_text(st.session_state["tle_buffer"])
    for w in warnings:
        st.warning(w)

    n_parsed = len(parsed_df)
    if n_parsed == 0:
        st.info(
            "No valid Space-Track JSON, TLE, or CelesTrak GP CSV rows detected yet. Paste at least **2 epochs** "
            "(**20+ recommended**), or click **Load Default (20 JSON Epochs: STARLINK-1171)** above."
        )
        return

    if n_parsed < MIN_EPOCHS_REQUIRED:
        st.warning(
            f"**{n_parsed} epoch parsed** (`{parsed_df['OBJECT_NAME'].iloc[0]}`, "
            f"Perigee {parsed_df['PERIAPSIS'].iloc[0]:.1f} km / Apogee {parsed_df['APOAPSIS'].iloc[0]:.1f} km). "
            f"Minimum **{MIN_EPOCHS_REQUIRED} epochs** are needed to compute orbital decay rates (`Δ/Δt`), "
            f"and **{RECOMMENDED_EPOCHS}+ epochs** are recommended for full rolling windows. "
            "Paste another Space-Track JSON object, TLE, or CSV row in **Paste & Append Next JSON Object / TLE One After Another** "
            "and click **Append Epoch(s) to Sequence (+)**."
        )
        st.dataframe(
            parsed_df[["NORAD_CAT_ID", "OBJECT_NAME", "EPOCH", "PERIAPSIS", "APOAPSIS", "MEAN_MOTION", "BSTAR"]],
            width="stretch",
            hide_index=True,
        )
        return

    feature_df = build_variant_d_trajectory(
        parsed_df,
        prior_days_tracked=float(prior_days),
        lifetime_fraction_end=float(life_frac),
    )
    if feature_df.empty:
        st.error(
            "Parsed epochs have identical timestamps (`dt = 0`), so time-derivative rates could not be computed. "
            "Provide at least 2 distinct observation timestamps."
        )
        return

    latest_row = feature_df.iloc[-1]
    obs_epoch = pd.Timestamp(latest_row["EPOCH"])
    first_epoch = pd.Timestamp(feature_df["EPOCH"].iloc[0]) - pd.to_timedelta(float(prior_days), unit="D")
    norad_id = int(latest_row["NORAD_CAT_ID"])
    sat_name = str(latest_row["OBJECT_NAME"])
    sat_label = f"NORAD {norad_id} ({sat_name})" if norad_id else sat_name
    features = {col: float(latest_row[col]) for col in ORDERED_INPUT_NAMES}

    # Readiness status bar + Predict trigger
    bar_left, bar_right = st.columns([2.2, 1.0])
    with bar_left:
        if n_parsed >= RECOMMENDED_EPOCHS:
            st.success(
                f"**Ready — {n_parsed} epochs parsed** ({len(feature_df)} complete feature rows, "
                f"full {RECOMMENDED_EPOCHS}-epoch rolling history active) | Latest Epoch: `{format_utc(obs_epoch)}`"
            )
        else:
            remaining_rec = RECOMMENDED_EPOCHS - n_parsed
            st.info(
                f"**{n_parsed} epochs parsed** ({len(feature_df)} complete feature rows) — "
                f"Minimum met ({MIN_EPOCHS_REQUIRED}+). Add **{remaining_rec} more** for full {RECOMMENDED_EPOCHS}-epoch rolling accuracy."
            )

    run_clicked = bar_right.button(
        "Predict Decay via Hugging Face Space",
        type="primary",
        width="stretch",
    )

    state_sig = hashlib.sha256(
        f"{st.session_state['tle_buffer']}|{prior_days:.4f}|{life_frac:.4f}|{space_id}".encode()
    ).hexdigest()

    cached_entry = st.session_state.get("paste_hf_result")
    should_auto_run_placeholder = (
        cached_entry is None
        and st.session_state["tle_buffer"].strip() == REAL_TLE_PLACEHOLDER.strip()
    )

    if run_clicked or should_auto_run_placeholder:
        try:
            with st.spinner(f"Querying Hugging Face Space ({space_id})..."):
                pred_result, latency_ms = run_hf_inference(
                    features=features,
                    space_id=space_id,
                    hf_token=hf_token,
                )
            st.session_state["paste_hf_result"] = {
                "sig": state_sig,
                "pred_result": pred_result,
                "latency_ms": latency_ms,
            }
            cached_entry = st.session_state["paste_hf_result"]
        except Exception as exc:
            _render_hf_error(exc)

    if cached_entry and cached_entry["sig"] == state_sig:
        pred_result = cached_entry["pred_result"]
        predicted_days = float(pred_result["predicted_days"])
        latency_ms = float(cached_entry["latency_ms"])
    else:
        pred_result = {
            "predicted_days": None,
            "horizon_bucket": "Click Predict to update",
            "raw_log1p": None,
            "source": "Hugging Face Space API",
        }
        predicted_days = None
        latency_ms = 0.0
        if cached_entry is not None:
            st.info("Telemetry sequence updated locally. Click **Predict Decay via Hugging Face Space** to refresh inference.")

    actual_note_days = 0.44 if (norad_id == 45062 and len(feature_df) == 19) else None

    def _eval_pasted_batch() -> None:
        try:
            with st.spinner("Evaluating pasted epochs on Hugging Face Space..."):
                client, endpoints = get_cached_hf_client(space_id, hf_token)
                st.session_state["paste_batch_df"] = predict_batch_via_hf_space(
                    client, endpoints, feature_df, max_points=8
                )
        except Exception as exc:
            _render_hf_error(exc)

    regime_style = (
        get_regime_style(predicted_days)
        if predicted_days is not None
        else {"label": "Awaiting HF Inference", "color": "#475569", "bg": "#F8FAFC", "border": "#CBD5E1"}
    )

    st.markdown(
        f"""
        <div class="header-panel">
            <div>
                <div class="header-title">LEO Satellite Orbital Decay &amp; Re-entry Telemetry</div>
                <div class="header-subtitle">
                    Target: <b>{sat_label}</b> &nbsp;|&nbsp;
                    Epochs Parsed: <b>{n_parsed}</b> ({len(feature_df)} valid rate rows) &nbsp;|&nbsp;
                    Model: Variant D via Hugging Face Space
                </div>
            </div>
            <div class="pill-group">
                <span class="status-pill" style="background: {regime_style['bg']}; border-color: {regime_style['border']}; color: {regime_style['color']};">
                    {regime_style['label']}
                </span>
                <span class="status-pill">
                    HF Space: {space_id} ({latency_ms:.0f} ms)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_telemetry_visuals(
        sat_label=sat_label,
        obs_epoch=obs_epoch,
        first_epoch=first_epoch,
        features=features,
        history_df=feature_df,
        predicted_days=predicted_days,
        pred_result=pred_result,
        latency_ms=latency_ms,
        actual_days=actual_note_days,
        future_truth_df=None,
        batch_eval_df=st.session_state.get("paste_batch_df"),
        on_evaluate_trajectory=_eval_pasted_batch,
        trajectory_button_label="Evaluate HF Predictions Across Pasted Epochs (max 8 calls)",
    )


def render_replay_mode(space_id: str, hf_token: str) -> None:
    """Held-out test satellite replay mode evaluated exclusively via Hugging Face Space."""
    replay_df, dataset_source = get_replay_data()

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
        term_candidates = full_sat_df.index[full_sat_df["days_to_decay"] <= 25.0].tolist()
        st.session_state[session_key] = int(term_candidates[0]) if term_candidates else max(n_epochs - 1, 0)

    with st.sidebar:
        st.markdown("**Quick Epoch Jump**")
        b1, b2 = st.columns(2)
        b3, b4 = st.columns(2)

        def _jump_to(target_idx: int) -> None:
            st.session_state[session_key] = target_idx

        b1.button("Mid-Life", width="stretch", on_click=_jump_to, args=(max(n_epochs // 2, 0),))
        idx_120 = int((full_sat_df["days_to_decay"] - 120.0).abs().idxmin())
        b2.button("~120 Days Left", width="stretch", on_click=_jump_to, args=(idx_120,))
        idx_30 = int((full_sat_df["days_to_decay"] - 22.0).abs().idxmin())
        b3.button("Last 30 Days", width="stretch", on_click=_jump_to, args=(idx_30,))
        idx_7 = int((full_sat_df["days_to_decay"] - 5.0).abs().idxmin())
        b4.button("Final 7 Days", width="stretch", on_click=_jump_to, args=(idx_7,))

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

    predicted_days: float | None = None
    pred_result: dict = {"predicted_days": None, "horizon_bucket": "Unavailable", "raw_log1p": None}
    latency_ms = 0.0

    try:
        with st.spinner(f"Querying Hugging Face Space ({space_id})..."):
            pred_result, latency_ms = run_hf_inference(
                features=features,
                space_id=space_id,
                hf_token=hf_token,
            )
            predicted_days = float(pred_result["predicted_days"])
    except Exception as exc:
        _render_hf_error(exc)

    batch_key = f"replay_batch_{selected_sat_id}"

    def _eval_replay_batch() -> None:
        try:
            with st.spinner("Evaluating sampled trajectory on Hugging Face Space..."):
                client, endpoints = get_cached_hf_client(space_id, hf_token)
                st.session_state[batch_key] = predict_batch_via_hf_space(
                    client, endpoints, full_sat_df, max_points=8
                )
        except Exception as exc:
            _render_hf_error(exc)

    regime_style = (
        get_regime_style(predicted_days)
        if predicted_days is not None
        else {"label": "Connection Issue", "color": "#475569", "bg": "#F8FAFC", "border": "#CBD5E1"}
    )

    st.markdown(
        f"""
        <div class="header-panel">
            <div>
                <div class="header-title">LEO Satellite Orbital Decay &amp; Re-entry Telemetry</div>
                <div class="header-subtitle">
                    Target: <b>{sat_label}</b> &nbsp;|&nbsp;
                    Model: Variant D via Hugging Face Space (2.44d MAE in &lt;30d regime) &nbsp;|&nbsp;
                    Source: {dataset_source}
                </div>
            </div>
            <div class="pill-group">
                <span class="status-pill" style="background: {regime_style['bg']}; border-color: {regime_style['border']}; color: {regime_style['color']};">
                    {regime_style['label']}
                </span>
                <span class="status-pill">
                    HF Space: {space_id} ({latency_ms:.0f} ms)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_telemetry_visuals(
        sat_label=sat_label,
        obs_epoch=obs_epoch,
        first_epoch=first_epoch,
        features=features,
        history_df=history_df,
        predicted_days=predicted_days,
        pred_result=pred_result,
        latency_ms=latency_ms,
        actual_days=actual_days,
        future_truth_df=future_truth_df,
        batch_eval_df=st.session_state.get(batch_key),
        on_evaluate_trajectory=_eval_replay_batch,
        trajectory_button_label="Evaluate Sampled Trajectory via Hugging Face Space (8 Epochs)",
    )


def main() -> None:
    inject_custom_css()
    default_space_id = os.environ.get("HF_SPACE_ID", DEFAULT_HF_SPACE_ID)

    with st.sidebar:
        st.header("Orbital Telemetry Control")
        st.markdown(
            f"""
            <div class="hf-sidebar-card">
                <div class="hf-sidebar-title">Inference Engine (Hugging Face Only)</div>
                <div class="hf-sidebar-slug">
                    <a href="{HF_SPACE_URL}" target="_blank" style="text-decoration:none; color:#0284C7;">
                        {DEFAULT_HF_SPACE_ID}
                    </a>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Connection Options", expanded=False):
            space_id_raw = st.text_input(
                "Hugging Face Space ID or URL",
                value=default_space_id,
                help="Defaults to adityamoolya/orbital-decay-prediction.",
            )
            hf_token_input = st.text_input(
                "HF Access Token (optional, increases ZeroGPU quota)",
                value=os.environ.get("HF_TOKEN", ""),
                type="password",
            )
            if st.button("Verify HF Connection", width="stretch"):
                try:
                    with st.spinner("Connecting to Hugging Face Space..."):
                        slug = normalize_space_id(space_id_raw)
                        _, endpoints = get_cached_hf_client(slug, hf_token_input)
                    st.success(f"Connected to {slug} (endpoint: {endpoints['single']})")
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")

        space_id = normalize_space_id(space_id_raw)

        st.divider()
        operating_mode = st.radio(
            "Dashboard Mode",
            options=[
                "Paste Space-Track JSON / TLE / CSV",
                "Satellite Decay Replay (Test Set)",
            ],
        )

    if operating_mode == "Paste Space-Track JSON / TLE / CSV":
        render_paste_tle_mode(space_id=space_id, hf_token=hf_token_input)
    else:
        render_replay_mode(space_id=space_id, hf_token=hf_token_input)


if __name__ == "__main__":
    main()
