# Orbital Decay Telemetry Dashboard (Streamlit)

Presentation-ready Streamlit dashboard for the Champion Variant D Satellite Orbital Decay model (`hgb_variant_d_combined.joblib`). Connects directly to the deployed Hugging Face Space API via `gradio_client`, with optional local joblib fallback.

## Features Implemented for Phase 2 Review

- **Decay Rate Telemetry:** Top-level KPI cards displaying `periapsis_rate` (`km/day`), `mean_motion_rate` (`rev/day^2`), `BSTAR` drag, and orbital dimensions.
- **UTC Epoch Timeline:** Anchors observations to real UTC timestamps (`EPOCH`), elapsed mission duration, and estimated UTC re-entry date.
- **Interactive Telemetry Graphs:** Altitude decay profile (`APOAPSIS` and `PERIAPSIS` over UTC Epoch with projected descent to 120 km), orbital speedup (`MEAN_MOTION`), and held-out test replay accuracy (`Predicted vs. Actual`).
- **Approaching Earth Re-entry Diagram:** 2D orbital cross-section showing Earth, atmospheric drag zones, current orbital ellipse, and the inward spiral decay trajectory toward the 120 km re-entry interface.

## Run Locally

```bash
uv run --with-requirements streamlit/requirements.txt streamlit run streamlit/app.py
```

Or with a dedicated virtual environment:

```bash
pip install -r streamlit/requirements.txt
streamlit run streamlit/app.py
```

To pre-configure your Hugging Face Space ID:

```bash
export HF_SPACE_ID="your-username/your-space-name"
streamlit run streamlit/app.py
```
