"""
app.py

Gradio web interface for the Champion Variant D Satellite Orbital Decay model
(`hgb_variant_d_combined.joblib`), deployed on Hugging Face Spaces.
"""

from pathlib import Path
import gradio as gr
import joblib
import numpy as np
import pandas as pd

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(fn):
        return fn

MODEL_PATH = Path(__file__).resolve().parent / "hgb_variant_d_combined.joblib"
model = joblib.load(MODEL_PATH)
FEATURE_COLS = list(model.feature_names_in_)

# Ordered feature specs: (name, default, label_with_unit)
FEATURE_GROUPS = {
    "Native Orbital Elements (Space-Track GP / OMM)": [
        ("MEAN_MOTION", 14.50, "MEAN_MOTION (rev/day)"),
        ("ECCENTRICITY", 0.0010, "ECCENTRICITY (-)"),
        ("INCLINATION", 53.00, "INCLINATION (deg)"),
        ("BSTAR", 0.00050, "BSTAR (1/earth-radii)"),
        ("MEAN_MOTION_DOT", 0.00010, "MEAN_MOTION_DOT (rev/day^2)"),
        ("MEAN_MOTION_DDOT", 0.0, "MEAN_MOTION_DDOT (rev/day^3)"),
        ("SEMIMAJOR_AXIS", 7000.0, "SEMIMAJOR_AXIS (km)"),
        ("PERIOD", 95.0, "PERIOD (min)"),
        ("APOAPSIS", 630.0, "APOAPSIS (km)"),
        ("PERIAPSIS", 620.0, "PERIAPSIS (km)"),
    ],
    "Dynamic Rates of Change (per day)": [
        ("mean_motion_rate", 1.0e-05, "mean_motion_rate (rev/day^2)"),
        ("bstar_rate", 0.0, "bstar_rate (1/earth-radii/day)"),
        ("eccentricity_rate", 0.0, "eccentricity_rate (1/day)"),
        ("periapsis_rate", -0.05, "periapsis_rate (km/day)"),
    ],
    "Rolling Means (3 / 5 / 10 / 20 Epochs)": [
        ("mean_motion_roll3", 14.49, "mean_motion_roll3 (rev/day)"),
        ("bstar_roll3", 0.00049, "bstar_roll3 (1/earth-radii)"),
        ("eccentricity_roll3", 0.00105, "eccentricity_roll3 (-)"),
        ("periapsis_roll3", 621.0, "periapsis_roll3 (km)"),
        ("mean_motion_roll5", 14.50, "mean_motion_roll5 (rev/day)"),
        ("bstar_roll5", 0.00050, "bstar_roll5 (1/earth-radii)"),
        ("eccentricity_roll5", 0.0010, "eccentricity_roll5 (-)"),
        ("periapsis_roll5", 620.0, "periapsis_roll5 (km)"),
        ("mean_motion_roll10", 14.48, "mean_motion_roll10 (rev/day)"),
        ("bstar_roll10", 0.00048, "bstar_roll10 (1/earth-radii)"),
        ("eccentricity_roll10", 0.0011, "eccentricity_roll10 (-)"),
        ("periapsis_roll10", 622.0, "periapsis_roll10 (km)"),
        ("mean_motion_roll20", 14.45, "mean_motion_roll20 (rev/day)"),
        ("bstar_roll20", 0.00045, "bstar_roll20 (1/earth-radii)"),
        ("eccentricity_roll20", 0.0012, "eccentricity_roll20 (-)"),
        ("periapsis_roll20", 625.0, "periapsis_roll20 (km)"),
    ],
    "Drag Volatility & Lifecycle Clock": [
        ("bstar_std5", 0.00010, "bstar_std5 (1/earth-radii)"),
        ("bstar_std10", 0.00012, "bstar_std10 (1/earth-radii)"),
        ("bstar_std20", 0.00015, "bstar_std20 (1/earth-radii)"),
        ("lifetime_fraction", 0.50, "lifetime_fraction (0 to 1)"),
        ("days_since_first_epoch", 365.0, "days_since_first_epoch (days)"),
    ],
}

ORDERED_INPUT_NAMES = [
    name for group in FEATURE_GROUPS.values() for name, _, _ in group
]

PRESETS = {
    "Mid-Life LEO (~620 km)": {
        name: default for group in FEATURE_GROUPS.values() for name, default, _ in group
    },
    "Terminal Re-entry (<30 days, ~220 km)": {
        "MEAN_MOTION": 16.18,
        "ECCENTRICITY": 0.0008,
        "INCLINATION": 53.0,
        "BSTAR": 0.0025,
        "MEAN_MOTION_DOT": 0.015,
        "MEAN_MOTION_DDOT": 0.0001,
        "SEMIMAJOR_AXIS": 6600.0,
        "PERIOD": 89.0,
        "APOAPSIS": 230.0,
        "PERIAPSIS": 215.0,
        "mean_motion_rate": 0.03,
        "bstar_rate": 0.0002,
        "eccentricity_rate": -0.00005,
        "periapsis_rate": -4.5,
        "mean_motion_roll3": 16.14,
        "bstar_roll3": 0.0023,
        "eccentricity_roll3": 0.0009,
        "periapsis_roll3": 222.0,
        "mean_motion_roll5": 16.10,
        "bstar_roll5": 0.0021,
        "eccentricity_roll5": 0.0010,
        "periapsis_roll5": 228.0,
        "mean_motion_roll10": 16.02,
        "bstar_roll10": 0.0019,
        "eccentricity_roll10": 0.0011,
        "periapsis_roll10": 240.0,
        "mean_motion_roll20": 15.90,
        "bstar_roll20": 0.0016,
        "eccentricity_roll20": 0.0013,
        "periapsis_roll20": 260.0,
        "bstar_std5": 0.0004,
        "bstar_std10": 0.0005,
        "bstar_std20": 0.0006,
        "lifetime_fraction": 0.99,
        "days_since_first_epoch": 1800.0,
    },
    "High-Altitude LEO (~750 km)": {
        "MEAN_MOTION": 14.42,
        "ECCENTRICITY": 0.0015,
        "INCLINATION": 74.0,
        "BSTAR": 0.0003,
        "MEAN_MOTION_DOT": 0.00002,
        "MEAN_MOTION_DDOT": 0.0,
        "SEMIMAJOR_AXIS": 7130.0,
        "PERIOD": 99.8,
        "APOAPSIS": 765.0,
        "PERIAPSIS": 740.0,
        "mean_motion_rate": 1.0e-06,
        "bstar_rate": 0.0,
        "eccentricity_rate": 0.0,
        "periapsis_rate": -0.005,
        "mean_motion_roll3": 14.42,
        "bstar_roll3": 0.0003,
        "eccentricity_roll3": 0.0015,
        "periapsis_roll3": 740.0,
        "mean_motion_roll5": 14.42,
        "bstar_roll5": 0.0003,
        "eccentricity_roll5": 0.0015,
        "periapsis_roll5": 740.0,
        "mean_motion_roll10": 14.42,
        "bstar_roll10": 0.0003,
        "eccentricity_roll10": 0.0015,
        "periapsis_roll10": 740.0,
        "mean_motion_roll20": 14.41,
        "bstar_roll20": 0.00029,
        "eccentricity_roll20": 0.0015,
        "periapsis_roll20": 741.0,
        "bstar_std5": 0.00005,
        "bstar_std10": 0.00006,
        "bstar_std20": 0.00007,
        "lifetime_fraction": 0.15,
        "days_since_first_epoch": 120.0,
    },
}


def _horizon_bucket(days: float) -> str:
    if days < 30.0:
        return "<30 days (Terminal Re-entry)"
    if days < 180.0:
        return "30-180 days (Short-term)"
    if days < 365.0:
        return "180-365 days (Medium-term)"
    return ">365 days (Long-term)"


@gpu_decorator
def predict(*values: float):
    row = dict(zip(ORDERED_INPUT_NAMES, values))
    X = pd.DataFrame([[row[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
    raw_log_pred = float(model.predict(X)[0])
    days_pred = float(max(np.expm1(raw_log_pred), 0.0))
    bucket = _horizon_bucket(days_pred)
    years_pred = days_pred / 365.25

    summary = (
        f"### Predicted Remaining Lifetime: **{days_pred:,.2f} days** (~{years_pred:.2f} years)\n"
        f"- **Horizon Regime:** `{bucket}`\n"
        f"- **Raw `log1p` Output:** `{raw_log_pred:.6f}`"
    )
    return summary, round(days_pred, 4), bucket


@gpu_decorator
def predict_batch(rows_payload: list[dict] | dict | str):
    """
    Batch inference endpoint for trajectory verification and multi-epoch telemetry.
    Accepts a JSON string or list of feature dicts matching FEATURE_COLS.
    Returns a list of predicted days_to_decay floats.
    """
    import json

    if isinstance(rows_payload, str):
        rows_payload = json.loads(rows_payload)
    if isinstance(rows_payload, dict) and "rows" in rows_payload:
        rows_payload = rows_payload["rows"]
    if not rows_payload:
        return []

    X = pd.DataFrame([[float(r[col]) for col in FEATURE_COLS] for r in rows_payload], columns=FEATURE_COLS)
    raw_log_preds = model.predict(X)
    days_preds = np.maximum(np.expm1(raw_log_preds), 0.0)
    return [round(float(d), 4) for d in days_preds]


def apply_preset(preset_name: str):
    preset = PRESETS[preset_name]
    return [preset[name] for name in ORDERED_INPUT_NAMES]


with gr.Blocks(title="Orbital Decay Prediction (Variant D)") as demo:
    gr.Markdown(
        "# Satellite Orbital Decay & Re-entry Prediction (Variant D)\n"
        "Predicts remaining on-orbit lifetime (`days_to_decay`) from 35 Space-Track orbital, "
        "rate, rolling-window, and lifecycle features using the **Champion Variant D** "
        "`HistGradientBoostingRegressor` (**2.44 days MAE / 15.9% relative error** in the `<30d` terminal regime)."
    )

    with gr.Row():
        preset_dropdown = gr.Dropdown(
            choices=list(PRESETS.keys()),
            value="Mid-Life LEO (~620 km)",
            label="Load Orbital Regime Preset",
            scale=3,
        )
        load_preset_btn = gr.Button("Apply Preset", variant="secondary", scale=1)
        predict_btn = gr.Button("Predict Remaining Lifetime", variant="primary", scale=2)

    with gr.Row():
        output_md = gr.Markdown("### Click **Predict Remaining Lifetime** to run inference.")
    with gr.Row():
        out_days = gr.Number(label="Predicted Days to Decay", interactive=False)
        out_bucket = gr.Textbox(label="Decay Horizon Bucket", interactive=False)

    input_components = []
    for group_title, fields in FEATURE_GROUPS.items():
        with gr.Accordion(group_title, open=(group_title.startswith("Native") or group_title.startswith("Drag"))):
            with gr.Row():
                for name, default, label in fields:
                    comp = gr.Number(value=default, label=label)
                    input_components.append(comp)

    load_preset_btn.click(
        fn=apply_preset,
        inputs=[preset_dropdown],
        outputs=input_components,
    )
    predict_btn.click(
        fn=predict,
        inputs=input_components,
        outputs=[output_md, out_days, out_bucket],
    )

    with gr.Accordion("Batch JSON API (for Dashboard Trajectory Inference)", open=False):
        batch_input = gr.Textbox(value="[]", label="Feature Rows JSON", lines=3)
        batch_btn = gr.Button("Run Batch Prediction")
        batch_output = gr.JSON(label="Predicted Days List")
        batch_btn.click(
            fn=predict_batch,
            inputs=[batch_input],
            outputs=[batch_output],
            api_name="predict_batch",
        )


if __name__ == "__main__":
    demo.launch()
