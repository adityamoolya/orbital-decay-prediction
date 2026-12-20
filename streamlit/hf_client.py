"""
hf_client.py

Inference client for the Variant D Satellite Orbital Decay model.
Supports calling the deployed Hugging Face Gradio Space via gradio_client
as well as loading a local joblib fallback artifact when running offline.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Exact 35-feature input order expected by hosting/app.py
ORDERED_INPUT_NAMES: list[str] = [
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
    "SEMIMAJOR_AXIS",
    "PERIOD",
    "APOAPSIS",
    "PERIAPSIS",
    "mean_motion_rate",
    "bstar_rate",
    "eccentricity_rate",
    "periapsis_rate",
    "mean_motion_roll3",
    "bstar_roll3",
    "eccentricity_roll3",
    "periapsis_roll3",
    "mean_motion_roll5",
    "bstar_roll5",
    "eccentricity_roll5",
    "periapsis_roll5",
    "mean_motion_roll10",
    "bstar_roll10",
    "eccentricity_roll10",
    "periapsis_roll10",
    "mean_motion_roll20",
    "bstar_roll20",
    "eccentricity_roll20",
    "periapsis_roll20",
    "bstar_std5",
    "bstar_std10",
    "bstar_std20",
    "lifetime_fraction",
    "days_since_first_epoch",
]

STREAMLIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = STREAMLIT_DIR.parent
LOCAL_MODEL_CANDIDATES = [
    REPO_ROOT / "hosting" / "hgb_variant_d_combined.joblib",
    REPO_ROOT / "models" / "hgb_variant_d_combined.joblib",
]


def normalize_space_id(raw_value: str) -> str:
    """Convert a full Hugging Face Space URL or slug into 'owner/space-name'."""
    cleaned = raw_value.strip().rstrip("/")
    if not cleaned:
        return ""
    match = re.search(r"huggingface\.co/spaces/([^/]+/[^/?#]+)", cleaned)
    if match:
        return match.group(1)
    return cleaned


def classify_horizon_bucket(days: float) -> str:
    """Map predicted remaining days into standard decay horizon buckets."""
    if days < 30.0:
        return "<30 days (Terminal Re-entry)"
    if days < 180.0:
        return "30-180 days (Short-term)"
    if days < 365.0:
        return "180-365 days (Medium-term)"
    return ">365 days (Long-term)"


def find_local_model_path() -> Path | None:
    """Locate a local Variant D joblib file if present in the repository."""
    for path in LOCAL_MODEL_CANDIDATES:
        if path.exists():
            return path
    return None


def load_local_model(path: Path | None = None):
    """Load the local Variant D HistGradientBoostingRegressor."""
    target = path or find_local_model_path()
    if target is None or not target.exists():
        raise FileNotFoundError(
            "Local Variant D model file not found in hosting/ or models/."
        )
    return joblib.load(target)


def predict_local(model: Any, features: dict[str, float]) -> dict[str, Any]:
    """Run local Variant D inference for a single 35-feature observation."""
    feature_cols = list(model.feature_names_in_)
    row = [[float(features[col]) for col in feature_cols]]
    X = pd.DataFrame(row, columns=feature_cols)
    raw_log = float(model.predict(X)[0])
    days_pred = float(max(np.expm1(raw_log), 0.0))
    return {
        "predicted_days": round(days_pred, 4),
        "horizon_bucket": classify_horizon_bucket(days_pred),
        "raw_log1p": round(raw_log, 6),
        "source": "Local Variant D Model",
    }


def predict_local_batch(model: Any, df: pd.DataFrame) -> np.ndarray:
    """Run vectorized local Variant D inference across a trajectory DataFrame."""
    feature_cols = list(model.feature_names_in_)
    X = df[feature_cols]
    raw_log = model.predict(X)
    return np.maximum(np.expm1(raw_log), 0.0)


def _discover_gradio_endpoint(client: Any) -> dict[str, Any]:
    """Inspect Gradio Space API metadata to locate the predict endpoint."""
    api_info = client.view_api(return_format="dict")
    named = api_info.get("named_endpoints", {})
    unnamed = api_info.get("unnamed_endpoints", {})

    if "/predict" in named:
        return {"api_name": "/predict"}
    for ep_name, ep_meta in named.items():
        if len(ep_meta.get("parameters", [])) == len(ORDERED_INPUT_NAMES):
            return {"api_name": ep_name}
    for fn_idx, ep_meta in unnamed.items():
        if len(ep_meta.get("parameters", [])) == len(ORDERED_INPUT_NAMES):
            return {"fn_index": int(fn_idx)}
    return {"api_name": "/predict"}


def connect_hf_space(space_id: str, hf_token: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Initialize a gradio_client.Client and resolve its prediction endpoint."""
    from gradio_client import Client

    slug = normalize_space_id(space_id)
    if not slug:
        raise ValueError("Hugging Face Space ID cannot be empty.")
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    client = Client(slug, token=token)
    endpoint_kwargs = _discover_gradio_endpoint(client)
    return client, endpoint_kwargs


def predict_via_hf_space(
    client: Any,
    endpoint_kwargs: dict[str, Any],
    features: dict[str, float],
) -> dict[str, Any]:
    """Call the deployed Hugging Face Gradio Space API with 35 ordered floats."""
    ordered_args = [float(features[name]) for name in ORDERED_INPUT_NAMES]
    result = client.predict(*ordered_args, **endpoint_kwargs)

    # hosting/app.py returns: (summary_markdown, days_pred, bucket)
    if isinstance(result, (list, tuple)) and len(result) >= 3:
        days_pred = float(result[1])
        bucket = str(result[2])
    elif isinstance(result, (list, tuple)) and len(result) == 1:
        days_pred = float(result[0])
        bucket = classify_horizon_bucket(days_pred)
    else:
        days_pred = float(result)
        bucket = classify_horizon_bucket(days_pred)

    return {
        "predicted_days": round(max(days_pred, 0.0), 4),
        "horizon_bucket": bucket,
        "raw_log1p": round(float(np.log1p(max(days_pred, 0.0))), 6),
        "source": "Hugging Face Space API",
    }
