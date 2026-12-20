"""
hf_client.py

Hugging Face Space inference client for the Variant D Satellite Orbital Decay model.
All inference runs exclusively through the deployed Hugging Face Gradio Space API
(`adityamoolya/orbital-decay-prediction`). No local joblib model is loaded.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_HF_SPACE_ID = "adityamoolya/orbital-decay-prediction"
HF_SPACE_URL = "https://huggingface.co/spaces/adityamoolya/orbital-decay-prediction"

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


def normalize_space_id(raw_value: str) -> str:
    """Convert a full Hugging Face Space URL or slug into 'owner/space-name'."""
    cleaned = raw_value.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_HF_SPACE_ID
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


def _discover_gradio_endpoints(client: Any) -> dict[str, Any]:
    """Inspect Gradio Space API metadata to locate single & batch predict endpoints."""
    api_info = client.view_api(return_format="dict")
    named = api_info.get("named_endpoints", {})
    unnamed = api_info.get("unnamed_endpoints", {})

    single_kw: dict[str, Any] = {"api_name": "/predict"}
    if "/predict" not in named:
        found = False
        for ep_name, ep_meta in named.items():
            if len(ep_meta.get("parameters", [])) == len(ORDERED_INPUT_NAMES):
                single_kw = {"api_name": ep_name}
                found = True
                break
        if not found:
            for fn_idx, ep_meta in unnamed.items():
                if len(ep_meta.get("parameters", [])) == len(ORDERED_INPUT_NAMES):
                    single_kw = {"fn_index": int(fn_idx)}
                    break

    batch_kw: dict[str, Any] | None = {"api_name": "/predict_batch"} if "/predict_batch" in named else None
    return {"single": single_kw, "batch": batch_kw}


def connect_hf_space(
    space_id: str = DEFAULT_HF_SPACE_ID,
    hf_token: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Initialize a gradio_client.Client and resolve its prediction endpoints."""
    from gradio_client import Client

    slug = normalize_space_id(space_id)
    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    client = Client(slug, token=token)
    endpoints = _discover_gradio_endpoints(client)
    return client, endpoints


def predict_via_hf_space(
    client: Any,
    endpoints: dict[str, Any],
    features: dict[str, float],
) -> dict[str, Any]:
    """Call the deployed Hugging Face Gradio Space API with 35 ordered floats."""
    ordered_args = [float(features[name]) for name in ORDERED_INPUT_NAMES]
    single_kw = endpoints["single"] if "single" in endpoints else endpoints
    result = client.predict(*ordered_args, **single_kw)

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

    days_pred = max(days_pred, 0.0)
    return {
        "predicted_days": round(days_pred, 4),
        "horizon_bucket": bucket,
        "raw_log1p": round(float(np.log1p(days_pred)), 6),
        "source": "Hugging Face Space API",
    }


def predict_batch_via_hf_space(
    client: Any,
    endpoints: dict[str, Any],
    df: pd.DataFrame,
    max_points: int = 10,
) -> pd.DataFrame:
    """
    Evaluate multiple trajectory epochs via the Hugging Face Space API.
    Uses /predict_batch in a single request when available; otherwise samples
    up to `max_points` evenly spaced epochs to respect ZeroGPU quota limits.
    Returns a copy of the evaluated rows with a `predicted_days_to_decay` column.
    """
    if df.empty:
        return df.copy()

    batch_kw = endpoints.get("batch")
    if batch_kw is not None:
        payload = [
            {col: float(row[col]) for col in ORDERED_INPUT_NAMES}
            for _, row in df.iterrows()
        ]
        preds = client.predict(json.dumps(payload), **batch_kw)
        out = df.copy()
        out["predicted_days_to_decay"] = [max(float(p), 0.0) for p in preds]
        return out

    # Sample evenly spaced epochs when /predict_batch is not deployed on the Space
    if len(df) > max_points:
        indices = np.unique(np.linspace(0, len(df) - 1, max_points, dtype=int))
        sub = df.iloc[indices].copy()
    else:
        sub = df.copy()

    preds_list: list[float] = []
    for _, row in sub.iterrows():
        feat = {col: float(row[col]) for col in ORDERED_INPUT_NAMES}
        res = predict_via_hf_space(client, endpoints, feat)
        preds_list.append(float(res["predicted_days"]))

    sub["predicted_days_to_decay"] = preds_list
    return sub
