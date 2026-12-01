"""
api_variant_d.py

Standalone FastAPI wrapper for the Champion Variant D orbital decay model
(`models/hgb_variant_d_combined.joblib`).

Run locally:
  uv run hosting/api_variant_d.py
  # or with uvicorn directly:
  uv run uvicorn hosting.api_variant_d:app --host 0.0.0.0 --port 8000 --reload

Interactive Swagger UI:
  http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

HOSTING_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = HOSTING_DIR / "hgb_variant_d_combined.joblib"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

_model = None


def _get_horizon_bucket(days: float) -> Literal["<30 days", "30-180 days", "180-365 days", ">365 days"]:
    if days < 30.0:
        return "<30 days"
    if days < 180.0:
        return "30-180 days"
    if days < 365.0:
        return "180-365 days"
    return ">365 days"


class OrbitalFeaturesRequest(BaseModel):
    """All 35 input features required by the Champion Variant D model."""

    # --- Native orbital elements (Space-Track GP / OMM) ---
    MEAN_MOTION: float = Field(14.50, description="Instantaneous mean motion (rev/day)")
    ECCENTRICITY: float = Field(0.0010, ge=0.0, lt=1.0, description="Orbital eccentricity (-)")
    INCLINATION: float = Field(53.00, ge=0.0, le=180.0, description="Orbital inclination (deg)")
    BSTAR: float = Field(0.00050, description="SGP4 ballistic drag coefficient (1/earth-radii)")
    MEAN_MOTION_DOT: float = Field(0.00010, description="First derivative of mean motion / 2 (rev/day^2)")
    MEAN_MOTION_DDOT: float = Field(0.0, description="Second derivative of mean motion / 6 (rev/day^3)")
    SEMIMAJOR_AXIS: float = Field(7000.0, gt=0.0, description="Semi-major axis (km)")
    PERIOD: float = Field(95.0, gt=0.0, description="Orbital period (min)")
    APOAPSIS: float = Field(630.0, description="Apogee altitude (km)")
    PERIAPSIS: float = Field(620.0, description="Perigee altitude (km)")

    # --- Dynamic rates of change (per day) ---
    mean_motion_rate: float = Field(1.0e-05, description="Rate of change of mean motion (rev/day^2)")
    bstar_rate: float = Field(0.0, description="Rate of change of BSTAR (1/earth-radii/day)")
    eccentricity_rate: float = Field(0.0, description="Rate of change of eccentricity (1/day)")
    periapsis_rate: float = Field(-0.05, description="Rate of change of periapsis altitude (km/day)")

    # --- Rolling means (5 / 10 / 20 epochs) ---
    mean_motion_roll5: float = Field(14.50, description="5-epoch rolling mean of MEAN_MOTION (rev/day)")
    bstar_roll5: float = Field(0.00050, description="5-epoch rolling mean of BSTAR (1/earth-radii)")
    eccentricity_roll5: float = Field(0.0010, ge=0.0, lt=1.0, description="5-epoch rolling mean of ECCENTRICITY (-)")
    periapsis_roll5: float = Field(620.0, description="5-epoch rolling mean of PERIAPSIS (km)")

    mean_motion_roll10: float = Field(14.48, description="10-epoch rolling mean of MEAN_MOTION (rev/day)")
    bstar_roll10: float = Field(0.00048, description="10-epoch rolling mean of BSTAR (1/earth-radii)")
    eccentricity_roll10: float = Field(0.0011, ge=0.0, lt=1.0, description="10-epoch rolling mean of ECCENTRICITY (-)")
    periapsis_roll10: float = Field(622.0, description="10-epoch rolling mean of PERIAPSIS (km)")

    mean_motion_roll20: float = Field(14.45, description="20-epoch rolling mean of MEAN_MOTION (rev/day)")
    bstar_roll20: float = Field(0.00045, description="20-epoch rolling mean of BSTAR (1/earth-radii)")
    eccentricity_roll20: float = Field(0.0012, ge=0.0, lt=1.0, description="20-epoch rolling mean of ECCENTRICITY (-)")
    periapsis_roll20: float = Field(625.0, description="20-epoch rolling mean of PERIAPSIS (km)")

    # --- Rolling volatility of B* ---
    bstar_std5: float = Field(0.00010, ge=0.0, description="5-epoch rolling std of BSTAR (1/earth-radii)")
    bstar_std10: float = Field(0.00012, ge=0.0, description="10-epoch rolling std of BSTAR (1/earth-radii)")
    bstar_std20: float = Field(0.00015, ge=0.0, description="20-epoch rolling std of BSTAR (1/earth-radii)")

    # --- Trajectory lifecycle index ---
    lifetime_fraction: float = Field(0.50, ge=0.0, le=1.0, description="Normalized position in tracked history (0 to 1)")

    # --- Variant D additions ---
    days_since_first_epoch: float = Field(365.0, ge=0.0, description="Elapsed days since first tracked TLE epoch")
    mean_motion_roll3: float = Field(14.49, description="3-epoch rolling mean of MEAN_MOTION (rev/day)")
    bstar_roll3: float = Field(0.00049, description="3-epoch rolling mean of BSTAR (1/earth-radii)")
    periapsis_roll3: float = Field(621.0, description="3-epoch rolling mean of PERIAPSIS (km)")
    eccentricity_roll3: float = Field(0.00105, ge=0.0, lt=1.0, description="3-epoch rolling mean of ECCENTRICITY (-)")


class PredictionResponse(BaseModel):
    predicted_days_to_decay: float
    predicted_horizon_bucket: str
    raw_log1p_prediction: float
    model: str = "hgb_variant_d_combined"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    _model = joblib.load(MODEL_PATH)
    yield
    _model = None


app = FastAPI(
    title="Satellite Orbital Decay Prediction API (Variant D)",
    description="Standalone FastAPI inference wrapper for `models/hgb_variant_d_combined.joblib`.",
    version="1.0.0",
    lifespan=lifespan,
)


def _require_model():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return _model


@app.get("/health")
def health():
    model = _require_model()
    return {
        "status": "ok",
        "model_path": str(MODEL_PATH),
        "model_type": type(model).__name__,
        "num_features": len(model.feature_names_in_),
    }


@app.get("/schema")
def schema():
    model = _require_model()
    return {
        "required_features": list(model.feature_names_in_),
        "example_payload": OrbitalFeaturesRequest().model_dump(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: OrbitalFeaturesRequest):
    model = _require_model()
    feature_cols = list(model.feature_names_in_)
    row = payload.model_dump()
    X = pd.DataFrame([[row[col] for col in feature_cols]], columns=feature_cols)

    raw_log_pred = float(model.predict(X)[0])
    days_pred = float(max(np.expm1(raw_log_pred), 0.0))

    return PredictionResponse(
        predicted_days_to_decay=round(days_pred, 4),
        predicted_horizon_bucket=_get_horizon_bucket(days_pred),
        raw_log1p_prediction=round(raw_log_pred, 6),
    )


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(payloads: list[OrbitalFeaturesRequest]):
    if not payloads:
        return []
    model = _require_model()
    feature_cols = list(model.feature_names_in_)
    rows = [p.model_dump() for p in payloads]
    X = pd.DataFrame(rows, columns=feature_cols)

    raw_log_preds = model.predict(X)
    days_preds = np.maximum(np.expm1(raw_log_preds), 0.0)

    return [
        PredictionResponse(
            predicted_days_to_decay=round(float(d), 4),
            predicted_horizon_bucket=_get_horizon_bucket(float(d)),
            raw_log1p_prediction=round(float(r), 6),
        )
        for r, d in zip(raw_log_preds, days_preds)
    ]


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
