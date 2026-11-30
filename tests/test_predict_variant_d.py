"""
test_predict_variant_d.py

Demonstrates how to load and run inference with the Champion Variant D model
(`models/hgb_variant_d_combined.joblib`), prints all 35 required input features,
and evaluates sample predictions on a held-out test satellite.

Run via:
  uv run tests/test_predict_variant_d.py
  uv run tests/test_predict_variant_d.py --norad-id 37518
"""

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "hgb_variant_d_combined.joblib"
FEATURES_PATH = BASE_DIR / "data" / "modeling" / "features.parquet"
TEST_SATS_PATH = BASE_DIR / "data" / "splits" / "test_satellites.csv"

DIFF_COLS = ["mean_motion_rate", "bstar_rate", "eccentricity_rate", "periapsis_rate"]


def add_variant_d_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 5 extra features introduced in Variant D (elapsed days + 3-epoch rolling means)."""
    out = df.copy()
    epoch_dt = pd.to_datetime(out["EPOCH"], utc=True)
    out["days_since_first_epoch"] = (
        epoch_dt - epoch_dt.groupby(out["NORAD_CAT_ID"]).transform("min")
    ).dt.total_seconds() / 86400.0

    for param in ["MEAN_MOTION", "BSTAR", "PERIAPSIS", "ECCENTRICITY"]:
        out[f"{param.lower()}_roll3"] = out.groupby("NORAD_CAT_ID")[param].transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )
    return out


def predict_days_to_decay(model, X: pd.DataFrame) -> np.ndarray:
    """
    Run Variant D inference and inverse-transform from log1p space back to days.
    """
    log_preds = model.predict(X)
    return np.maximum(np.expm1(log_preds), 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with Variant D model.")
    parser.add_argument(
        "--norad-id",
        type=int,
        default=None,
        help="Optional NORAD_CAT_ID from the test set (defaults to first test satellite).",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    # 1. Load model
    model = joblib.load(MODEL_PATH)
    required_features = list(model.feature_names_in_)

    print("=" * 72)
    print("VARIANT D MODEL LOADED SUCCESSFULLY")
    print("=" * 72)
    print(f"Model type        : {type(model).__name__}")
    print(f"Required features : {len(required_features)}")
    for idx, col in enumerate(required_features, start=1):
        print(f"  {idx:2d}. {col}")

    # 2. Load test data if available and run real predictions
    if not FEATURES_PATH.exists():
        print(f"\n[Info] {FEATURES_PATH} not found; skipping dataset inference check.")
        return

    df = pd.read_parquet(FEATURES_PATH)
    test_sats = pd.read_csv(TEST_SATS_PATH)["NORAD_CAT_ID"].tolist()
    norad_id = args.norad_id if args.norad_id is not None else test_sats[0]

    sat_df = df[df["NORAD_CAT_ID"] == norad_id].sort_values("EPOCH").copy()
    if sat_df.empty:
        raise ValueError(f"NORAD_CAT_ID {norad_id} not found in {FEATURES_PATH}")

    sat_df = add_variant_d_features(sat_df)
    sat_df = sat_df.dropna(subset=DIFF_COLS).copy()

    X = sat_df[required_features]
    sat_df["predicted_days_to_decay"] = predict_days_to_decay(model, X)
    sat_df["abs_error_days"] = (
        sat_df["days_to_decay"] - sat_df["predicted_days_to_decay"]
    ).abs()

    mae = sat_df["abs_error_days"].mean()
    print("\n" + "=" * 72)
    print(f"SAMPLE PREDICTIONS FOR NORAD_CAT_ID {norad_id} ({len(sat_df):,} epochs)")
    print("=" * 72)
    print(
        sat_df[["EPOCH", "days_to_decay", "predicted_days_to_decay", "abs_error_days"]]
        .tail(10)
        .to_string(index=False)
    )
    print(f"\nSatellite MAE: {mae:.2f} days")


if __name__ == "__main__":
    main()
