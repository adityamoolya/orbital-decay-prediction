"""
data_helpers.py

Loads held-out test satellite telemetry for replay mode (from bundled sample
parquet or the full modeling dataset if present locally), provides manual
snapshot presets, and formats epoch timestamps cleanly.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

STREAMLIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = STREAMLIT_DIR.parent
BUNDLED_JSON_GZ_PATH = STREAMLIT_DIR / "sample_test_satellites.json.gz"
BUNDLED_SAMPLE_PATH = STREAMLIT_DIR / "sample_test_satellites.parquet"
FULL_FEATURES_PATH = REPO_ROOT / "data" / "modeling" / "features.parquet"
TEST_SATS_CSV = REPO_ROOT / "data" / "splits" / "test_satellites.csv"

DIFF_COLS = ["mean_motion_rate", "bstar_rate", "eccentricity_rate", "periapsis_rate"]

# Curated orbital snapshots for Manual Telemetry mode (matching hosting/app.py defaults)
MANUAL_SNAPSHOTS: dict[str, dict[str, float]] = {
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
    "Active Decay (~420 km)": {
        "MEAN_MOTION": 15.48,
        "ECCENTRICITY": 0.0011,
        "INCLINATION": 51.6,
        "BSTAR": 0.0009,
        "MEAN_MOTION_DOT": 0.0012,
        "MEAN_MOTION_DDOT": 0.00001,
        "SEMIMAJOR_AXIS": 6798.0,
        "PERIOD": 93.0,
        "APOAPSIS": 430.0,
        "PERIAPSIS": 415.0,
        "mean_motion_rate": 0.0025,
        "bstar_rate": 0.00003,
        "eccentricity_rate": -0.00001,
        "periapsis_rate": -0.65,
        "mean_motion_roll3": 15.47,
        "bstar_roll3": 0.00088,
        "eccentricity_roll3": 0.0011,
        "periapsis_roll3": 416.5,
        "mean_motion_roll5": 15.46,
        "bstar_roll5": 0.00086,
        "eccentricity_roll5": 0.00112,
        "periapsis_roll5": 418.0,
        "mean_motion_roll10": 15.44,
        "bstar_roll10": 0.00082,
        "eccentricity_roll10": 0.00115,
        "periapsis_roll10": 421.0,
        "mean_motion_roll20": 15.41,
        "bstar_roll20": 0.00078,
        "eccentricity_roll20": 0.0012,
        "periapsis_roll20": 426.0,
        "bstar_std5": 0.00018,
        "bstar_std10": 0.00020,
        "bstar_std20": 0.00022,
        "lifetime_fraction": 0.85,
        "days_since_first_epoch": 920.0,
    },
    "Mid-Life LEO (~620 km)": {
        "MEAN_MOTION": 14.50,
        "ECCENTRICITY": 0.0010,
        "INCLINATION": 53.00,
        "BSTAR": 0.00050,
        "MEAN_MOTION_DOT": 0.00010,
        "MEAN_MOTION_DDOT": 0.0,
        "SEMIMAJOR_AXIS": 7000.0,
        "PERIOD": 95.0,
        "APOAPSIS": 630.0,
        "PERIAPSIS": 620.0,
        "mean_motion_rate": 1.0e-05,
        "bstar_rate": 0.0,
        "eccentricity_rate": 0.0,
        "periapsis_rate": -0.05,
        "mean_motion_roll3": 14.49,
        "bstar_roll3": 0.00049,
        "eccentricity_roll3": 0.00105,
        "periapsis_roll3": 621.0,
        "mean_motion_roll5": 14.50,
        "bstar_roll5": 0.00050,
        "eccentricity_roll5": 0.0010,
        "periapsis_roll5": 620.0,
        "mean_motion_roll10": 14.48,
        "bstar_roll10": 0.00048,
        "eccentricity_roll10": 0.0011,
        "periapsis_roll10": 622.0,
        "mean_motion_roll20": 14.45,
        "bstar_roll20": 0.00045,
        "eccentricity_roll20": 0.0012,
        "periapsis_roll20": 625.0,
        "bstar_std5": 0.00010,
        "bstar_std10": 0.00012,
        "bstar_std20": 0.00015,
        "lifetime_fraction": 0.50,
        "days_since_first_epoch": 365.0,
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


def compute_variant_d_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 5 Variant D engineered columns per satellite."""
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


def build_synthetic_demo_trajectory() -> pd.DataFrame:
    """
    Generate a physically consistent synthetic LEO decay trajectory as a final
    fallback if neither sample_test_satellites.parquet nor features.parquet exists.
    """
    n_pts = 120
    days_elapsed = np.linspace(0.0, 900.0, n_pts)
    days_remaining = 900.0 - days_elapsed
    frac = days_elapsed / 900.0

    perigee = 480.0 - 340.0 * (frac ** 2.4)
    apogee = perigee + 28.0 * (1.0 - 0.65 * frac)
    semimajor = 6371.0 + 0.5 * (perigee + apogee)
    mean_motion = 14.95 + 1.35 * (frac ** 2.6)
    period = 1440.0 / mean_motion
    ecc = np.clip((apogee - perigee) / (2.0 * semimajor), 0.0002, 0.02)
    bstar = 0.00025 + 0.0024 * (frac ** 3.2)

    base_dt = pd.Timestamp("2022-06-01T00:00:00Z")
    epochs = [base_dt + pd.Timedelta(days=float(d)) for d in days_elapsed]

    df = pd.DataFrame(
        {
            "NORAD_CAT_ID": 99001,
            "OBJECT_NAME": "DEMO-LEO-REENTRY",
            "OBJECT_TYPE": "PAYLOAD",
            "EPOCH": epochs,
            "MEAN_MOTION": mean_motion,
            "ECCENTRICITY": ecc,
            "INCLINATION": 53.2,
            "BSTAR": bstar,
            "MEAN_MOTION_DOT": np.gradient(mean_motion, days_elapsed),
            "MEAN_MOTION_DDOT": 0.0,
            "SEMIMAJOR_AXIS": semimajor,
            "PERIOD": period,
            "APOAPSIS": apogee,
            "PERIAPSIS": perigee,
            "days_to_decay": days_remaining,
            "lifetime_fraction": frac,
        }
    )

    dt_days = np.maximum(np.diff(days_elapsed, prepend=days_elapsed[0] - 1.0), 1e-3)
    df["mean_motion_rate"] = np.diff(mean_motion, prepend=mean_motion[0]) / dt_days
    df["bstar_rate"] = np.diff(bstar, prepend=bstar[0]) / dt_days
    df["eccentricity_rate"] = np.diff(ecc, prepend=ecc[0]) / dt_days
    df["periapsis_rate"] = np.diff(perigee, prepend=perigee[0]) / dt_days

    for w in [5, 10, 20]:
        for param in ["MEAN_MOTION", "BSTAR", "PERIAPSIS", "ECCENTRICITY"]:
            df[f"{param.lower()}_roll{w}"] = df[param].rolling(w, min_periods=1).mean()
        df[f"bstar_std{w}"] = df["BSTAR"].rolling(w, min_periods=2).std().fillna(0.00005)

    df = compute_variant_d_features(df)
    return df.iloc[1:].reset_index(drop=True)


def load_replay_dataset() -> tuple[pd.DataFrame, str]:
    """
    Load held-out test satellite trajectories for interactive replay.
    Priority:
      1. Bundled streamlit/sample_test_satellites.json.gz (lightweight, git-trackable)
      2. Bundled streamlit/sample_test_satellites.parquet
      3. Full repo data/modeling/features.parquet filtered to test_satellites.csv
      4. Built-in synthetic LEO decay trajectory
    """
    if BUNDLED_JSON_GZ_PATH.exists():
        df = pd.read_json(BUNDLED_JSON_GZ_PATH, compression="gzip")
        df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
        return df, "Held-Out Test Satellite Sample"

    if BUNDLED_SAMPLE_PATH.exists():
        df = pd.read_parquet(BUNDLED_SAMPLE_PATH)
        df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
        return df, "Held-Out Test Satellite Sample"

    if FULL_FEATURES_PATH.exists() and TEST_SATS_CSV.exists():
        test_ids = pd.read_csv(TEST_SATS_CSV)["NORAD_CAT_ID"].head(8).tolist()
        df = pd.read_parquet(FULL_FEATURES_PATH)
        df = df[df["NORAD_CAT_ID"].isin(test_ids)].copy()
        df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
        df = df.sort_values(["NORAD_CAT_ID", "EPOCH"]).reset_index(drop=True)
        df = compute_variant_d_features(df)
        df = df.dropna(subset=DIFF_COLS).reset_index(drop=True)
        return df, "Local Held-Out Test Dataset"

    return build_synthetic_demo_trajectory(), "Synthetic LEO Demo Trajectory"


def format_utc(ts: pd.Timestamp | datetime) -> str:
    """Format a timestamp consistently in UTC."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%d %H:%M UTC")
