"""
predict_variant_d_interactive.py

Interactive inference for the Champion Variant D model
(`models/hgb_variant_d_combined.joblib`).

Prompts for the 35 model features one at a time (press Enter to accept the
suggested default), runs inference, and reports the predicted remaining
orbital lifetime in days.

Run via:
  uv run tests/predict_variant_d_interactive.py
  uv run tests/predict_variant_d_interactive.py --prefill 37518
  uv run tests/predict_variant_d_interactive.py --defaults
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "hgb_variant_d_combined.joblib"
FEATURES_PATH = BASE_DIR / "data" / "modeling" / "features.parquet"

# Reuse the feature engineering + inference helpers from the sibling script so
# there is exactly one implementation of the Variant D transform.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_predict_variant_d import add_variant_d_features, predict_days_to_decay

# Physically sensible LEO defaults, used when the user just presses Enter.
# These are typical mid-life values for a ~500-700 km circular orbit.
DEFAULTS = {
    # --- Native orbital elements (Space-Track GP / OMM) ---
    "MEAN_MOTION": 14.50,          # rev/day
    "ECCENTRICITY": 0.0010,        # -
    "INCLINATION": 53.00,          # deg
    "BSTAR": 0.00050,              # 1/earth-radii
    "MEAN_MOTION_DOT": 0.00010,    # rev/day^2
    "MEAN_MOTION_DDOT": 0.0,       # rev/day^3
    "SEMIMAJOR_AXIS": 7000.0,      # km
    "PERIOD": 95.0,                # min
    "APOAPSIS": 630.0,             # km
    "PERIAPSIS": 620.0,            # km
    # --- Dynamic rates of change (per day) ---
    "mean_motion_rate": 1.0e-05,
    "bstar_rate": 0.0,
    "eccentricity_rate": 0.0,
    "periapsis_rate": -0.05,       # km/day, negative = losing altitude
    # --- Rolling means (5 / 10 / 20 epochs) ---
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
    # --- Rolling volatility of B* ---
    "bstar_std5": 0.00010,
    "bstar_std10": 0.00012,
    "bstar_std20": 0.00015,
    # --- Trajectory lifecycle index ---
    "lifetime_fraction": 0.50,     # 0 = first observation, 1 = last
    # --- Variant D additions ---
    "days_since_first_epoch": 365.0,
    "mean_motion_roll3": 14.49,
    "bstar_roll3": 0.00049,
    "periapsis_roll3": 621.0,
    "eccentricity_roll3": 0.00105,
}

UNITS = {
    "MEAN_MOTION": "rev/day",
    "ECCENTRICITY": "-",
    "INCLINATION": "deg",
    "BSTAR": "1/earth-radii",
    "MEAN_MOTION_DOT": "rev/day^2",
    "MEAN_MOTION_DDOT": "rev/day^3",
    "SEMIMAJOR_AXIS": "km",
    "PERIOD": "min",
    "APOAPSIS": "km",
    "PERIAPSIS": "km",
    "mean_motion_rate": "rev/day^2",
    "bstar_rate": "1/earth-radii/day",
    "eccentricity_rate": "1/day",
    "periapsis_rate": "km/day",
    "bstar_std5": "1/earth-radii",
    "bstar_std10": "1/earth-radii",
    "bstar_std20": "1/earth-radii",
    "lifetime_fraction": "0-1",
    "days_since_first_epoch": "days",
}

# Prompt grouping, purely for readability. Order inside a group does not matter:
# the final feature matrix is re-ordered to match `model.feature_names_in_`.
GROUPS = [
    ("Native orbital elements (Space-Track GP / OMM)", [
        "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "BSTAR",
        "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT", "SEMIMAJOR_AXIS",
        "PERIOD", "APOAPSIS", "PERIAPSIS",
    ]),
    ("Dynamic rates of change (per day)", [
        "mean_motion_rate", "bstar_rate", "eccentricity_rate", "periapsis_rate",
    ]),
    ("Rolling means - 5 / 10 / 20 epochs", [
        "mean_motion_roll5", "bstar_roll5", "eccentricity_roll5", "periapsis_roll5",
        "mean_motion_roll10", "bstar_roll10", "eccentricity_roll10", "periapsis_roll10",
        "mean_motion_roll20", "bstar_roll20", "eccentricity_roll20", "periapsis_roll20",
    ]),
    ("Rolling volatility of B*", [
        "bstar_std5", "bstar_std10", "bstar_std20",
    ]),
    ("Trajectory lifecycle", [
        "lifetime_fraction",
    ]),
    ("Variant D additions (elapsed clock + 3-epoch rolling)", [
        "days_since_first_epoch",
        "mean_motion_roll3", "bstar_roll3", "periapsis_roll3", "eccentricity_roll3",
    ]),
]

def prompt_float(col: str, default: float) -> float:
    """Ask for one feature value. Blank input keeps the default."""
    unit = UNITS.get(col, "-")
    while True:
        try:
            raw = input(f"  {col:<24s} [{default:.6g} {unit}] : ").strip()
        except EOFError:
            print()
            return default
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print(f"    -> '{raw}' is not a number, try again (or press Enter).")


def prefill_from_dataset(norad_id: int) -> dict:
    """Pull the most recent real observation for a satellite as the defaults."""
    df = pd.read_parquet(FEATURES_PATH)
    sat = df[df["NORAD_CAT_ID"] == norad_id].sort_values("EPOCH").copy()
    if sat.empty:
        raise ValueError(f"NORAD_CAT_ID {norad_id} not found in {FEATURES_PATH}")
    sat = add_variant_d_features(sat)
    return sat.iloc[-1].to_dict()


def collect_features(required: list, defaults: dict, interactive: bool) -> dict:
    """Prompt (or not) for every required feature, in grouped display order."""
    values = {}
    for title, cols in GROUPS:
        cols = [c for c in cols if c in required]
        if not cols:
            continue
        print(f"\n{title}")
        print("-" * 78)
        for col in cols:
            values[col] = prompt_float(col, defaults[col]) if interactive else defaults[col]

    missing = [c for c in required if c not in values]
    if missing:
        raise KeyError(f"Features not covered by GROUPS/DEFAULTS: {missing}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive inference with the Variant D decay model."
    )
    parser.add_argument(
        "--prefill", type=int, default=None, metavar="NORAD_ID",
        help="Seed the prompts with the latest real observation of this satellite.",
    )
    parser.add_argument(
        "--defaults", action="store_true",
        help="Skip all prompts and predict straight from the built-in defaults.",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    required = list(model.feature_names_in_)

    print("=" * 78)
    print("VARIANT D - INTERACTIVE DECAY PREDICTION")
    print("=" * 78)
    print(f"Model  : {MODEL_PATH.relative_to(BASE_DIR)} ({type(model).__name__})")
    print(f"Inputs : {len(required)} features")
    print("Target : log1p(days_to_decay) -> expm1(prediction)")

    defaults = dict(DEFAULTS)
    if args.prefill is not None:
        defaults.update(prefill_from_dataset(args.prefill))
        print(f"Seeded : latest observation of NORAD {args.prefill}")

    values = collect_features(required, defaults, interactive=not args.defaults)

    # Re-order to the exact training schema before inference.
    X = pd.DataFrame([values])[required]
    days = float(predict_days_to_decay(model, X)[0])

    print("\n" + "=" * 78)
    print("PREDICTION")
    print("=" * 78)
    print(f"  Remaining orbital lifetime : {days:,.2f} days  ({days / 365.25:,.2f} years)")
    print(f"  Estimated decay date       : {(datetime.now() + timedelta(days=days)):%Y-%m-%d}")
    print("\n  Reference accuracy (39 held-out test satellites):")
    print("    < 30 days to decay : 2.44 d MAE  (15.9% relative error)")
    print("    overall            : 231.32 d MAE")


if __name__ == "__main__":
    main()