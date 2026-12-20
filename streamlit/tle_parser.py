"""
tle_parser.py

Parses standard 2-line / 3-line NORAD TLEs and CelesTrak GP CSV rows pasted one
after another, derives WGS72 SGP4 orbital geometry (SEMIMAJOR_AXIS, PERIOD,
APOAPSIS, PERIAPSIS), and engineers the full 35-feature Variant D telemetry table.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
import math
import re
from typing import Any

import numpy as np
import pandas as pd

# SGP4 / Space-Track WGS72 gravitational & planetary constants
MU_WGS72 = 398600.8
R_E_WGS72 = 6378.135
SECONDS_PER_DAY = 86400.0

MIN_EPOCHS_REQUIRED = 2
RECOMMENDED_EPOCHS = 20

# Real held-out test satellite placeholder: NORAD 45062 (STARLINK-1171)
# 20 chronological TLEs from its final ~6 days before actual decay on 2026-10-07.
REAL_PLACEHOLDER_META = {
    "norad_id": 45062,
    "object_name": "STARLINK-1171",
    "prior_days_tracked": 2426.77,
    "lifetime_fraction": 0.99,
    "actual_decay_utc": "2026-10-07",
    "description": (
        "20 real chronological Space-Track TLEs for NORAD 45062 (STARLINK-1171) "
        "recorded Sep 30 - Oct 6, 2026 (~0.44 days before actual atmospheric re-entry)."
    ),
}

REAL_TLE_PLACEHOLDER = """STARLINK-1171
1 45062U 20006U   26273.51819299  .00767678  36081-3  59485-3 0  9995
2 45062  53.0246 303.4107 0002654  56.3848 303.7440 16.14312930369344
STARLINK-1171
1 45062U 20006U   26273.64201337  .00845496  44689-3  65030-3 0  9998
2 45062  53.0252 302.7543 0002295  59.8101 300.3162 16.14437754369366
STARLINK-1171
1 45062U 20006U   26274.19902256  .00720453  32014-3  52438-3 0  9999
2 45062  53.0240 299.8141 0002577  61.0378 299.0916 16.15190220369453
STARLINK-1171
1 45062U 20006U   26274.57020812  .00734019  33683-3  51400-3 0  9994
2 45062  53.0236 297.8515 0002604  61.6755 298.4543 16.15732274369514
STARLINK-1171
1 45062U 20006U   26275.31218758  .00861052  49040-3  55398-3 0  9997
2 45062  53.0232 293.9232 0002533  66.6886 293.4417 16.16929171369637
STARLINK-1171
1 45062U 20006U   26275.55938882  .00830408  45626-3  51827-3 0  9990
2 45062  53.0229 292.6127 0002537  67.9736 292.1570 16.17334673369672
STARLINK-1171
1 45062U 20006U   26276.05359757  .00910087  57184-3  53337-3 0  9996
2 45062  53.0224 289.9909 0002433  73.0991 287.0312 16.18205694369757
STARLINK-1171
1 45062U 20006U   26276.48579862  .01045381  80597-3  57611-3 0  9994
2 45062  53.0221 287.6951 0002324  78.7414 281.3885 16.19076158369829
STARLINK-1171
1 45062U 20006U   26277.04112670  .01143198  11829-4  56366-3 0  9991
2 45062  53.0215 284.7411 0001970  83.9935 276.1328 16.20304855369917
STARLINK-1171
1 45062U 20006U   26277.41109852  .01249225  11853-4  57311-3 0  9996
2 45062  53.0212 282.7695 0001897  92.9066 267.2189 16.21217264369979
STARLINK-1171
1 45062U 20006U   26277.59599836  .01419764  11867-4  62278-3 0  9990
2 45062  53.0209 281.7831 0001759  95.4764 264.6476 16.21775767370009
STARLINK-1171
1 45062U 20006U   26278.02714811  .01963054  11910-4  75267-3 0  9998
2 45062  53.0202 279.4796 0001443 106.1594 253.9604 16.23420643370070
STARLINK-1171
1 45062U 20006U   26278.45784850  .02130133  11957-4  70391-3 0  9994
2 45062  53.0196 277.1730 0000956 115.8067 244.3072 16.25187085370148
STARLINK-1171
1 45062U 20006U   26278.51933956  .02061937  11962-4  66849-3 0  9998
2 45062  53.0195 276.8432 0000907 121.1945 238.9184 16.25410287370150
STARLINK-1171
1 45062U 20006U   26279.01073389  .03977478  12065-4  93680-3 0  9994
2 45062  53.0173 274.2012 0001019 288.1563  71.9367 16.28979970370236
STARLINK-1171
1 45062U 20006U   26279.13340267  .04238449  12078-4  91041-3 0  9991
2 45062  53.0167 273.5408 0001106 227.4541 132.6408 16.29962311370254
STARLINK-1171
1 45062U 20006U   26279.25599439  .04363321  12108-4  84436-3 0  9993
2 45062  53.0170 272.8769 0001569 241.6439 118.4445 16.31048325370275
STARLINK-1171
1 45062U 20006U   26279.43971464  .03460644  12150-4  57151-3 0  9991
2 45062  53.0157 271.8845 0003309 243.6999 116.3704 16.32637660370307
STARLINK-1171
1 45062U 20006U   26279.50090959  .05023539  12161-4  75897-3 0  9999
2 45062  53.0168 271.5473 0002652 224.5713 135.5118 16.33515548370319
STARLINK-1171
1 45062U 20006U   26279.56208021  .05796808  12199-4  81843-3 0  9991
2 45062  53.0124 271.2223 0002113 262.5963  97.4841 16.34172533370326"""

SAMPLE_CELESTRAK_CSV = """OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT
CALSPHERE 1,1964-063C,2026-12-19T02:05:37.694112,13.76800502,.0027889,90.2243,76.5000,92.4000,120.0000,0,U,900,999,9686,.31989E-3,.325E-5,0
CALSPHERE 1,1964-063C,2026-12-20T02:05:37.694112,13.76800827,.0027888,90.2243,76.1040,92.5211,339.4254,0,U,900,999,9700,.31989E-3,.325E-5,0"""

DEFAULT_CSV_HEADER = [
    "OBJECT_NAME",
    "OBJECT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "NORAD_CAT_ID",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
]


def _parse_tle_decimal_exp(token: str) -> float:
    """Parse implied-decimal TLE scientific field like ' 51400-3' or '-12345-4'."""
    s = token.strip()
    if not s:
        return 0.0
    sign = -1.0 if s[0] == "-" else 1.0
    if s[0] in ("+", "-"):
        s = s[1:]
    match = re.match(r"^(\d+)([+-]\d+)$", s)
    if not match:
        return float(token)
    mantissa_str, exp_str = match.groups()
    mantissa = float(f"0.{mantissa_str}")
    exponent = int(exp_str)
    return sign * mantissa * (10.0 ** exponent)


def _parse_tle_epoch(epoch_token: str) -> pd.Timestamp:
    """Parse TLE epoch YYDDD.DDDDDDDD into UTC Timestamp."""
    raw = epoch_token.strip()
    yy = int(raw[:2])
    year = 1900 + yy if yy >= 57 else 2000 + yy
    doy = float(raw[2:])
    dt = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1.0)
    return pd.Timestamp(dt)


def derive_orbital_geometry(mean_motion: float, eccentricity: float) -> tuple[float, float, float, float]:
    """
    Compute (SEMIMAJOR_AXIS km, PERIOD min, APOAPSIS km, PERIAPSIS km) from
    MEAN_MOTION (rev/day) and ECCENTRICITY using WGS72 constants.
    """
    n_rad_s = float(mean_motion) * 2.0 * math.pi / SECONDS_PER_DAY
    semimajor = (MU_WGS72 / (n_rad_s ** 2)) ** (1.0 / 3.0)
    period = 1440.0 / float(mean_motion)
    apoapsis = semimajor * (1.0 + float(eccentricity)) - R_E_WGS72
    periapsis = semimajor * (1.0 - float(eccentricity)) - R_E_WGS72
    return semimajor, period, apoapsis, periapsis


def _parse_tle_pair(line1: str, line2: str, object_name: str | None = None) -> dict[str, Any]:
    """Parse one TLE Line 1 + Line 2 pair into canonical GP fields."""
    if len(line1) < 63 or len(line2) < 63:
        raise ValueError("TLE lines must be at least 63 characters long.")

    norad_1 = int(line1[2:7].strip())
    norad_2 = int(line2[2:7].strip())
    if norad_1 != norad_2:
        raise ValueError(f"Mismatched NORAD IDs between Line 1 ({norad_1}) and Line 2 ({norad_2}).")

    epoch = _parse_tle_epoch(line1[18:32])
    mm_dot = float(line1[33:43].strip())
    mm_ddot = _parse_tle_decimal_exp(line1[44:52])
    bstar = _parse_tle_decimal_exp(line1[53:61])

    inclination = float(line2[8:16].strip())
    ecc_str = line2[26:33].strip()
    eccentricity = float(f"0.{ecc_str}")
    mean_motion = float(line2[52:63].strip())

    sma, period, apo, per = derive_orbital_geometry(mean_motion, eccentricity)

    clean_name = (object_name or f"NORAD {norad_1}").strip()
    if clean_name.startswith("0 "):
        clean_name = clean_name[2:].strip()

    return {
        "NORAD_CAT_ID": norad_1,
        "OBJECT_NAME": clean_name or f"NORAD {norad_1}",
        "EPOCH": epoch,
        "MEAN_MOTION": mean_motion,
        "ECCENTRICITY": eccentricity,
        "INCLINATION": inclination,
        "BSTAR": bstar,
        "MEAN_MOTION_DOT": mm_dot,
        "MEAN_MOTION_DDOT": mm_ddot,
        "SEMIMAJOR_AXIS": sma,
        "PERIOD": period,
        "APOAPSIS": apo,
        "PERIAPSIS": per,
    }


def _row_dict_to_record(row: dict[str, str]) -> dict[str, Any]:
    """Normalize a CelesTrak GP CSV row dictionary into canonical GP fields."""
    norm = {k.strip().upper(): (v.strip() if v is not None else "") for k, v in row.items() if k}
    epoch = pd.to_datetime(norm["EPOCH"], utc=True)
    mean_motion = float(norm["MEAN_MOTION"])
    eccentricity = float(norm["ECCENTRICITY"])
    inclination = float(norm["INCLINATION"])
    bstar = float(norm["BSTAR"])
    mm_dot = float(norm.get("MEAN_MOTION_DOT") or 0.0)
    mm_ddot = float(norm.get("MEAN_MOTION_DDOT") or 0.0)
    norad_id = int(float(norm.get("NORAD_CAT_ID") or 0))
    name = norm.get("OBJECT_NAME") or (f"NORAD {norad_id}" if norad_id else "CUSTOM TARGET")

    if all(norm.get(k) for k in ("SEMIMAJOR_AXIS", "PERIOD", "APOAPSIS", "PERIAPSIS")):
        sma = float(norm["SEMIMAJOR_AXIS"])
        period = float(norm["PERIOD"])
        apo = float(norm["APOAPSIS"])
        per = float(norm["PERIAPSIS"])
    else:
        sma, period, apo, per = derive_orbital_geometry(mean_motion, eccentricity)

    return {
        "NORAD_CAT_ID": norad_id,
        "OBJECT_NAME": name,
        "EPOCH": epoch,
        "MEAN_MOTION": mean_motion,
        "ECCENTRICITY": eccentricity,
        "INCLINATION": inclination,
        "BSTAR": bstar,
        "MEAN_MOTION_DOT": mm_dot,
        "MEAN_MOTION_DDOT": mm_ddot,
        "SEMIMAJOR_AXIS": sma,
        "PERIOD": period,
        "APOAPSIS": apo,
        "PERIAPSIS": per,
    }


def _is_tle_line1(line: str) -> bool:
    return bool(re.match(r"^1\s+\d{5}[A-Z ]", line))


def _is_tle_line2(line: str) -> bool:
    return bool(re.match(r"^2\s+\d{5}\s+", line))


def parse_telemetry_text(raw_text: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Parse pasted NORAD 2-line / 3-line TLE blocks and/or CelesTrak GP CSV lines.
    Returns (chronological_df, warnings_list).
    """
    records: list[dict[str, Any]] = []
    warnings: list[str] = []

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return pd.DataFrame(), warnings

    csv_lines: list[str] = []
    csv_header: list[str] | None = None
    i = 0
    pending_name: str | None = None

    while i < len(lines):
        ln = lines[i]
        if _is_tle_line1(ln):
            if i + 1 < len(lines) and _is_tle_line2(lines[i + 1]):
                try:
                    records.append(_parse_tle_pair(ln, lines[i + 1], object_name=pending_name))
                except Exception as exc:
                    warnings.append(f"Skipped malformed TLE at line {i + 1}: {exc}")
                pending_name = None
                i += 2
                continue
            warnings.append(f"TLE Line 1 without matching Line 2 at line {i + 1}.")
            pending_name = None
            i += 1
            continue

        if _is_tle_line2(ln):
            warnings.append(f"Orphan TLE Line 2 without preceding Line 1 at line {i + 1}.")
            pending_name = None
            i += 1
            continue

        if "," in ln:
            parsed_row = next(csv.reader([ln]))
            upper_tokens = [t.strip().upper() for t in parsed_row]
            if "EPOCH" in upper_tokens and "MEAN_MOTION" in upper_tokens:
                csv_header = [t.strip() for t in parsed_row]
            else:
                csv_lines.append(ln)
            pending_name = None
            i += 1
            continue

        # Otherwise treat as optional Line 0 satellite name before next Line 1
        pending_name = ln
        i += 1

    if csv_lines:
        header = csv_header or DEFAULT_CSV_HEADER
        for idx, csv_ln in enumerate(csv_lines, start=1):
            try:
                vals = next(csv.reader([csv_ln]))
                if len(vals) < 10:
                    raise ValueError(f"Expected >= 10 CSV columns, got {len(vals)}.")
                if len(vals) == len(header):
                    row_dict = dict(zip(header, vals))
                elif len(vals) == len(DEFAULT_CSV_HEADER):
                    row_dict = dict(zip(DEFAULT_CSV_HEADER, vals))
                else:
                    raise ValueError(
                        f"Column count ({len(vals)}) does not match CSV header ({len(header)})."
                    )
                records.append(_row_dict_to_record(row_dict))
            except Exception as exc:
                warnings.append(f"Skipped malformed CSV row #{idx}: {exc}")

    if not records:
        return pd.DataFrame(), warnings

    df = pd.DataFrame(records)
    df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
    df = df.sort_values("EPOCH").drop_duplicates(subset=["EPOCH"], keep="last").reset_index(drop=True)
    return df, warnings


def build_variant_d_trajectory(
    parsed_df: pd.DataFrame,
    prior_days_tracked: float = 0.0,
    lifetime_fraction_end: float = 0.50,
) -> pd.DataFrame:
    """
    Compute all 35 Variant D features across a parsed chronological epoch table.
    Requires at least 2 epochs; drops the initial boundary row (where finite-difference
    rates are undefined) so all returned rows are complete and NaN-free.
    """
    if len(parsed_df) < MIN_EPOCHS_REQUIRED:
        raise ValueError(
            f"At least {MIN_EPOCHS_REQUIRED} chronological epochs are required to compute decay rates; "
            f"got {len(parsed_df)}."
        )

    df = parsed_df.sort_values("EPOCH").reset_index(drop=True).copy()
    first_epoch = df["EPOCH"].iloc[0]
    df["days_since_first_epoch"] = (
        (df["EPOCH"] - first_epoch).dt.total_seconds() / SECONDS_PER_DAY
    ) + max(float(prior_days_tracked), 0.0)

    dt_days = df["EPOCH"].diff().dt.total_seconds() / SECONDS_PER_DAY
    dt_days = dt_days.where(dt_days > 1e-6, np.nan)

    df["mean_motion_rate"] = df["MEAN_MOTION"].diff() / dt_days
    df["bstar_rate"] = df["BSTAR"].diff() / dt_days
    df["eccentricity_rate"] = df["ECCENTRICITY"].diff() / dt_days
    df["periapsis_rate"] = df["PERIAPSIS"].diff() / dt_days

    for window in (3, 5, 10, 20):
        for col in ("MEAN_MOTION", "BSTAR", "ECCENTRICITY", "PERIAPSIS"):
            df[f"{col.lower()}_roll{window}"] = df[col].rolling(window, min_periods=1).mean()

    for window in (5, 10, 20):
        df[f"bstar_std{window}"] = df["BSTAR"].rolling(window, min_periods=2).std().fillna(0.0)

    # Approximate lifecycle_fraction progression ending at user-specified target value
    n_rows = len(df)
    end_frac = float(np.clip(lifetime_fraction_end, 0.0, 1.0))
    if n_rows > 1 and max(float(prior_days_tracked), 0.0) > 0.0:
        span_days = max((df["EPOCH"].iloc[-1] - first_epoch).total_seconds() / SECONDS_PER_DAY, 1e-6)
        start_frac = max(end_frac - (span_days / max(df["days_since_first_epoch"].iloc[-1], 1.0)) * end_frac, 0.0)
        df["lifetime_fraction"] = np.linspace(start_frac, end_frac, n_rows)
    elif n_rows > 1:
        df["lifetime_fraction"] = np.linspace(0.0, end_frac, n_rows)
    else:
        df["lifetime_fraction"] = end_frac

    rate_cols = ["mean_motion_rate", "bstar_rate", "eccentricity_rate", "periapsis_rate"]
    feature_df = df.dropna(subset=rate_cols).reset_index(drop=True)
    return feature_df
