"""
tle_parser.py

Parses Space-Track OMM JSON arrays/objects (including comma-separated objects
pasted directly from Space-Track API output), standard 2-line / 3-line NORAD TLEs,
and CelesTrak GP CSV rows. Derives WGS72 SGP4 orbital geometry when missing and
engineers the full 35-feature Variant D telemetry table.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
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

STREAMLIT_DIR = Path(__file__).resolve().parent
DEFAULT_JSON_PLACEHOLDER_PATH = STREAMLIT_DIR / "default_spacetrack_starlink.json"

# Real held-out test satellite placeholder: NORAD 45062 (STARLINK-1171)
# 20 chronological Space-Track JSON records from its final ~6 days before decay on 2026-10-07.
REAL_PLACEHOLDER_META = {
    "norad_id": 45062,
    "object_name": "STARLINK-1171",
    "prior_days_tracked": 2426.77,
    "lifetime_fraction": 0.99,
    "actual_decay_utc": "2026-10-07",
    "description": (
        "20 real chronological Space-Track OMM JSON epochs for NORAD 45062 (STARLINK-1171) "
        "recorded Sep 30 - Oct 6, 2026 (~0.44 days before actual atmospheric re-entry)."
    ),
}

SPACE_TRACK_JSON_EXAMPLE = """[
  {
    "CCSDS_OMM_VERS": "3.0",
    "COMMENT": "GENERATED VIA SPACE-TRACK.ORG API",
    "CREATION_DATE": "2026-10-06T03:50:12",
    "ORIGINATOR": "18 SPCS",
    "OBJECT_NAME": "STARLINK-1171",
    "OBJECT_ID": "2020-006U",
    "EPOCH": "2026-10-06T03:12:05.120000",
    "MEAN_MOTION": "16.30054000",
    "ECCENTRICITY": "0.00011200",
    "INCLINATION": "53.0168",
    "BSTAR": "0.00090500000000",
    "MEAN_MOTION_DOT": "0.04250000",
    "MEAN_MOTION_DDOT": "0.0000120800000",
    "SEMIMAJOR_AXIS": "6570.790",
    "PERIOD": "88.341",
    "APOAPSIS": "193.390",
    "PERIAPSIS": "191.916",
    "NORAD_CAT_ID": "45062",
    "GP_ID": "351100001"
  },
  {
    "CCSDS_OMM_VERS": "3.0",
    "COMMENT": "GENERATED VIA SPACE-TRACK.ORG API",
    "CREATION_DATE": "2026-10-06T12:40:19",
    "ORIGINATOR": "18 SPCS",
    "OBJECT_NAME": "STARLINK-1171",
    "OBJECT_ID": "2020-006U",
    "EPOCH": "2026-10-06T12:01:18.588576",
    "MEAN_MOTION": "16.33515548",
    "ECCENTRICITY": "0.00026520",
    "INCLINATION": "53.0168",
    "BSTAR": "0.00075897000000",
    "MEAN_MOTION_DOT": "0.05023539",
    "MEAN_MOTION_DDOT": "0.0000121610000",
    "SEMIMAJOR_AXIS": "6561.500",
    "PERIOD": "88.153",
    "APOAPSIS": "185.100",
    "PERIAPSIS": "181.371",
    "NORAD_CAT_ID": "45062",
    "GP_ID": "351150002"
  }
]"""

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


def load_real_json_placeholder() -> str:
    """Return the bundled 20-epoch Space-Track JSON string for STARLINK-1171."""
    if DEFAULT_JSON_PLACEHOLDER_PATH.exists():
        return DEFAULT_JSON_PLACEHOLDER_PATH.read_text(encoding="utf-8")
    return SPACE_TRACK_JSON_EXAMPLE


REAL_TLE_PLACEHOLDER = load_real_json_placeholder()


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
        "_GP_ID_SORT": 0,
    }


def _row_dict_to_record(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Space-Track JSON dict or CelesTrak GP CSV dict into canonical GP fields."""
    norm = {
        str(k).strip().upper(): ("" if v is None else str(v).strip())
        for k, v in row.items()
        if k
    }
    epoch = pd.to_datetime(norm["EPOCH"], utc=True)
    mean_motion = float(norm["MEAN_MOTION"])
    eccentricity = float(norm["ECCENTRICITY"])
    inclination = float(norm["INCLINATION"])
    bstar = float(norm["BSTAR"])
    mm_dot = float(norm.get("MEAN_MOTION_DOT") or 0.0)
    mm_ddot = float(norm.get("MEAN_MOTION_DDOT") or 0.0)
    norad_id = int(float(norm.get("NORAD_CAT_ID") or 0))
    name = norm.get("OBJECT_NAME") or (f"NORAD {norad_id}" if norad_id else "CUSTOM TARGET")
    gp_id_raw = norm.get("GP_ID") or "0"
    gp_id_sort = int(float(gp_id_raw)) if gp_id_raw else 0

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
        "_GP_ID_SORT": gp_id_sort,
    }


def extract_json_objects(raw_text: str) -> list[dict[str, Any]] | None:
    """
    Parse Space-Track JSON inputs in any common paste shape:
      - JSON array: [{...}, {...}]
      - Single JSON object: {...}
      - Comma-separated JSON objects with/without trailing comma: {...}, {...},
      - Newline-delimited JSON objects (NDJSON)
      - String-encoded JSON payload
    Returns None if the text does not appear to be JSON.
    """
    stripped = raw_text.strip()
    if not stripped:
        return None

    # Quick check before attempting JSON parsing
    if not (stripped.startswith("{") or stripped.startswith("[") or stripped.startswith('"')):
        return None

    candidates = [stripped]
    # Handle trailing comma or unbracketed list of {...}, {...} copied from Space-Track API
    no_trailing_comma = re.sub(r",\s*$", "", stripped)
    if no_trailing_comma.startswith("{") and not no_trailing_comma.startswith("["):
        candidates.append(f"[{no_trailing_comma}]")
    if stripped.startswith("[") and no_trailing_comma != stripped:
        candidates.append(re.sub(r",\s*\]$", "]", stripped))

    for cand in candidates:
        try:
            loaded = json.loads(cand)
            if isinstance(loaded, str):
                loaded = json.loads(loaded)
            if isinstance(loaded, dict):
                return [loaded]
            if isinstance(loaded, list) and all(isinstance(x, dict) for x in loaded):
                return loaded
        except json.JSONDecodeError:
            continue

    # Fallback: NDJSON lines
    ndjson_objs: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        ln = re.sub(r",\s*$", "", line.strip())
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                ndjson_objs.append(obj)
            else:
                return None
        except json.JSONDecodeError:
            return None
    return ndjson_objs if ndjson_objs else None


def append_telemetry_text(existing_text: str, addition_text: str) -> str:
    """
    Append pasted JSON objects, TLE blocks, or CSV rows cleanly into the buffer.
    Keeps JSON buffers formatted as a single valid JSON array.
    """
    add_clean = addition_text.strip()
    if not add_clean:
        return existing_text

    cur_clean = existing_text.strip()
    if not cur_clean:
        add_objs = extract_json_objects(add_clean)
        return json.dumps(add_objs, indent=2) if add_objs is not None else add_clean

    cur_objs = extract_json_objects(cur_clean)
    add_objs = extract_json_objects(add_clean)
    if cur_objs is not None and add_objs is not None:
        return json.dumps(cur_objs + add_objs, indent=2)

    return f"{cur_clean}\n{add_clean}"


def _is_tle_line1(line: str) -> bool:
    return bool(re.match(r"^1\s+\d{5}[A-Z ]", line))


def _is_tle_line2(line: str) -> bool:
    return bool(re.match(r"^2\s+\d{5}\s+", line))


def parse_telemetry_text(raw_text: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Parse pasted Space-Track OMM JSON, NORAD 2-line / 3-line TLEs, and/or
    CelesTrak GP CSV lines. Returns (chronological_df, warnings_list).
    """
    records: list[dict[str, Any]] = []
    warnings: list[str] = []

    stripped = raw_text.strip()
    if not stripped:
        return pd.DataFrame(), warnings

    # 1. Try Space-Track JSON first
    if stripped.startswith("{") or stripped.startswith("[") or stripped.startswith('"'):
        json_objs = extract_json_objects(stripped)
        if json_objs is None:
            warnings.append(
                "Detected JSON-style input, but could not parse it. Check for missing braces/quotes "
                "or see 'Example: How Space-Track JSON Should Look'."
            )
            return pd.DataFrame(), warnings

        for idx, obj in enumerate(json_objs, start=1):
            try:
                records.append(_row_dict_to_record(obj))
            except Exception as exc:
                warnings.append(f"Skipped JSON record #{idx}: {exc}")

        if not records:
            return pd.DataFrame(), warnings

        df = pd.DataFrame(records)
        df["EPOCH"] = pd.to_datetime(df["EPOCH"], utc=True)
        df = (
            df.sort_values(["EPOCH", "_GP_ID_SORT"])
            .drop_duplicates(subset=["EPOCH"], keep="last")
            .drop(columns=["_GP_ID_SORT"])
            .reset_index(drop=True)
        )
        return df, warnings

    # 2. Otherwise parse 2-line/3-line TLEs and/or CelesTrak GP CSV
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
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
    df = (
        df.sort_values(["EPOCH", "_GP_ID_SORT"])
        .drop_duplicates(subset=["EPOCH"], keep="last")
        .drop(columns=["_GP_ID_SORT"])
        .reset_index(drop=True)
    )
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

    n_rows = len(df)
    end_frac = float(np.clip(lifetime_fraction_end, 0.0, 1.0))
    if n_rows > 1 and max(float(prior_days_tracked), 0.0) > 0.0:
        span_days = max((df["EPOCH"].iloc[-1] - first_epoch).total_seconds() / SECONDS_PER_DAY, 1e-6)
        start_frac = max(
            end_frac - (span_days / max(df["days_since_first_epoch"].iloc[-1], 1.0)) * end_frac,
            0.0,
        )
        df["lifetime_fraction"] = np.linspace(start_frac, end_frac, n_rows)
    elif n_rows > 1:
        df["lifetime_fraction"] = np.linspace(0.0, end_frac, n_rows)
    else:
        df["lifetime_fraction"] = end_frac

    rate_cols = ["mean_motion_rate", "bstar_rate", "eccentricity_rate", "periapsis_rate"]
    feature_df = df.dropna(subset=rate_cols).reset_index(drop=True)
    return feature_df
