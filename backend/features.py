from __future__ import annotations

import pandas as pd
import numpy as np


NUMERIC_COLS = ["mag", "depth_km", "lat", "lon", "felt", "tsunami"]


def parse_usgs_geojson(payload: dict) -> pd.DataFrame:
    """
    USGS GeoJSON structure:
      payload["features"] = list of { "id": "...", "properties": {...}, "geometry": {...} }
    geometry.coordinates = [lon, lat, depth_km]
    """
    feats = payload.get("features", [])
    rows = []

    for f in feats:
        props = f.get("properties", {}) or {}
        geom = f.get("geometry", {}) or {}
        coords = geom.get("coordinates", [None, None, None]) or [None, None, None]

        rows.append(
            {
                "event_id": f.get("id"),
                "time_ms": props.get("time"),
                "time": pd.to_datetime(props.get("time"), unit="ms", errors="coerce"),
                "place": props.get("place"),
                "mag": props.get("mag"),
                "felt": props.get("felt"),
                "tsunami": props.get("tsunami", 0),
                "lon": coords[0],
                "lat": coords[1],
                "depth_km": coords[2],
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Essentials for modeling + time features
    df = df.dropna(subset=["time", "lat", "lon", "depth_km"])

    df["hour"] = df["time"].dt.hour.astype("int16")
    df["day_of_week"] = df["time"].dt.dayofweek.astype("int16")

    return df.reset_index(drop=True)


def make_xy(df: pd.DataFrame, mag_threshold: float) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Binary classification: y = 1 if mag >= threshold else 0
    Features: depth_km, lat, lon, hour, day_of_week, felt, tsunami

    Returns (X, y, usable_df) where usable_df matches X/y rows.
    """
    use = df.dropna(subset=["mag"]).copy()

    for col in ["felt", "tsunami"]:
        if col not in use.columns:
            use[col] = 0

    use["felt"] = use["felt"].fillna(0)
    use["tsunami"] = use["tsunami"].fillna(0)

    X = use[["depth_km", "lat", "lon", "hour", "day_of_week", "felt", "tsunami"]].to_numpy(dtype="float64")
    y = (use["mag"].to_numpy(dtype="float64") >= float(mag_threshold)).astype("int64")

    return X, y, use
