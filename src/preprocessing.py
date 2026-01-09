# src/preprocessing.py
from __future__ import annotations
import pandas as pd
import numpy as np

TEMP_CANDIDATES = [
    "temperature_c", "temp_c", "temperature", "avgtemp_c", "maxtemp_c", "mintemp_c"
]
PRECIP_CANDIDATES = [
    "precip_mm", "precipitation_mm", "precip", "totalprecip_mm"
]
CITY_CANDIDATES = ["city", "location_name", "name"]
COUNTRY_CANDIDATES = ["country", "country_name"]
LAT_CANDIDATES = ["lat", "latitude"]
LON_CANDIDATES = ["lon", "lng", "longitude"]
TIME_CANDIDATES = ["lastupdated", "last_updated", "lastUpdate", "date", "datetime", "time"]


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def load_raw_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # strip col whitespace
    df.columns = [c.strip() for c in df.columns]
    return df


def parse_time(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    time_col = _pick_col(df, TIME_CANDIDATES)
    if time_col is None:
        raise ValueError(f"Could not find time column. Tried: {TIME_CANDIDATES}. Available: {df.columns.tolist()[:50]}")
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df = df.dropna(subset=[time_col]).copy()
    return df, time_col


def basic_clean(
    df: pd.DataFrame,
    *,
    clip_outliers: bool = True,
    outlier_iqr_k: float = 1.5
) -> pd.DataFrame:
    # Drop duplicate rows
    df = df.drop_duplicates().copy()

    # Convert numeric-like strings to numeric where possible (safe)
    for col in df.columns:
        if df[col].dtype == "object":
            # try numeric conversion only if it looks numeric-ish for most rows
            sample = df[col].dropna().astype(str).head(50)
            if len(sample) and sample.str.replace(".", "", regex=False).str.replace("-", "", regex=False).str.isnumeric().mean() > 0.6:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numeric with median, categorical with mode
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    for c in num_cols:
        med = df[c].median()
        df[c] = df[c].fillna(med)

    for c in cat_cols:
        if df[c].isna().any():
            mode = df[c].mode(dropna=True)
            df[c] = df[c].fillna(mode.iloc[0] if len(mode) else "Unknown")

    # Optional: clip outliers using IQR on numeric columns
    if clip_outliers and len(num_cols) > 0:
        for c in num_cols:
            q1 = df[c].quantile(0.25)
            q3 = df[c].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0 or not np.isfinite(iqr):
                continue
            lo = q1 - outlier_iqr_k * iqr
            hi = q3 + outlier_iqr_k * iqr
            df[c] = df[c].clip(lo, hi)

    return df


def build_daily_timeseries(
    df: pd.DataFrame,
    time_col: str,
    group_by_city: bool = True,
    target_temp_col: str | None = None,
    target_precip_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Returns a daily aggregated dataframe:
      index: date (UTC)
      columns: temp, precip (and optional metadata columns if available)

    If group_by_city=True, you will get one row per (date, city).
    """
    temp_col = target_temp_col or _pick_col(df, TEMP_CANDIDATES)
    precip_col = target_precip_col or _pick_col(df, PRECIP_CANDIDATES)
    city_col = _pick_col(df, CITY_CANDIDATES)

    if temp_col is None and precip_col is None:
        raise ValueError(
            f"Could not find temp or precip columns. "
            f"Temp tried: {TEMP_CANDIDATES}, precip tried: {PRECIP_CANDIDATES}. "
            f"Available: {df.columns.tolist()[:50]}"
        )

    df = df.copy()
    df["date_utc"] = df[time_col].dt.floor("D")

    agg = {}
    if temp_col is not None:
        agg[temp_col] = "mean"
    if precip_col is not None:
        agg[precip_col] = "sum"

    group_cols = ["date_utc"]
    if group_by_city and city_col is not None:
        group_cols.append(city_col)

    ts = df.groupby(group_cols, dropna=False).agg(agg).reset_index()

    rename_map = {}
    if temp_col is not None:
        rename_map[temp_col] = "temp"
    if precip_col is not None:
        rename_map[precip_col] = "precip"
    ts = ts.rename(columns=rename_map)

    # Set index
    if len(group_cols) == 1:
        ts = ts.set_index("date_utc").sort_index()
    else:
        ts = ts.sort_values(group_cols).set_index(group_cols)

    meta = {
        "time_col": time_col,
        "temp_source_col": temp_col,
        "precip_source_col": precip_col,
        "city_col": city_col,
    }
    return ts, meta
