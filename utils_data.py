"""Reading, cleaning and summarising an uploaded CSV."""
import re
from io import BytesIO

import numpy as np
import pandas as pd

MAX_ROWS = 3000
DATE_WORDS = {"date", "datetime", "time", "day", "timestamp", "period", "month", "week", "ds"}
VALUE_WORDS = {"close", "price", "value", "sales", "revenue", "temp", "temperature", "amount", "quantity", "y", "target"}


def _words(name):
    return set(re.split(r"[^a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name)).lower()))


def read_csv(contents):
    try:
        df = pd.read_csv(BytesIO(contents))
    except Exception as exc:
        raise ValueError("This file couldn't be read as a CSV.") from exc
    if df.shape[1] < 2:
        raise ValueError("The CSV needs a date column and a number column.")
    df.columns = df.columns.astype(str)
    return df


def _parse_dates(column):
    if pd.api.types.is_numeric_dtype(column):
        years = column.dropna()
        if len(years) and years.between(1800, 2200).all() and (years % 1 == 0).all():
            return pd.to_datetime(column.astype("Int64").astype(str), format="%Y", errors="coerce")
        return pd.Series(pd.NaT, index=column.index)
    parsed = pd.to_datetime(column, errors="coerce")
    if parsed.notna().mean() < 0.8:
        parsed = pd.to_datetime(column, errors="coerce", dayfirst=True)
    if parsed.notna().mean() < 0.8:
        parsed = pd.to_datetime(column, errors="coerce", format="mixed", dayfirst=True)
    return parsed.dt.tz_localize(None) if getattr(parsed.dt, "tz", None) else parsed


def _to_number(column):
    if pd.api.types.is_numeric_dtype(column):
        return pd.to_numeric(column, errors="coerce")
    return pd.to_numeric(column.astype(str).str.replace(r"[,\s$€£%]", "", regex=True), errors="coerce")


def process_csv(contents, date_col=None, value_col=None):
    """Return a clean frame of dates and values, one row per date, oldest first."""
    df = read_csv(contents)
    if date_col not in df.columns:
        order = sorted(df.columns, key=lambda c: not (_words(c) & DATE_WORDS))
        date_col = next((c for c in order if _parse_dates(df[c].head(200)).notna().mean() >= 0.8), None)
        if date_col is None:
            raise ValueError("No date column was found.")
    if value_col not in df.columns or value_col == date_col:
        numeric = [c for c in df.columns if c != date_col and _to_number(df[c]).notna().mean() >= 0.5]
        if not numeric:
            raise ValueError("No number column was found.")
        value_col = next((c for c in numeric if _words(c) & VALUE_WORDS), numeric[0])

    clean = pd.DataFrame({date_col: _parse_dates(df[date_col]), value_col: _to_number(df[value_col])})
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna()
    clean = clean.groupby(date_col, as_index=False)[value_col].mean().sort_values(date_col)
    return clean.tail(MAX_ROWS).reset_index(drop=True), date_col, value_col


def calculate_stats(series):
    """Calculate summary statistics for a time series."""
    series = pd.Series(series).dropna()
    if len(series) == 0:
        return {}

    current = float(series.iloc[-1])
    first = float(series.iloc[0])
    change = current - first
    pct_change = (change / abs(first) * 100) if first != 0 else 0

    # Trend via linear regression slope
    x = np.arange(len(series))
    slope = np.polyfit(x, series.values, 1)[0] if len(series) > 1 else 0

    # Judge the slope against the data's own spread, so the units don't matter.
    rise = slope * len(series) / (float(series.std()) or 1.0)
    trend = "Upward" if rise > 0.5 else "Downward" if rise < -0.5 else "Flat"

    return {
        "current": round(current, 2),
        "first": round(first, 2),
        "change": round(change, 2),
        "change_pct": round(pct_change, 2),
        "mean": round(float(series.mean()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
        "std": round(float(series.std()), 2),
        "volatility": round((float(series.std()) / abs(float(series.mean())) * 100) if series.mean() != 0 else 0, 2),
        "trend": trend,
        "count": len(series)
    }

def prepare_chart_data(df, date_col, value_col, forecast_results):
    """Prepare data for Plotly charts."""
    historical = {
        "x": df[date_col].dt.strftime('%Y-%m-%d').tolist(),
        "y": df[value_col].tolist()
    }

    forecasts = {}
    for model_name, result in forecast_results.items():
        if "error" not in result and "forecast" in result:
            forecasts[model_name] = {
                "x": result.get("dates", []),
                "y": result.get("forecast", [])
            }

    return {
        "historical": historical,
        "forecasts": forecasts
    }
