"""Forecasting models, all judged by the same test.

Each model learns from the older part of the series, then forecasts the same
held-out final stretch without seeing it. Errors are therefore comparable.
The baseline (repeat the last value) is the score every model has to beat.
"""
import logging
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
log = logging.getLogger("forecastiq")

LOOKBACK = 10
BASELINE = "Baseline"


def mape(actual, predicted):
    """Mean absolute percentage error. None when every actual value is zero."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    ok = actual != 0
    return float(np.mean(np.abs((actual[ok] - predicted[ok]) / actual[ok])) * 100) if ok.any() else None


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual, float) - np.asarray(predicted, float)) ** 2)))


def holdout_size(n, horizon):
    return max(5, min(horizon, n // 5))


def future_dates(dates, steps):
    """Continue the series' own calendar: daily, business days, weekly, monthly..."""
    dates = pd.DatetimeIndex(dates)
    freq = pd.infer_freq(dates) if len(dates) >= 3 else None
    if freq is None:
        gap = pd.Series(dates).diff().median()
        days = gap / pd.Timedelta(days=1)
        if 0.9 <= days <= 1.1:
            freq = "B" if (dates.dayofweek < 5).all() else "D"
        elif 27 <= days <= 32:
            freq = "MS" if (dates.day == 1).mean() > 0.5 else "ME"
        else:
            freq = gap
    return pd.date_range(dates[-1], periods=steps + 1, freq=freq)[-steps:]


def baseline(dates, values, target):
    return np.repeat(values[-1], len(target))


def arima(dates, values, target):
    from statsmodels.tsa.arima.model import ARIMA

    return np.asarray(ARIMA(values, order=(5, 1, 0)).fit().forecast(len(target)), float)


def prophet(dates, values, target):
    from prophet import Prophet

    span = (dates[-1] - dates[0]).days
    model = Prophet(daily_seasonality=False, weekly_seasonality="auto", yearly_seasonality=span > 730)
    model.fit(pd.DataFrame({"ds": dates, "y": values}))
    return model.predict(pd.DataFrame({"ds": target}))["yhat"].to_numpy()


def _windows(series):
    x = np.array([series[i - LOOKBACK:i] for i in range(LOOKBACK, len(series))])
    return x, series[LOOKBACK:]


def _roll_forward(changes, steps, predict):
    """Predict one change at a time, feeding each prediction back in."""
    window, out = list(changes[-LOOKBACK:]), []
    for _ in range(steps):
        step = float(np.ravel(predict(np.array(window[-LOOKBACK:])))[0])
        window.append(step)
        out.append(step)
    return np.cumsum(out)


def xgboost(dates, values, target):
    import xgboost as xgb

    # Trees can't predict beyond values they've seen, so learn changes instead of levels.
    changes = np.diff(values)
    x, y = _windows(changes)
    model = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=2, random_state=7)
    model.fit(x, y)
    return values[-1] + _roll_forward(changes, len(target), lambda w: model.predict(w.reshape(1, -1)))


def lstm(dates, values, target):
    import tensorflow as tf

    changes = np.diff(values)
    mean, spread = changes.mean(), changes.std() or 1.0  # from training data only
    scaled = (changes - mean) / spread
    x, y = _windows(scaled)
    tf.keras.utils.set_random_seed(7)
    model = tf.keras.Sequential([
        tf.keras.Input((LOOKBACK, 1)), tf.keras.layers.LSTM(24), tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(x[..., None], y, epochs=12, batch_size=32, verbose=0)
    steps = _roll_forward(scaled, len(target), lambda w: model(w.reshape(1, LOOKBACK, 1).astype("float32")).numpy())
    return values[-1] + steps * spread + mean * np.arange(1, len(target) + 1)


MODELS = {"ARIMA": arima, "XGBoost": xgboost, "Prophet": prophet, "LSTM": lstm, BASELINE: baseline}


def _run(name, dates, values, horizon):
    try:
        cut = len(values) - holdout_size(len(values), horizon)
        test = np.asarray(MODELS[name](dates[:cut], values[:cut], dates[cut:]), float)
        ahead = future_dates(dates, horizon)
        forecast = np.asarray(MODELS[name](dates, values, ahead), float)
        if not (np.isfinite(test).all() and np.isfinite(forecast).all()):
            raise ValueError("The model produced invalid numbers")
        error = mape(values[cut:], test)
        return {
            "status": "success", "model": name,
            "forecast": forecast.tolist(), "dates": ahead.strftime("%Y-%m-%d").tolist(),
            "mape": None if error is None else round(error, 2),
            "rmse": round(rmse(values[cut:], test), 4),
            "test_prediction": test.tolist(),
        }
    except Exception:
        log.exception("%s failed", name)
        # Report the failure. Never substitute another model or an invented score.
        return {"status": "error", "model": name, "error": f"{name} could not be fitted to this data."}


def run_all_models(df, date_col, value_col, horizon=30):
    dates, values = pd.DatetimeIndex(df[date_col]), df[value_col].to_numpy(float)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(MODELS, pool.map(lambda n: _run(n, dates, values, horizon), MODELS)))
