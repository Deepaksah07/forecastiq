import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def compute_hurst_exponent(series):
    """
    Hurst exponent via R/S analysis.
    H > 0.5 = trending (persistent), H < 0.5 = mean-reverting, H ≈ 0.5 = random walk
    """
    try:
        series = np.array(series, dtype=float)
        n = len(series)
        if n < 20:
            return 0.5

        lags = range(2, min(100, n // 2))
        rs_values = []

        for lag in lags:
            chunks = [series[i:i+lag] for i in range(0, n - lag, lag)]
            if len(chunks) < 2:
                continue
            rs_list = []
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                mean = np.mean(chunk)
                deviated = chunk - mean
                cumulative = np.cumsum(deviated)
                R = np.max(cumulative) - np.min(cumulative)
                S = np.std(chunk, ddof=1)
                if S > 0:
                    rs_list.append(R / S)
            if rs_list:
                rs_values.append((lag, np.mean(rs_list)))

        if len(rs_values) < 5:
            return 0.5

        lags_arr = np.log([x[0] for x in rs_values])
        rs_arr = np.log([x[1] for x in rs_values])
        H, _, _, _, _ = stats.linregress(lags_arr, rs_arr)
        return float(np.clip(H, 0.0, 1.0))
    except Exception:
        return 0.5


def compute_seasonality_strength(series):
    """
    Share of the period-to-period movement explained by one repeating cycle (0-1),
    and that cycle's length in rows. A cycle must fit at least three times.
    """
    changes = np.diff(np.array(series, dtype=float))
    n = len(changes)
    if n < 14 or changes.std() == 0:
        return 0.0, None
    power = np.abs(np.fft.rfft((changes - changes.mean()) * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n)
    allowed = (freqs >= 3 / n) & (freqs <= 0.5)
    peak = int(np.argmax(np.where(allowed, power, 0)))
    strength = float(power[max(peak - 1, 1):peak + 2].sum() / power[1:].sum())
    if strength < 0.2:  # weaker peaks are usually noise
        return round(strength, 3), None
    return round(strength, 3), int(round(1 / freqs[peak]))


def compute_adf_stationarity(series):
    """
    Augmented Dickey-Fuller test for stationarity.
    Returns p-value and is_stationary boolean.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
        series = pd.Series(series).dropna()
        if len(series) < 20:
            return 0.5, False
        result = adfuller(series, autolag='AIC')
        p_value = float(result[1])
        return round(p_value, 4), bool(p_value < 0.05)
    except Exception:
        return 0.5, False


def compute_autocorrelation_features(series):
    """
    How closely each row follows earlier rows.
    Lag 1 uses the values. Longer lags use the changes between rows, because any
    trending series resembles itself a week ago, whether or not it is seasonal.
    """
    try:
        series = pd.Series(series).dropna()
        n = len(series)
        ac = {}
        for lag in [1, 7, 14, 30]:
            if n > lag + 5:
                value = float((series if lag == 1 else series.diff().dropna()).autocorr(lag=lag))
                ac[f'lag_{lag}'] = round(value, 3) if np.isfinite(value) else 0.0
            else:
                ac[f'lag_{lag}'] = 0.0
        return ac
    except Exception:
        return {'lag_1': 0.0, 'lag_7': 0.0, 'lag_14': 0.0, 'lag_30': 0.0}


def compute_entropy(series):
    """
    Approximate entropy — measures unpredictability/complexity.
    Low entropy = regular/predictable. High entropy = noisy/complex.
    Returns normalized 0-1 score.
    """
    try:
        series = np.array(series, dtype=float)
        if len(series) < 10:
            return 0.5

        # Normalize series
        s_range = series.max() - series.min()
        if s_range == 0:
            return 0.0
        normalized = (series - series.min()) / s_range

        # Bin into 10 buckets and compute Shannon entropy
        counts, _ = np.histogram(normalized, bins=10)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log2(probs))
        max_entropy = np.log2(10)
        return round(float(entropy / max_entropy), 3)
    except Exception:
        return 0.5


def compute_trend_strength(series):
    """
    R² of linear fit — how well a straight line explains the series.
    High = strong linear trend. Low = no trend or complex non-linear.
    """
    try:
        series = np.array(series, dtype=float)
        if len(series) < 5:
            return 0.0
        x = np.arange(len(series))
        if series.std() == 0:
            return 0.0
        slope, intercept, r_value, _, _ = stats.linregress(x, series)
        return round(float(r_value ** 2), 3)
    except Exception:
        return 0.0


def analyze_series(series):
    """
    Master function: extract all 8 intelligence features from a time series.
    Returns a dict used by the smart router and displayed on the dashboard.
    """
    series = pd.Series(series).dropna()
    if len(series) < 10:
        return {"error": "Series too short for intelligence analysis"}

    hurst = compute_hurst_exponent(series.diff().dropna())  # R/S analysis works on changes, not levels
    seasonality_strength, dominant_period = compute_seasonality_strength(series)
    adf_pvalue, is_stationary = compute_adf_stationarity(series)
    autocorr = compute_autocorrelation_features(series)
    entropy = compute_entropy(series)
    trend_strength = compute_trend_strength(series)
    volatility = round(float(series.std() / abs(series.mean()) * 100) if series.mean() != 0 else 0, 2)
    noise_level = round(1.0 - trend_strength - seasonality_strength * 0.5, 3)

    return {
        "hurst_exponent": round(hurst, 3),
        "hurst_interpretation": (
            "Strong trend persistence" if hurst > 0.65 else
            "Moderate trend" if hurst > 0.55 else
            "Random walk" if hurst > 0.45 else
            "Mean-reverting"
        ),
        "seasonality_strength": seasonality_strength,
        "dominant_period_days": dominant_period,
        "adf_pvalue": adf_pvalue,
        "is_stationary": is_stationary,
        "stationarity_label": "Stationary" if is_stationary else "Non-stationary (needs differencing)",
        "autocorr_lag1": autocorr["lag_1"],
        "autocorr_lag7": autocorr["lag_7"],
        "autocorr_lag14": autocorr["lag_14"],
        "autocorr_lag30": autocorr["lag_30"],
        "entropy": entropy,
        "entropy_label": (
            "Low (predictable)" if entropy < 0.4 else
            "Medium" if entropy < 0.7 else
            "High (noisy/complex)"
        ),
        "trend_strength_r2": trend_strength,
        "volatility_pct": volatility,
        "noise_level": max(0.0, min(1.0, noise_level)),
        "series_length": len(series)
    }