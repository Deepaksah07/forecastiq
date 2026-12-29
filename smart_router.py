import numpy as np

def route_models(intelligence):
    """
    Given series intelligence features, compute optimal model weights
    and generate a plain-English explanation of the routing decision.

    Returns:
        weights: dict of model -> weight (sum to 1.0)
        explanation: human-readable reasoning
        recommended_primary: the top model name
    """
    if "error" in intelligence:
        return _default_weights(), "Could not analyze series — using equal weights.", "XGBoost"

    hurst = intelligence.get("hurst_exponent", 0.5)
    seasonality = intelligence.get("seasonality_strength", 0.0)
    period = intelligence.get("dominant_period_days")
    is_stationary = intelligence.get("is_stationary", False)
    ac1 = abs(intelligence.get("autocorr_lag1", 0.0))
    ac7 = intelligence.get("autocorr_lag7", 0.0)
    entropy = intelligence.get("entropy", 0.5)
    trend_r2 = intelligence.get("trend_strength_r2", 0.0)
    n = intelligence.get("series_length", 100)

    # Base scores
    arima_score = 0.0
    xgb_score = 0.0
    prophet_score = 0.0
    lstm_score = 0.0

    reasons = []

    # --- ARIMA rules ---
    if is_stationary and ac1 > 0.3:
        arima_score += 0.3
        reasons.append(f"stationary series (ADF p={intelligence.get('adf_pvalue', 0):.3f}) with strong autocorrelation (ρ₁={ac1:.2f}) favors ARIMA")
    if ac1 > 0.5:
        arima_score += 0.2
    if entropy < 0.4:
        arima_score += 0.15
        reasons.append("low entropy (predictable patterns) boosts ARIMA")

    # --- XGBoost rules ---
    if hurst > 0.6:
        xgb_score += 0.35
        reasons.append(f"persistent movements (Hurst={hurst:.2f}) favor XGBoost lag features")
    if trend_r2 > 0.5:
        xgb_score += 0.2
        reasons.append(f"high trend linearity (R²={trend_r2:.2f}) suits XGBoost")
    if entropy > 0.6:
        xgb_score += 0.1
    if n >= 100:
        xgb_score += 0.1

    # --- Prophet rules ---
    if seasonality > 0.15:
        prophet_score += 0.35
        period_str = f", repeating about every {period} rows" if period else ""
        reasons.append(f"a seasonal pattern (strength {seasonality:.2f}{period_str}) favors Prophet")
    if period in (7, 30, 31, 90, 91, 365):
        prophet_score += 0.2
        reasons.append(f"a {period}-row cycle is a common calendar pattern, which Prophet handles well")
    if ac7 > 0.3:
        prophet_score += 0.15
        reasons.append(f"changes that repeat every 7 rows (ρ₇={ac7:.2f}) favor Prophet")

    # --- LSTM rules ---
    if n >= 200:
        lstm_score += 0.2
        reasons.append(f"large dataset ({n} points) enables LSTM deep learning")
    if entropy > 0.65 and hurst < 0.55:
        lstm_score += 0.25
        reasons.append("high complexity with weak trend persistence suits LSTM non-linear learning")
    if seasonality > 0.1 and hurst > 0.55:
        lstm_score += 0.15

    # Normalize to sum = 1
    total = arima_score + xgb_score + prophet_score + lstm_score
    if total == 0:
        return _default_weights(), "No strong signals detected — using balanced ensemble.", "XGBoost"

    weights = {
        "ARIMA": round(arima_score / total, 3),
        "XGBoost": round(xgb_score / total, 3),
        "Prophet": round(prophet_score / total, 3),
        "LSTM": round(lstm_score / total, 3)
    }

    # Ensure sum = 1 exactly (fix rounding)
    diff = 1.0 - sum(weights.values())
    best = max(weights, key=weights.get)
    weights[best] = round(weights[best] + diff, 3)

    recommended = max(weights, key=weights.get)

    # Build explanation
    if not reasons:
        reasons.append("balanced statistical profile")
    explanation = "; ".join(reasons[:3])
    explanation = explanation[0].upper() + explanation[1:] + "."

    # Add weight summary
    weight_str = " · ".join([f"{m} {round(w*100)}%" for m, w in sorted(weights.items(), key=lambda x: -x[1])])
    explanation += f" Ensemble weights: {weight_str}."

    return weights, explanation, recommended


def _default_weights():
    return {"ARIMA": 0.25, "XGBoost": 0.35, "Prophet": 0.25, "LSTM": 0.15}


def blend_forecasts(results, weights, actual):
    """
    Weighted average of the models that worked. Its error is measured on the
    blended test forecast itself, not averaged from the other models' errors.
    """
    from models_runner import mape, rmse

    used = {k: w for k, w in weights.items() if w > 0 and results.get(k, {}).get("status") == "success"}
    if not used:
        used = {k: 1.0 for k in weights if results.get(k, {}).get("status") == "success"}
    if not used:
        return None
    total = sum(used.values())
    used = {k: w / total for k, w in used.items()}
    forecast = sum(w * np.array(results[k]["forecast"]) for k, w in used.items())
    test = sum(w * np.array(results[k]["test_prediction"]) for k, w in used.items())
    error, spread = mape(actual, test), rmse(actual, test)
    return {
        "status": "success", "model": "Ensemble",
        "forecast": forecast.tolist(), "dates": results[next(iter(used))]["dates"],
        "mape": None if error is None else round(error, 2), "rmse": round(spread, 4),
        "test_prediction": test.tolist(),
        # A guide to typical misses in the test, not a statistical guarantee.
        "range_upper": (forecast + 2 * spread).tolist(), "range_lower": (forecast - 2 * spread).tolist(),
        "weights_used": {k: round(w, 3) for k, w in used.items()},
    }
