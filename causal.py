"""Granger tests: do past values of a driver help predict the target?

This measures predictive value, not proof of cause and effect.
"""
from statsmodels.tsa.stattools import grangercausalitytests


def predictive_links(df, target, drivers, max_lag=5):
    links = {}
    for driver in drivers:
        data = df[[target, driver]].apply(lambda c: c.astype(float)).diff().dropna()  # changes, not levels
        if len(data) < 40 or data[driver].nunique() < 3:
            links[driver] = {"error": "Needs at least 40 rows of changing values"}
            continue
        tests = grangercausalitytests(data, list(range(1, max_lag + 1)))
        lag = min(tests, key=lambda k: tests[k][0]["ssr_ftest"][1])
        f_stat, p = tests[lag][0]["ssr_ftest"][:2]
        p = min(1.0, float(p) * max_lag)  # corrected for trying several lags
        links[driver] = {"p_value": round(p, 4), "f_statistic": round(float(f_stat), 3),
                         "best_lag": int(lag), "helps_predict": bool(p < 0.05)}
    return links
