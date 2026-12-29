"""Has the series started behaving differently recently?

Compares period-to-period changes in the last 20% of the file with the earlier
80%. It only looks at the uploaded file, so nothing is stored or shared.
"""
import numpy as np
from scipy import stats


def detect_drift(values):
    changes = np.diff(np.asarray(values, float))
    cut = int(len(changes) * 0.8)
    before, recent = changes[:cut], changes[cut:]
    if len(recent) < 10:
        return {"status": "insufficient_data", "drift_detected": False,
                "message": "At least 50 rows are needed to check for a recent change in behaviour."}
    distance, p = stats.ks_2samp(before, recent)
    drift = bool(p < 0.01)
    return {
        "status": "ok", "drift_detected": drift,
        "drift_score": round(float(distance) * 100, 1), "ks_pvalue": round(float(p), 6),
        "message": ("The most recent 20% of the data moves differently from the rest, so treat the forecast with extra care."
                    if drift else "The most recent 20% of the data moves much like the rest."),
    }
