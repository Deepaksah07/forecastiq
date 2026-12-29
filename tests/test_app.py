import io
import json
import re
import sys
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1]))
import main  # noqa: E402
import models_runner  # noqa: E402
from drift_detector import detect_drift  # noqa: E402
from main import app  # noqa: E402
from series_intelligence import compute_seasonality_strength  # noqa: E402
from utils_data import process_csv  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


rng = np.random.default_rng(1)


def csv(freq="D", n=200, weekly=0.0, name="date"):
    values = 100 + np.arange(n) * 0.2 + weekly * np.sin(np.arange(n) * 2 * np.pi / 7) + rng.normal(0, 0.5, n)
    return pd.DataFrame({name: pd.date_range("2023-01-02", periods=n, freq=freq), "sales": values}).to_csv(index=False).encode()


def post(path, data, **form):
    return client.post(path, files={"file": ("d.csv", data)}, data=form)


def test_every_model_really_runs():
    body = post("/analyze", csv(weekly=5), forecast_days=14).json()
    for name in ["ARIMA", "XGBoost", "Prophet", "LSTM", "Baseline", "Ensemble"]:
        result = body["forecasts"][name]
        assert result["status"] == "success", name
        assert len(result["forecast"]) == len(result["dates"]) == 14
    assert body["forecasts"]["Prophet"]["mape"] < body["forecasts"]["Baseline"]["mape"]


def test_forecast_starts_right_after_the_data():
    body = post("/analyze", csv(n=60), forecast_days=5).json()
    assert body["chart_data"]["historical"]["x"][-1] == "2023-03-02"
    assert all(f["dates"][0] == "2023-03-03" for f in body["forecasts"].values())


@pytest.mark.parametrize("freq,first", [("B", "2023-05-22"), ("W-MON", "2025-01-06"), ("MS", None)])
def test_dates_follow_the_calendar(freq, first):
    dates = pd.date_range("2023-01-02", periods=100 if freq == "B" else 105, freq=freq)
    ahead = models_runner.future_dates(dates, 3)
    assert ahead[0] == pd.date_range(dates[-1], periods=2, freq=freq)[1]
    if first:
        assert str(ahead[0].date()) == first


def test_a_failed_model_is_reported_not_replaced(monkeypatch):
    def broken(*_):
        raise RuntimeError("dimension mismatch")
    monkeypatch.setitem(models_runner.MODELS, "LSTM", broken)
    result = post("/analyze", csv(n=60), forecast_days=5).json()["forecasts"]
    assert result["LSTM"]["status"] == "error" and "mape" not in result["LSTM"]
    assert "LSTM" not in result["Ensemble"]["weights_used"]


def test_models_never_see_the_test_rows(monkeypatch):
    seen = []
    monkeypatch.setattr(models_runner, "MODELS", {"Spy": lambda d, v, t: seen.append((len(v), len(t))) or np.ones(len(t))})
    df, d, v = process_csv(csv(n=100))
    models_runner.run_all_models(df, d, v, 10)
    assert seen == [(90, 10), (100, 10)]


def test_columns_are_found_by_whole_words():
    data = pd.DataFrame({"category": ["a"] * 40, "Day": pd.date_range("2024-01-01", periods=40), "units": range(40), "Close": range(40)})
    _, d, v = process_csv(data.to_csv(index=False).encode())
    assert (d, v) == ("Day", "Close")


def test_seasonality_finds_weeks_but_not_noise():
    n = np.arange(210)
    assert compute_seasonality_strength(np.sin(n * 2 * np.pi / 7) * 5)[1] == 7
    assert compute_seasonality_strength(np.cumsum(np.random.default_rng(3).normal(size=500)))[1] is None


def test_drift():
    r = np.random.default_rng(4)
    calm = r.normal(0, 1, 300).cumsum()
    assert not detect_drift(calm)["drift_detected"]
    assert detect_drift(np.concatenate([calm, calm[-1] + r.normal(0, 9, 75).cumsum()]))["drift_detected"]


@pytest.mark.parametrize("data", [b"", b"just text", b"a,b\nx,y\nz,w\n", csv(n=10)])
def test_bad_files_get_a_clear_message(data):
    r = post("/upload", data)
    assert r.status_code == 400 and r.json()["error"]


def test_limits_and_secrets():
    assert post("/upload", b"0" * (5 * 1024 * 1024 + 5)).status_code == 413
    assert client.get("/debug").status_code == 404


def test_download():
    fc = '{"ARIMA":{"status":"success","dates":["2024-01-01"],"forecast":[1.5]},"LSTM":{"status":"error"}}'
    r = client.post("/download", data={"forecasts": fc})
    assert pd.read_csv(io.StringIO(r.text)).to_dict("list") == {"Date": ["2024-01-01"], "ARIMA_forecast": [1.5]}
    assert client.post("/download", data={"forecasts": "{}"}).status_code == 400


def test_drivers():
    x = np.random.default_rng(5).normal(size=200).cumsum()
    df = pd.DataFrame({"ads": x, "noise": np.random.default_rng(6).normal(size=200).cumsum(), "sales": np.r_[0, x[:-1]] + np.random.default_rng(7).normal(0, .1, 200)})
    links = post("/drivers", df.to_csv(index=False).encode(), target_col="sales", driver_cols="ads,noise").json()["links"]
    assert links["ads"]["helps_predict"] and not links["noise"]["helps_predict"]


def fake_claude(monkeypatch, text="", status=200, stop="end_turn"):
    """Answer the real Anthropic library locally, and record what it would have sent."""
    import anthropic
    sent, real = [], anthropic.Anthropic

    def answer(request):
        sent.append(json.loads(request.content))
        blocks = [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": text}]
        return httpx2.Response(status, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": blocks,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setitem(main.usage, "count", 0)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: real(
        **{**options, "max_retries": 0}, http_client=httpx2.Client(transport=httpx2.MockTransport(answer))))
    return sent


def test_claude_summary_is_labelled_and_never_sends_rows(monkeypatch):
    sent = fake_claude(monkeypatch, "Sales are rising.")
    body = post("/analyze", csv(n=60), forecast_days=5).json()
    assert (body["summary"], body["summary_by_ai"]) == ("Sales are rising.", True)
    assert sent[0]["model"] == "claude-haiku-5-5" and sent[0]["output_config"] == {"effort": "low"}
    allowed = [*body["stats"].values(), *(f["mape"] for f in body["forecasts"].values())]
    numbers = re.findall(r"\d+\.\d+", sent[0]["messages"][0]["content"])
    assert numbers and set(numbers) <= {str(v).lstrip("-") for v in allowed}


@pytest.mark.parametrize("problem", [{"text": ""}, {"status": 500}, {"text": "Cut off", "stop": "max_tokens"}])
def test_plain_summary_when_claude_is_unavailable(monkeypatch, problem):
    fake_claude(monkeypatch, **problem)
    body = post("/analyze", csv(n=60), forecast_days=5).json()
    assert body["summary"] and body["summary_by_ai"] is False


def test_paid_summaries_stop_at_the_daily_limit(monkeypatch):
    sent = fake_claude(monkeypatch, "Hello.")
    monkeypatch.setenv("AI_SUMMARIES_PER_DAY", "1")
    results = {"ARIMA": {"mape": 1.0}, "Baseline": {"mape": 2.0}}
    stats = {"trend": "Flat", "current": 1.0}
    assert [main.summarise(stats, results, {})[1] for _ in range(3)] == [True, False, False]
    assert len(sent) == 1


def test_router_only_calls_a_pattern_weekly_when_it_is():
    from series_intelligence import analyze_series
    from smart_router import route_models
    n = np.arange(300)
    trend = pd.Series(n * 0.5 + np.random.default_rng(8).normal(0, 1, 300))
    weekly = trend + 6 * np.sin(n * 2 * np.pi / 7)
    assert analyze_series(trend)["autocorr_lag7"] < 0.3 < analyze_series(weekly)["autocorr_lag7"]
    assert "7 rows" not in route_models(analyze_series(trend))[1]
    assert "7 rows" in route_models(analyze_series(weekly))[1]


def test_pages():
    assert client.get("/").status_code == client.get("/dashboard").status_code == 200
