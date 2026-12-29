---
title: ForecastIQ
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# ForecastIQ

Upload a CSV with dates and numbers, and see how four forecasting models compare with simply repeating the last value.

## What it does
- Finds the date and number columns, and cleans the data
- Runs ARIMA, XGBoost, Prophet and an LSTM neural network
- Tests every model on the same final stretch of data, which it hasn't seen
- Blends the models, with weights chosen from features such as trend, seasonality and autocorrelation
- Warns you when the blend doesn't beat the simple baseline
- Checks whether the series has started behaving differently recently
- Exports every forecast as CSV

## Run it
Python 3.11 to 3.13.

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn main:app --reload

Open http://localhost:8000. To run the tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## AI summaries
Written summaries work without any setup. To have Claude write them, set these environment variables:

| Variable | Needed | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | A key from the [Claude Console](https://platform.claude.com). API use is billed separately from a Claude subscription. |
| `CLAUDE_MODEL` | No | Default `claude-haiku-5-5` |
| `AI_SUMMARIES_PER_DAY` | No | Default 200. After that, visitors get the plain summary. |

Only summary statistics are sent to the Claude API, never the rows of your file.

## Limits
- One number column at a time, at least 30 rows. Files up to 5 MB; the most recent 3,000 dates are used.
- The shaded range is twice the typical error in the test. It is a guide, not a guarantee.
- Percentage errors look huge when values are close to zero. Compare models by RMSE for that kind of data.
- One test period can be lucky or unlucky. Check important forecasts over several periods.
- The router's weights come from hand-written rules, not from learning.

## Layout
- `main.py`: the web service
- `models_runner.py`: the models and their shared test
- `smart_router.py`, `series_intelligence.py`: weighting and data features
- `drift_detector.py`, `causal.py`: change detection and driver tests
- `static/`: the landing page and dashboard
