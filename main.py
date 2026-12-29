"""ForecastIQ: upload a CSV with dates and numbers, get tested forecasts."""
import io
import json
import logging
import os
from datetime import date
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from causal import predictive_links
from drift_detector import detect_drift
from models_runner import BASELINE, holdout_size, run_all_models
from series_intelligence import analyze_series
from smart_router import blend_forecasts, route_models
from utils_data import calculate_stats, prepare_chart_data, process_csv, read_csv

log = logging.getLogger("forecastiq")
STATIC = Path(__file__).parent / "static"
MAX_BYTES = 5 * 1024 * 1024
MIN_ROWS = 30
usage, usage_lock = {"day": None, "count": 0}, Lock()

app = FastAPI(title="ForecastIQ", version="3.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(ValueError)
def bad_input(request: Request, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(HTTPException)
def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


def read_upload(file):
    contents = file.file.read(MAX_BYTES + 1)
    if len(contents) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 5 MB.")
    return contents


def load(file, date_col=None, value_col=None):
    df, date_col, value_col = process_csv(read_upload(file), date_col, value_col)
    if len(df) < MIN_ROWS:
        raise ValueError(f"At least {MIN_ROWS} dated rows are needed. This file has {len(df)}.")
    return df, date_col, value_col


def route(intelligence):
    weights, explanation, model = route_models(intelligence)
    return {"weights": weights, "explanation": explanation, "recommended_primary": model}


def plain_summary(stats, results):
    scored = {k: v["mape"] for k, v in results.items() if v.get("mape") is not None}
    text = f"The series has {'an upward' if stats['trend'] == 'Upward' else 'a downward' if stats['trend'] == 'Downward' else 'no clear'} trend, and its latest value is {stats['current']:,}."
    base = scored.pop(BASELINE, None)
    if scored:
        best = min(scored, key=scored.get)
        text += f" On held-out data, {best} had the lowest error at {scored[best]}%."
        if base is not None and base <= scored[best]:
            text += f" Simply repeating the last value did as well or better ({base}%), so the models add little here."
        elif base is not None:
            text += f" Simply repeating the last value gave {base}%."
    return text


def ai_summary_allowed():
    """Cap paid summaries per day, because anyone can use the public demo."""
    today = date.today()
    with usage_lock:
        if usage["day"] != today:
            usage.update(day=today, count=0)
        if usage["count"] >= int(os.getenv("AI_SUMMARIES_PER_DAY", "200")):
            return False
        usage["count"] += 1
        return True


def summarise(stats, results, intelligence):
    """Return a short summary, and whether Claude wrote it."""
    plain = plain_summary(stats, results)
    if not os.getenv("ANTHROPIC_API_KEY") or not ai_summary_allowed():
        return plain, False
    try:
        import anthropic

        errors = {k: v["mape"] for k, v in results.items() if v.get("mape") is not None}
        reply = anthropic.Anthropic(timeout=20, max_retries=1).messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
            max_tokens=1000,  # includes the model's brief thinking
            output_config={"effort": "low"},
            system=("You explain forecasts to people without a statistics background. Reply with three short, plain "
                    "sentences and nothing else: no headings, lists or markdown. Use only the numbers you are given. "
                    "The baseline means repeating the last value. If it beats the models, say so clearly."),
            messages=[{"role": "user", "content": (
                f"Statistics: {json.dumps(stats)}\n"
                f"Test error in percent, lower is better: {json.dumps(errors)}\n"
                f"Seasonal cycle in rows: {intelligence.get('dominant_period_days')}")}])
        text = " ".join(block.text for block in reply.content if block.type == "text").strip()
        return (text, True) if text and reply.stop_reason == "end_turn" else (plain, False)
    except Exception:
        log.exception("AI summary failed")
        return plain, False


@app.get("/")
def landing():
    return FileResponse(STATIC / "landing.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    df, date_col, value_col = load(file)
    preview = df.head(20).assign(**{date_col: df[date_col].dt.strftime("%Y-%m-%d")})
    return {"preview": preview.to_dict("records"), "columns": list(df.columns), "rows": len(df),
            "date_col": date_col, "value_col": value_col}


@app.post("/analyze")
def analyze(file: UploadFile = File(...), date_col: str = Form(None), value_col: str = Form(None),
            forecast_days: int = Form(30, ge=1, le=90)):
    df, date_col, value_col = load(file, date_col, value_col)
    intelligence = analyze_series(df[value_col])
    routing = route(intelligence)
    results = run_all_models(df, date_col, value_col, forecast_days)
    actual = df[value_col].to_numpy()[-holdout_size(len(df), forecast_days):]
    ensemble = blend_forecasts(results, routing["weights"], actual)
    if ensemble:
        results["Ensemble"] = ensemble
    stats = calculate_stats(df[value_col])
    summary, by_ai = summarise(stats, results, intelligence)
    return {
        "forecasts": results, "chart_data": prepare_chart_data(df, date_col, value_col, results), "stats": stats,
        "summary": summary, "summary_by_ai": by_ai, "drift": detect_drift(df[value_col]),
        "intelligence": intelligence, "routing": routing, "test_rows": len(actual),
    }


@app.post("/drivers")
def drivers(file: UploadFile = File(...), target_col: str = Form(...), driver_cols: str = Form(...)):
    df = read_csv(read_upload(file))
    names = [c.strip() for c in driver_cols.split(",")]
    missing = [c for c in [target_col, *names] if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c])]
    if missing:
        raise ValueError(f"These need to be number columns in the file: {', '.join(missing)}")
    return {"target": target_col, "links": predictive_links(df, target_col, names)}


@app.post("/download")
def download(forecasts: str = Form(..., max_length=2_000_000), model_name: str = Form("all")):
    try:
        data = json.loads(forecasts)
        chosen = {k: v for k, v in data.items() if v.get("status") == "success" and model_name in ("all", k)}
        table = pd.DataFrame({"Date": next(iter(chosen.values()))["dates"],
                              **{f"{k}_forecast": [float(x) for x in v["forecast"]] for k, v in chosen.items()}})
    except (StopIteration, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("There is no forecast to download.") from exc
    out = io.StringIO()
    table.to_csv(out, index=False)
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="forecast.csv"'})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
