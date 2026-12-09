"""FastAPI service that serves price predictions from the trained Random Forest.

Run from the repository root:

    uvicorn app.api:app --reload

Interactive docs (try the endpoints in the browser): http://127.0.0.1:8000/docs
"""
import io
import csv
from contextlib import asynccontextmanager
from datetime import date as Date

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.train_model import load_model, predict_prices

state = {}


@asynccontextmanager
async def lifespan(app):
    # The model is loaded once, when the server starts.
    state["bundle"] = load_model()
    yield
    state.clear()


app = FastAPI(
    title="US Grocery & Gas Price Predictor",
    description="Predicts the average U.S. price of an item for a given month "
    "(Random Forest trained on BLS Average Price Data, 2015-2026).",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    item: str = Field(..., examples=["Eggs, grade A, large, per doz."])
    date: Date = Field(..., examples=["2026-09-01"])


def _warning_for(bundle, dates):
    """The model cannot extrapolate: dates after the data ends are treated like the latest year."""
    last = pd.to_datetime(bundle["last_date"])
    if any(pd.to_datetime(d) > last for d in dates):
        return (
            f"Some dates are after the last month in the data ({bundle['last_date']}). "
            "Tree-based models cannot extrapolate, so these predictions reflect the most "
            "recent patterns and may understate prices in a rising market."
        )
    return None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/items")
def items():
    """List of item names the model knows (use these exact names)."""
    return {"items": state["bundle"]["items"]}


@app.get("/model-info")
def model_info():
    """Basic facts about the deployed model."""
    b = state["bundle"]
    return {
        "model": "RandomForestRegressor (n_estimators=300, random_state=42)",
        "features": ["item", "year", "month"],
        "n_items": len(b["items"]),
        "data_from": b["first_date"],
        "data_to": b["last_date"],
        "n_rows": b["n_rows"],
        "test_period_start": b["cutoff_date"],
        "test_metrics": b["test_metrics"],
    }


@app.post("/predict")
def predict(request: PredictRequest):
    """Predict the price of one item in the month of the given date."""
    bundle = state["bundle"]
    try:
        price = predict_prices(bundle, [request.item], [request.date])[0]
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return {
        "item": request.item,
        "date": request.date.isoformat(),
        "predicted_price": round(price, 3),
        "warning": _warning_for(bundle, [request.date]),
    }


@app.post("/predict_batch")
async def predict_batch(file: UploadFile = File(...)):
    """Predict many prices at once from a CSV file with 'item' and 'date' columns."""
    bundle = state["bundle"]
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text))
        headers = next(reader, None)
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(status_code=422, detail="Could not read the file as a CSV.")
    if not headers:
        raise HTTPException(status_code=422, detail="The CSV is empty or has no header row.")
    normalized = [str(column).strip().lower() for column in headers]
    if len(set(normalized)) != len(normalized):
        raise HTTPException(status_code=422, detail="The CSV has duplicate column names.")
    missing = {"item", "date"} - set(normalized)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing column(s): {sorted(missing)}. The CSV needs 'item' and 'date'.",
        )
    rows = []
    row_numbers = []
    malformed_rows = []
    try:
        for row in reader:
            row_number = reader.line_num
            if not row or all(not str(value).strip() for value in row):
                continue
            if len(row) != len(headers):
                malformed_rows.append(row_number)
                continue
            rows.append(row)
            row_numbers.append(row_number)
    except csv.Error:
        raise HTTPException(status_code=422, detail="Could not read the file as a CSV.")
    if malformed_rows:
        raise HTTPException(
            status_code=422,
            detail=(f"Malformed CSV row(s): {malformed_rows[:10]}. "
                    "Quote item names that contain commas."),
        )
    if not rows:
        raise HTTPException(status_code=422, detail="The CSV has no rows.")
    table = pd.DataFrame(rows, columns=normalized)
    table.index = row_numbers

    parsed_dates = pd.to_datetime(table["date"], errors="coerce")
    bad_dates = [int(i) for i in table.index[parsed_dates.isna()]]
    if bad_dates:
        raise HTTPException(
            status_code=422, detail=f"Invalid date in CSV row(s): {bad_dates[:10]}"
        )
    known = set(bundle["items"])
    bad_items = [int(i) for i, name in zip(table.index, table["item"]) if str(name) not in known]
    if bad_items:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown item name in CSV row(s): {bad_items[:10]}. See GET /items for valid names.",
        )

    prices = predict_prices(bundle, table["item"], parsed_dates)
    predictions = [
        {"item": str(i), "date": d.strftime("%Y-%m-%d"), "predicted_price": round(p, 3)}
        for i, d, p in zip(table["item"], parsed_dates, prices)
    ]
    return {
        "n_rows": len(predictions),
        "predictions": predictions,
        "warning": _warning_for(bundle, list(parsed_dates)),
    }
