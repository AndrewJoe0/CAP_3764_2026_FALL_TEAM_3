"""Forecasting baselines and per-item evaluation (addresses 2nd-submission feedback).

Run from the repository root:

    python -m src.baselines_and_by_item

It compares the Random Forest with two simple forecasting baselines on the same
time split used everywhere else (train < 2024-01-01, test >= 2024-01-01):

* naive            - predicts each item's LAST training price for every test month
* seasonal naive   - predicts the price of the same item in the same calendar month
                     of the LAST training year (falls back to naive if missing)

It also reports RMSE and MAE per item, saved to reports/by_item_metrics.csv.
"""
import numpy as np
import pandas as pd

from src.evaluation import evaluate_regression
from src.preprocessing import time_split
from src.train_model import (CUTOFF_DATE, FEATURES, ROOT, build_pipeline,
                             load_dataset)


def naive_predictions(train, test):
    """Last observed training price per item."""
    last = train.sort_values("date").groupby("item", observed=True)["price"].last()
    return test["item"].astype(str).map(last.rename(index=str)).to_numpy()


def seasonal_naive_predictions(train, test):
    """Same month of the last training year, else the last training price."""
    train = train.sort_values("date").copy()
    train["item"] = train["item"].astype(str)
    train["month"] = train["date"].dt.month
    last_year = train.groupby(["item", "month"])["price"].last()
    fallback = train.groupby("item")["price"].last()
    items = test["item"].astype(str)
    months = test["date"].dt.month
    preds = [last_year.get((i, m), fallback.get(i, np.nan)) for i, m in zip(items, months)]
    return np.array(preds, dtype=float)


def main():
    df = load_dataset()
    train, test = time_split(df, CUTOFF_DATE)
    y = test["price"].to_numpy()

    model = build_pipeline()
    model.fit(train[FEATURES], train["price"])
    rf_pred = model.predict(test[FEATURES])

    preds = {
        "Naive (last price)": naive_predictions(train, test),
        "Seasonal naive": seasonal_naive_predictions(train, test),
        "Random Forest": rf_pred,
    }
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, **evaluate_regression(y, p)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    out = test[["item", "date", "price"]].copy()
    out["item"] = out["item"].astype(str)
    out["rf"] = rf_pred
    out["naive"] = preds["Naive (last price)"]
    by_item = out.groupby("item").apply(
        lambda g: pd.Series({
            "n_test_rows": len(g),
            "rf_rmse": np.sqrt(np.mean((g.price - g.rf) ** 2)),
            "rf_mae": np.mean(np.abs(g.price - g.rf)),
            "naive_rmse": np.sqrt(np.mean((g.price - g.naive) ** 2)),
            "naive_mae": np.mean(np.abs(g.price - g.naive)),
            "mean_price": g.price.mean(),
        }),
        include_groups=False,
    ).reset_index()
    by_item["rf_beats_naive"] = by_item.rf_rmse < by_item.naive_rmse
    by_item = by_item.sort_values("rf_rmse", ascending=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    by_item.to_csv(ROOT / "reports" / "by_item_metrics.csv", index=False)
    print("\nWorst 8 items by RF RMSE:")
    print(by_item.head(8).round(3).to_string(index=False))
    print("\nBest 5 items by RF RMSE:")
    print(by_item.tail(5).round(3).to_string(index=False))
    print(f"\nRF beats naive on {int(by_item.rf_beats_naive.sum())} of {len(by_item)} items")


if __name__ == "__main__":
    main()
