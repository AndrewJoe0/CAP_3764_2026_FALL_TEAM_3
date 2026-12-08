"""Train, save, load and use the Random Forest price model behind the web app.

Run from the repository root:

    python -m src.train_model

This trains the selected model (Random Forest from notebooks/04_tree_models.ipynb)
and saves it to models/rf_price_model.joblib. The FastAPI service calls
load_model(), which trains the model automatically if the file does not exist yet,
so the app also works on a fresh clone.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.evaluation import evaluate_regression
from src.preprocessing import clean_data, time_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "us_average_prices_monthly.csv"
MODEL_PATH = ROOT / "models" / "rf_price_model.joblib"

CUTOFF_DATE = "2024-01-01"   # same time-based split used in the notebooks
FEATURES = ["item", "year", "month"]

# Best hyperparameters found with GridSearchCV + TimeSeriesSplit in 04_tree_models.ipynb.
# random_state is fixed so every training run gives the same model.
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)


def make_features(items, dates):
    """Builds the model's input table from item names and dates.

    The model uses the item (text), the year and the month of the date.
    """
    dates = pd.to_datetime(pd.Series(list(dates)))
    return pd.DataFrame(
        {
            "item": [str(i) for i in items],
            "year": dates.dt.year.to_numpy(),
            "month": dates.dt.month.to_numpy(),
        }
    )[FEATURES]


def build_pipeline():
    """One-hot encodes the item, passes year and month through, then fits a Random Forest."""
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["item"]),
            ("num", "passthrough", ["year", "month"]),
        ]
    )
    return Pipeline([("prep", preprocess), ("model", RandomForestRegressor(**RF_PARAMS))])


def load_dataset():
    """Reads the project CSV and applies the shared cleaning function."""
    return clean_data(pd.read_csv(DATA_PATH))


def train_model(save=True):
    """Trains the model and returns a 'bundle' dictionary.

    Step 1: fit on the training period and score on the test period (the numbers
            reported in the Executive Summary Report).
    Step 2: refit on ALL available data, because the deployed app should use
            every observation we have.
    """
    df = load_dataset()
    train, test = time_split(df, CUTOFF_DATE)

    evaluation_model = build_pipeline()
    evaluation_model.fit(make_features(train["item"], train["date"]), train["price"])
    predictions = evaluation_model.predict(make_features(test["item"], test["date"]))
    metrics = {k: float(v) for k, v in evaluate_regression(test["price"], predictions).items()}

    final_model = build_pipeline()
    final_model.fit(make_features(df["item"], df["date"]), df["price"])

    bundle = {
        "pipeline": final_model,
        "items": sorted(df["item"].astype(str).unique()),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_date": df["date"].max().strftime("%Y-%m-%d"),
        "test_metrics": metrics,
        "cutoff_date": CUTOFF_DATE,
        "n_rows": int(len(df)),
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH, compress=3)
    return bundle


def load_model():
    """Loads the saved model, training (and saving) it first if it does not exist."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_model(save=True)


def predict_prices(bundle, items, dates):
    """Predicts prices for parallel lists of item names and dates.

    Raises ValueError if an item name is not one of the 74 known items.
    """
    items = [str(i) for i in items]
    unknown = sorted(set(items) - set(bundle["items"]))
    if unknown:
        raise ValueError(f"Unknown item(s): {unknown[:5]}")
    features = make_features(items, dates)
    return [float(p) for p in bundle["pipeline"].predict(features)]


if __name__ == "__main__":
    result = train_model(save=True)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Items: {len(result['items'])} | data: {result['first_date']} to {result['last_date']}")
    print("Test-period metrics (trained before", result["cutoff_date"] + "):")
    for name, value in result["test_metrics"].items():
        print(f"  {name}: {value:.4f}")
