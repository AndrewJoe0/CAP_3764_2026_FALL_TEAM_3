# US Cost-of-Living Tracker: Grocery and Gas Prices

## Topic

Tracking U.S. cost-of-living pressure through monthly grocery and gas prices (2015–2026).

## Dataset

- Source: Kaggle (built from U.S. Bureau of Labor Statistics Average Price Data)
- ~8,869 rows, monthly observations, 74 items across 12 categories (groceries + gasoline)
- Variables: date, year, month, item, unit, category, price, series_id

## Problem

Regression problem: predicting item price based on item type and date.

## Setup

1. Clone this repo
2. Create the environment: `conda env create -f team3-grocery-gas-env.yml`
3. Activate it: `conda activate team3_grocery_gas`
4. Launch JupyterLab using `jupyter lab` and select the environment's kernel

## Folder structure

- `data/` — raw dataset (`us_average_prices_monthly.csv`)
- `notebooks/` — analysis notebooks (`data_collection.ipynb`, `02_eda.ipynb`, `03_linear_models.ipynb`, `04_tree_models.ipynb`) and `figures/` (report figures)
- `src/` — reusable Python code (data loading, cleaning, evaluation, model training, baselines)
- `app/` — FastAPI prediction service (`api.py`) and Streamlit web app (`streamlit_app.py`, `pages/`)
- `models/` — locally trained model artifacts (ignored by Git)
- `reports/` — final executive summary report (PDF) and per-item test metrics (`by_item_metrics.csv`)
- `team3-grocery-gas-env.yml` — version-pinned Conda environment specification

## Train the model and run the API

From the repository root, with the project environment active:

```bash
python -m src.train_model
uvicorn app.api:app --reload
```

The first command evaluates the model on the 2024+ holdout period, then trains and saves a final model using all available data. The model is stored at `models/rf_price_model.joblib` and is not committed. The API loads that file at startup, or trains it if it is missing. Open `http://127.0.0.1:8000/docs` to try the endpoints.

The service provides `GET /health`, `GET /items`, `GET /model-info`, `POST /predict`, and `POST /predict_batch` (CSV upload with `item` and `date` columns). Use the exact item names returned by `/items`.

## Run the Streamlit app

With the project environment active, open two terminals in the repository root. Start the API in the first terminal:

```bash
uvicorn app.api:app --reload
```

Start the user interface in the second terminal:

```bash
streamlit run app/streamlit_app.py
```

The browser opens the single-item prediction page. Use the **Batch predictions** page in the sidebar to upload a CSV containing `item` and `date` columns. Item names must match `/items` exactly; quote names containing commas. The interface sends requests to `http://127.0.0.1:8000` by default. Set `API_BASE_URL` to use a different API address.

## Baselines and per-item evaluation

```bash
python -m src.baselines_and_by_item
```

Compares the Random Forest with a naive (last training price) and a seasonal-naive forecast on the 2024+ test period and writes per-item RMSE/MAE to `reports/by_item_metrics.csv`. The naive forecast has the lowest overall error (RMSE 0.690 vs 0.788 for Random Forest); Random Forest beats it on 21 of 64 items.

## Batch Prediction Testing

The batch prediction interface supports CSV uploads, searchable item names, input validation, persistent prediction results, and downloadable CSV results.

### Automated Integration Tests

With the project Conda environment activated and the FastAPI server running, execute:

```bash
python -m unittest discover -s tests -v
```

The integration tests cover:

- Valid batch predictions
- Unknown item names
- Invalid dates
- Missing required columns
- Empty CSV files
- Future-date prediction warnings

All six integration tests passed.

Manual browser testing also confirmed successful CSV uploads, prediction table rendering, CSV downloads, searchable item names, persistent prediction results, and invalid input handling.