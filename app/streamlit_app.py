"""Single-item prediction page for the grocery and gas price project."""

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import sys
from pathlib import Path

# Make the repo root importable so `from app...` works with `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api_client import APIError, get_items, get_model_info, predict_one


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "us_average_prices_monthly.csv"

st.set_page_config(page_title="Grocery & Gas Price Predictor", page_icon="🛒", layout="wide")
st.title("US Grocery & Gas Price Predictor")
st.write("Explore observed prices and estimate an item's average price for a selected month.")


@st.cache_data
def load_history():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


try:
    item_names = get_items()
    model_info = get_model_info()
except APIError as error:
    st.error(str(error))
    st.stop()

st.caption(
    f"Model data: {model_info['data_from']} to {model_info['data_to']} · "
    f"{model_info['n_items']} items · {model_info['n_rows']:,} observations"
)

left, right = st.columns([1, 1])
with left:
    selected_item = st.selectbox("Item", item_names)
    selected_date = st.date_input(
        "Prediction month",
        value=date(2026, 7, 1),
        min_value=date(2015, 1, 1),
        max_value=date(2035, 12, 31),
        help="The model uses the year and month; the day is ignored.",
    )
    prediction_date = date(selected_date.year, selected_date.month, 1)
    if st.button("Predict price", type="primary"):
        try:
            result = predict_one(selected_item, prediction_date)
            st.metric("Estimated monthly price", f"${result['predicted_price']:.3f}")
            st.caption(f"{result['item']} · {result['date']}")
            if result.get("warning"):
                st.warning(result["warning"])
        except APIError as error:
            st.error(str(error))

with right:
    st.subheader("Observed price history")
    try:
        history = load_history()
        item_history = history.loc[history["item"] == selected_item, ["date", "price"]]
        if item_history.empty:
            st.info("No historical observations are available for this item.")
        else:
            st.line_chart(item_history.set_index("date")["price"], y_label="Price ($)")
            st.caption("Observed monthly prices from the project dataset.")
    except (OSError, ValueError, KeyError) as error:
        st.info(f"Local price history could not be loaded: {error}")

with st.expander("About this estimate"):
    st.write(
        "The model uses item, year, and month. The source data ends in "
        f"{model_info['data_to']}; for later dates, tree models cannot extrapolate "
        "a rising or falling trend reliably. Treat future-month values as estimates, "
        "not official prices."
    )
