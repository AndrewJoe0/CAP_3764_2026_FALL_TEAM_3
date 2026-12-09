
"""Batch prediction page using the FastAPI CSV-upload endpoint."""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.api_client import APIError, get_items, predict_batch

st.title("Batch predictions")
st.write(
    "Upload a CSV file to predict prices for multiple "
    "grocery and gas items."
)

try:
    item_names = get_items()
except APIError as error:
    st.error(str(error))
    st.stop()

# CSV instructions and valid item search
st.subheader("CSV requirements")
st.markdown(
    """
    - Include an `item` column with exact item names.
    - Include a `date` column in YYYY-MM-DD format.
    - Quote item names that contain commas.
    """
)

with st.expander("Search valid item names"):
    search = st.text_input("Search for an item")

    matching_items = [
        item for item in item_names
        if search.lower() in item.lower()
    ]

    st.caption(f"{len(matching_items)} matching items")
    st.dataframe(
        pd.DataFrame({"item": matching_items}),
        hide_index=True
    )

# Downloadable example
example = pd.DataFrame({
    "item": item_names[:2],
    "date": ["2026-08-01", "2026-09-01"][:len(item_names[:2])]
})

st.download_button(
    "Download example CSV",
    data=example.to_csv(index=False).encode("utf-8"),
    file_name="example_predictions.csv",
    mime="text/csv"
)

st.divider()

uploaded = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded is None:
    st.session_state.pop("batch_result", None)
    st.session_state.pop("batch_file", None)
    st.info("Upload a CSV file to begin.")
    st.stop()

file_bytes = uploaded.getvalue()
file_key = (uploaded.name, file_bytes)

# Reset results when a new file is uploaded
if st.session_state.get("batch_file") != file_key:
    st.session_state["batch_file"] = file_key
    st.session_state.pop("batch_result", None)

# Validate CSV before sending it to the API
try:
    preview = pd.read_csv(io.BytesIO(file_bytes))
except pd.errors.EmptyDataError:
    st.error("The uploaded CSV file is empty.")
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Invalid CSV format: {error}")
    st.stop()

columns = {
    str(column).strip().lower()
    for column in preview.columns
}

missing = {"item", "date"} - columns

if missing:
    st.error(f"Missing required columns: {', '.join(sorted(missing))}")
    st.stop()

if preview.empty:
    st.error("The CSV contains no prediction rows.")
    st.stop()

st.subheader("Input preview")
st.caption(f"{len(preview):,} rows uploaded")
st.dataframe(preview.head(10), hide_index=True)

# Generate predictions
if st.button("Predict all rows", type="primary"):
    st.session_state.pop("batch_result", None)

    try:
        with st.spinner("Generating price predictions..."):
            result = predict_batch(file_bytes, uploaded.name)

        st.session_state["batch_result"] = result

    except APIError as error:
        st.error(str(error))

# Preserve results across Streamlit reruns
result = st.session_state.get("batch_result")

if result is not None:
    predictions = pd.DataFrame(result["predictions"])

    st.success(f"Predicted {result['n_rows']:,} rows.")

    if result.get("warning"):
        st.warning(result["warning"])

    st.subheader("Prediction results")

    st.metric("Total predictions", result["n_rows"])

    st.dataframe(
        predictions,
        hide_index=True,
        column_config={
            "predicted_price": st.column_config.NumberColumn(
                "Predicted Price ($)",
                format="$%.3f"
            )
        }
    )

    st.download_button(
        "Download predictions CSV",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name="price_predictions.csv",
        mime="text/csv"
    )
