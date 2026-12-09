"""Batch prediction page using the FastAPI CSV-upload endpoint."""

import io

import pandas as pd
import streamlit as st

import sys
from pathlib import Path

# Make the repo root importable so `from app...` works with `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.api_client import APIError, get_items, predict_batch


st.title("Batch predictions")
st.write("Upload a CSV with `item` and `date` columns. Use exact item names from the API.")

try:
    item_names = get_items()
except APIError as error:
    st.error(str(error))
    st.stop()

example = pd.DataFrame(
    {
        "item": item_names[:2] if len(item_names) >= 2 else item_names,
        "date": ["2026-08-01", "2026-09-01"][: min(2, len(item_names))],
    }
)
st.download_button(
    "Download example CSV",
    data=example.to_csv(index=False).encode("utf-8"),
    file_name="example_predictions.csv",
    mime="text/csv",
)

uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is not None:
    file_bytes = uploaded.getvalue()
    try:
        preview = pd.read_csv(io.BytesIO(file_bytes))
        st.subheader("Input preview")
        st.dataframe(preview.head(10), use_container_width=True)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(
            "Could not preview this CSV. Check its format and quote item names that contain commas. "
            f"Details: {error}"
        )

    if st.button("Predict all rows", type="primary"):
        try:
            result = predict_batch(file_bytes, uploaded.name)
            predictions = pd.DataFrame(result["predictions"])
            st.success(f"Predicted {result['n_rows']:,} rows.")
            if result.get("warning"):
                st.warning(result["warning"])
            st.dataframe(predictions, use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                data=predictions.to_csv(index=False).encode("utf-8"),
                file_name="price_predictions.csv",
                mime="text/csv",
            )
        except APIError as error:
            st.error(str(error))
