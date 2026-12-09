"""Small, shared HTTP client for the Streamlit pages."""

import os

import requests


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class APIError(RuntimeError):
    """Raised when the API is unreachable or rejects a request."""


def _request(method, path, **kwargs):
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL}{path}",
            timeout=60,
            **kwargs,
        )
    except requests.RequestException as error:
        raise APIError(
            f"Could not reach the prediction API at {API_BASE_URL}. "
            "Start it with `uvicorn app.api:app --reload`."
        ) from error

    try:
        payload = response.json()
    except ValueError:
        payload = {}

    if not response.ok:
        detail = payload.get("detail", f"Request failed ({response.status_code}).")
        if isinstance(detail, list):
            detail = "; ".join(item.get("msg", str(item)) for item in detail)
        raise APIError(str(detail))
    return payload


def get_items():
    return _request("GET", "/items")["items"]


def get_model_info():
    return _request("GET", "/model-info")


def predict_one(item, prediction_date):
    return _request(
        "POST",
        "/predict",
        json={"item": item, "date": prediction_date.isoformat()},
    )


def predict_batch(file_bytes, filename="predictions.csv"):
    return _request(
        "POST",
        "/predict_batch",
        files={"file": (filename, file_bytes, "text/csv")},
    )
