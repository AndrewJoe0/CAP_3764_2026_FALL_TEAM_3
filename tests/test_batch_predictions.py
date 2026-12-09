
"""Integration tests for the batch prediction API."""

import csv
import io
import unittest

from app.api_client import APIError, get_items, predict_batch


class TestBatchPredictions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.items = get_items()

    def make_csv(self, rows):
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["item", "date"])
        writer.writerows(rows)
        return buffer.getvalue().encode("utf-8")

    def test_valid_predictions(self):
        data = self.make_csv([
            [self.items[0], "2026-07-01"],
            [self.items[1], "2026-07-01"]
        ])

        result = predict_batch(data)

        self.assertEqual(result["n_rows"], 2)
        self.assertEqual(len(result["predictions"]), 2)

        for prediction in result["predictions"]:
            self.assertGreater(prediction["predicted_price"], 0)

    def test_unknown_item(self):
        data = self.make_csv([
            ["Fake Item", "2026-07-01"]
        ])

        with self.assertRaises(APIError):
            predict_batch(data)

    def test_invalid_date(self):
        data = self.make_csv([
            [self.items[0], "invalid-date"]
        ])

        with self.assertRaises(APIError):
            predict_batch(data)

    def test_missing_columns(self):
        data = b"item\nExample Item\n"

        with self.assertRaises(APIError):
            predict_batch(data)

    def test_empty_file(self):
        with self.assertRaises(APIError):
            predict_batch(b"")

    def test_future_date_warning(self):
        data = self.make_csv([
            [self.items[0], "2030-01-01"]
        ])

        result = predict_batch(data)

        self.assertTrue(result.get("warning"))


if __name__ == "__main__":
    unittest.main()
