"""Basic checks for the shared code and saved models. Run with:  pytest -q"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.cleaning import is_non_product, net_cancellations
from src.features import customer_features, derive_features
from src.segments import name_segments

ROOT = Path(__file__).resolve().parents[1]


def _tx(rows):
    return pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]).assign(
        InvoiceDate=lambda d: pd.to_datetime(d["InvoiceDate"])
    )


def test_full_cancellation_removes_purchase():
    purchases = _tx([["1", "A", 10, "2011-01-01 10:00", 2.0, 1], ["2", "B", 5, "2011-01-02 10:00", 1.0, 1]])
    cancels = _tx([["C3", "A", -10, "2011-01-01 10:15", 2.0, 1]])
    out, matched, unmatched = net_cancellations(purchases, cancels)
    assert (matched, unmatched) == (1, 0)
    assert out["NetQuantity"].tolist() == [0, 5]


def test_partial_cancellation_reduces_most_recent_purchase():
    purchases = _tx([["1", "A", 10, "2011-01-01", 2.0, 1], ["2", "A", 10, "2011-02-01", 2.0, 1]])
    cancels = _tx([["C3", "A", -4, "2011-02-02", 2.0, 1]])
    out, _, _ = net_cancellations(purchases, cancels)
    assert out["NetQuantity"].tolist() == [10, 6]


def test_cancellation_before_any_purchase_is_unmatched():
    purchases = _tx([["1", "A", 10, "2011-03-01", 2.0, 1]])
    cancels = _tx([["C3", "A", -10, "2011-01-01", 2.0, 1]])
    _, matched, unmatched = net_cancellations(purchases, cancels)
    assert (matched, unmatched) == (0, 1)


def test_non_product_codes():
    codes = pd.Series(["POST", "85123A", "gift_0001_20", "M", "22423"])
    assert is_non_product(codes).tolist() == [True, False, True, True, False]


def test_customer_features_use_only_history():
    tx = _tx([["1", "A", 2, "2011-01-01", 5.0, 1], ["2", "A", 4, "2011-01-11", 5.0, 1], ["3", "A", 1, "2011-02-01", 5.0, 1]])
    tx["Sales"] = tx["Quantity"] * tx["UnitPrice"]
    f = customer_features(tx, pd.Timestamp("2011-01-21")).iloc[0]   # order 3 is after the snapshot
    assert f["Frequency"] == 2 and f["Monetary"] == 30.0
    assert f["Recency"] == 10 and f["TenureDays"] == 20
    assert f["AvgOrderValue"] == 15.0 and f["AvgItemsPerOrder"] == 3.0


def test_derive_features():
    f = derive_features(30, 5, 500.0, 300, 40, 180).iloc[0]
    assert f["AvgOrderValue"] == 100.0 and f["AvgItemsPerOrder"] == 60.0


def test_name_segments_by_rule():
    profile = pd.DataFrame(
        {"AvgFrequency": [1.5, 9.0, 2.5, 1.8], "AvgOrderValue": [110, 380, 850, 280]}, index=[0, 1, 2, 3]
    )
    assert name_segments(profile) == {
        0: "Low-Value Small Basket", 1: "Champions", 2: "Big-Basket Occasional", 3: "Mid-Value At-Risk"
    }


@pytest.mark.skipif(not (ROOT / "models" / "churn_model.joblib").exists(), reason="models not trained yet")
def test_saved_models_reproduce_exported_scores():
    seg = joblib.load(ROOT / "models" / "segmentation_model.joblib")
    churn = joblib.load(ROOT / "models" / "churn_model.joblib")
    scores = pd.read_csv(ROOT / "reports" / "powerbi" / "customer_scores.csv")
    prob = churn["model"].predict_proba(scores[churn["features"]])[:, 1]
    assert np.allclose(prob, scores["ChurnProbability"])
    clusters = seg["model"].predict(seg["scaler"].transform(np.log1p(scores[seg["features"]])))
    assert (pd.Series(clusters).map(seg["segment_map"]) == scores["Segment"]).all()
