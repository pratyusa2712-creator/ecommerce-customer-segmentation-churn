"""Customer-level features and churn labels built around a snapshot date.

Only transactions strictly before the snapshot are used for features; the churn label
looks only at the window after it. This keeps future information out of the features.
"""

import pandas as pd

from .config import CHURN_WINDOW_DAYS


def customer_features(transactions: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """One row per customer who bought before `snapshot`."""
    history = transactions[transactions["InvoiceDate"] < snapshot]

    c = (
        history.groupby("CustomerID")
        .agg(
            FirstPurchase=("InvoiceDate", "min"),
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),   # number of orders
            Monetary=("Sales", "sum"),            # total spend
            TotalQuantity=("Quantity", "sum"),    # total items
            TotalLines=("InvoiceNo", "size"),     # product lines across all orders
        )
        .reset_index()
    )

    c["Recency"] = (snapshot - c["LastPurchase"]).dt.days
    c["TenureDays"] = (snapshot - c["FirstPurchase"]).dt.days
    c["AvgOrderValue"] = c["Monetary"] / c["Frequency"]
    c["AvgItemsPerOrder"] = c["TotalQuantity"] / c["Frequency"]
    return c


def derive_features(recency, frequency, monetary, total_quantity, total_lines, tenure_days) -> pd.DataFrame:
    """Build a single feature row from basic facts (used by the app and tests)."""
    return pd.DataFrame(
        [
            {
                "Recency": recency,
                "Frequency": frequency,
                "Monetary": monetary,
                "TotalQuantity": total_quantity,
                "TotalLines": total_lines,
                "TenureDays": tenure_days,
                "AvgOrderValue": monetary / frequency,
                "AvgItemsPerOrder": total_quantity / frequency,
            }
        ]
    )


def churn_labels(transactions: pd.DataFrame, snapshot: pd.Timestamp, window_days: int = CHURN_WINDOW_DAYS) -> set:
    """Customers who DID buy in the window after the snapshot (i.e. did not churn)."""
    end = snapshot + pd.Timedelta(days=window_days)
    future = transactions[(transactions["InvoiceDate"] >= snapshot) & (transactions["InvoiceDate"] < end)]
    return set(future["CustomerID"].unique())


def build_dataset(transactions: pd.DataFrame, snapshot: pd.Timestamp, window_days: int = CHURN_WINDOW_DAYS) -> pd.DataFrame:
    """Features as of `snapshot` plus Churn = 1 if no purchase in the following window."""
    end = snapshot + pd.Timedelta(days=window_days)
    if end > transactions["InvoiceDate"].max() + pd.Timedelta(days=1):
        raise ValueError("The churn window runs past the end of the data.")
    data = customer_features(transactions, snapshot)
    returning = churn_labels(transactions, snapshot, window_days)
    data["Churn"] = (~data["CustomerID"].isin(returning)).astype(int)
    data["Snapshot"] = snapshot
    return data
