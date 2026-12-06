"""Turn the raw transaction file into clean purchase lines.

Steps
1. load the raw CSV with the right types
2. drop exact duplicate rows
3. drop non-product lines (postage, fees, adjustments, gift vouchers)
4. net every cancellation against the purchase(s) it cancels
5. keep valid purchases with a CustomerID and compute Sales
"""

from dataclasses import dataclass, field

import pandas as pd

from .config import GIFT_VOUCHER_PREFIX, NON_PRODUCT_CODES


@dataclass
class CleaningReport:
    """Row counts and values removed at each step, for documentation."""

    steps: dict = field(default_factory=dict)

    def add(self, name, value):
        self.steps[name] = value

    def to_frame(self):
        return pd.DataFrame({"Step": list(self.steps), "Value": list(self.steps.values())})


def load_raw(path) -> pd.DataFrame:
    """Read the raw file. Codes stay as text because they contain letters (C536379, 85123A)."""
    df = pd.read_csv(path, encoding="latin1", dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    return df


def is_non_product(stock_code: pd.Series) -> pd.Series:
    code = stock_code.str.upper()
    return code.isin(NON_PRODUCT_CODES) | code.str.startswith(GIFT_VOUCHER_PREFIX)


def net_cancellations(purchases: pd.DataFrame, cancellations: pd.DataFrame):
    """Reduce purchase quantities by the cancellations that refer to them.

    A cancellation is matched to earlier purchases of the same product by the same customer.
    A purchase with exactly the cancelled quantity is preferred (the usual case: the whole
    line was cancelled); otherwise the quantity is taken from the most recent purchases first.

    Returns the purchases with a `NetQuantity` column, plus (matched, unmatched) counts.
    Unmatched cancellations normally refer to orders placed before the data starts.
    """
    remaining = purchases["Quantity"].to_dict()
    dates = purchases["InvoiceDate"].to_dict()

    lookup = {
        key: list(idx)
        for key, idx in purchases.sort_values("InvoiceDate")
        .groupby(["CustomerID", "StockCode"])
        .groups.items()
    }

    matched = unmatched = 0
    for cancel in cancellations.sort_values("InvoiceDate").itertuples(index=False):
        qty = -cancel.Quantity
        candidates = [
            i
            for i in lookup.get((cancel.CustomerID, cancel.StockCode), [])
            if dates[i] <= cancel.InvoiceDate and remaining[i] > 0
        ]
        if not candidates:
            unmatched += 1
            continue

        exact = [i for i in candidates if remaining[i] == qty]
        for i in [exact[-1]] if exact else candidates[::-1]:
            taken = min(qty, remaining[i])
            remaining[i] -= taken
            qty -= taken
            if qty == 0:
                break
        matched += 1

    out = purchases.copy()
    out["NetQuantity"] = pd.Series(remaining)
    return out, matched, unmatched


def clean_transactions(raw: pd.DataFrame, report: CleaningReport | None = None) -> pd.DataFrame:
    """Full cleaning pipeline. Returns one row per (net) purchase line with Sales."""
    report = report or CleaningReport()
    df = raw.copy()
    report.add("Raw rows", len(df))

    df = df.drop_duplicates()
    report.add("After removing exact duplicates", len(df))

    non_product = is_non_product(df["StockCode"])
    report.add("Non-product rows removed", int(non_product.sum()))
    df = df[~non_product]

    # Customer analysis needs a CustomerID
    report.add("Rows without CustomerID removed", int(df["CustomerID"].isna().sum()))
    df = df[df["CustomerID"].notna()].copy()
    df["CustomerID"] = df["CustomerID"].astype(int)

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancellations = df[is_cancel]
    purchases = df[~is_cancel & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    report.add("Purchase rows", len(purchases))
    report.add("Cancellation rows", len(cancellations))

    purchases, matched, unmatched = net_cancellations(purchases, cancellations)
    cancelled_value = ((purchases["Quantity"] - purchases["NetQuantity"]) * purchases["UnitPrice"]).sum()
    report.add("Cancellations matched to a purchase", matched)
    report.add("Cancellations with no earlier purchase", unmatched)
    report.add("Value of cancelled purchases removed (£)", round(float(cancelled_value), 2))

    purchases = purchases[purchases["NetQuantity"] > 0].copy()
    purchases["Quantity"] = purchases["NetQuantity"]
    purchases = purchases.drop(columns="NetQuantity")
    purchases["Sales"] = purchases["Quantity"] * purchases["UnitPrice"]

    report.add("Clean purchase rows", len(purchases))
    report.add("Customers", purchases["CustomerID"].nunique())
    report.add("Orders", purchases["InvoiceNo"].nunique())
    report.add("Revenue (£)", round(float(purchases["Sales"].sum()), 2))
    return purchases.reset_index(drop=True)
