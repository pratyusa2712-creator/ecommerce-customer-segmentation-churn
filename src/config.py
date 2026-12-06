"""Project-wide paths and constants."""

from pathlib import Path

# Project root = the folder that contains src/
ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = ROOT / "data" / "raw" / "data.csv"
CLEAN_DATA = ROOT / "data" / "processed" / "transactions_clean.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
POWERBI_DIR = ROOT / "reports" / "powerbi"

RANDOM_STATE = 42

# A customer has churned if they make no purchase in this many days after the snapshot
CHURN_WINDOW_DAYS = 90

# Stock codes that are charges, fees or adjustments rather than products
NON_PRODUCT_CODES = {
    "POST",          # postage
    "DOT",           # dotcom postage
    "C2",            # carriage
    "M",             # manual adjustment
    "D",             # discount
    "S",             # samples
    "BANK CHARGES",  # bank charges
    "AMAZONFEE",     # Amazon fee
    "CRUK",          # CRUK commission
    "B",             # adjust bad debt
}
GIFT_VOUCHER_PREFIX = "GIFT_"

# Features used by the models
SEGMENT_FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "AvgItemsPerOrder"]
CHURN_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "TotalQuantity",
    "TotalLines",
    "AvgOrderValue",
    "AvgItemsPerOrder",
    "TenureDays",
]

# Churn risk bands (upper bounds of predicted probability)
RISK_BANDS = {"Low": 0.30, "Medium": 0.60, "High": 1.00}
