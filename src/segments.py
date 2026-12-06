"""Segmentation helpers: preprocessing, rule-based naming and scoring."""

import numpy as np
import pandas as pd

SEGMENT_DESCRIPTIONS = {
    "Champions": (
        "Frequent, recent, high-spending customers.",
        "Reward loyalty: early access, loyalty points, referral offers.",
    ),
    "Big-Basket Occasional": (
        "Order rarely, but each order is large.",
        "Account-style outreach and reminders timed to their buying cycle.",
    ),
    "Mid-Value At-Risk": (
        "Mid-sized orders, few repeat purchases.",
        "Win-back offers before the Q4 peak: the largest group worth saving.",
    ),
    "Low-Value Small Basket": (
        "Small orders and low total spend.",
        "Low-cost automated reactivation only (email, small discount).",
    ),
}


def name_segments(profile: pd.DataFrame) -> dict:
    """Name 4 clusters from their average behaviour instead of hard-coding cluster numbers.

    `profile` is indexed by cluster and has AvgFrequency and AvgOrderValue columns.
    - Champions: highest order frequency
    - Big-Basket Occasional: highest average order value among the rest
    - Mid-Value At-Risk / Low-Value Small Basket: the remaining two, by average order value
    """
    if len(profile) != 4:
        raise ValueError("Naming rules are defined for exactly 4 clusters.")
    names = {}
    names[profile["AvgFrequency"].idxmax()] = "Champions"
    rest = profile.drop(index=list(names))
    names[rest["AvgOrderValue"].idxmax()] = "Big-Basket Occasional"
    rest = profile.drop(index=list(names))
    names[rest["AvgOrderValue"].idxmax()] = "Mid-Value At-Risk"
    names[rest["AvgOrderValue"].idxmin()] = "Low-Value Small Basket"
    return {int(k): v for k, v in sorted(names.items())}


def predict_segment(model_bundle: dict, features: pd.DataFrame) -> pd.Series:
    """Apply log1p + the fitted scaler + K-Means, return segment names."""
    X = np.log1p(features[model_bundle["features"]])
    clusters = model_bundle["model"].predict(model_bundle["scaler"].transform(X))
    return pd.Series(clusters, index=features.index).map(model_bundle["segment_map"])
