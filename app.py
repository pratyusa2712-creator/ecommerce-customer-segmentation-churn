"""
E-commerce Customer Segmentation & Churn Prediction - Streamlit app

Uses the models saved by notebooks 03 and 04 and the shared code in src/.
Run locally:  streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.features import derive_features
from src.segments import SEGMENT_DESCRIPTIONS, predict_segment

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
TABLES = ROOT / "reports" / "powerbi"

st.set_page_config(page_title="Customer Segmentation & Churn Prediction", page_icon="🛒", layout="wide")


@st.cache_resource
def load_models():
    return joblib.load(MODELS / "segmentation_model.joblib"), joblib.load(MODELS / "churn_model.joblib")


@st.cache_data
def load_tables():
    return {
        "scores": pd.read_csv(TABLES / "customer_scores.csv"),
        "profiles": pd.read_csv(TABLES / "segment_profiles.csv"),
        "test": pd.read_csv(TABLES / "churn_test_results.csv"),
        "cv": pd.read_csv(TABLES / "churn_cv_results.csv"),
        "importance": pd.read_csv(TABLES / "churn_feature_importance.csv"),
    }


seg_model, churn_model = load_models()
tables = load_tables()
RISK_BANDS = churn_model["risk_bands"]


def risk_band(p):
    for band, upper in RISK_BANDS.items():
        if p <= upper:
            return band
    return list(RISK_BANDS)[-1]


def score(features: pd.DataFrame):
    segment = predict_segment(seg_model, features).iloc[0]
    prob = float(churn_model["model"].predict_proba(features[churn_model["features"]])[0, 1])
    return segment, prob, risk_band(prob)


def show_result(features: pd.DataFrame):
    segment, prob, band = score(features)
    c1, c2, c3 = st.columns(3)
    c1.metric("Customer segment", segment)
    c2.metric(f"Churn probability (next {churn_model['churn_window_days']} days)", f"{prob:.0%}")
    c3.metric("Risk band", band)
    st.progress(min(max(prob, 0.0), 1.0))
    about, action = SEGMENT_DESCRIPTIONS.get(segment, ("", ""))
    st.markdown(f"**Who they are:** {about}  \n**Suggested action:** {action}")


# ------------------------------------------------------------------ header
st.title("🛒 E-commerce Customer Segmentation & Churn Prediction")
m = churn_model["out_of_time_metrics"]
st.caption(
    "Segments customers of a UK online gift retailer (UCI Online Retail data, Dec 2010 – Dec 2011) and predicts "
    f"who will make no purchase in the next {churn_model['churn_window_days']} days. "
    f"Churn model: {churn_model['model_name']}. Validated at ROC-AUC {m['ROC-AUC']:.2f} on a later time period it had "
    "not seen, then retrained on the most recent data."
)

tab_score, tab_lookup, tab_segments, tab_model = st.tabs(
    ["Score a customer", "Look up a customer", "Segments", "Model performance"]
)

# ------------------------------------------------------------------ score a customer
PRESETS = {
    "Custom": dict(recency=30, frequency=5, monetary=1500.0, total_quantity=900, total_lines=80, tenure=200),
    "Loyal regular": dict(recency=7, frequency=12, monetary=4500.0, total_quantity=2800, total_lines=260, tenure=300),
    "Big occasional buyer": dict(recency=60, frequency=2, monetary=1800.0, total_quantity=1200, total_lines=40, tenure=150),
    "One-off small buyer": dict(recency=150, frequency=1, monetary=110.0, total_quantity=45, total_lines=12, tenure=150),
}

with tab_score:
    st.subheader("Enter a customer's purchase history")
    preset = st.selectbox("Start from an example", list(PRESETS))
    p = PRESETS[preset]
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Days since last purchase", 0, 400, p["recency"], key=f"r-{preset}")
    frequency = c2.number_input("Number of orders", 1, 500, p["frequency"], key=f"f-{preset}")
    monetary = c3.number_input("Total spend (£)", 1.0, 500000.0, p["monetary"], step=50.0, key=f"m-{preset}")
    total_quantity = c1.number_input("Total items bought", 1, 200000, p["total_quantity"], key=f"q-{preset}")
    total_lines = c2.number_input(
        "Total product lines", 1, 10000, p["total_lines"], key=f"l-{preset}",
        help="One line = one product on one order. An order with 3 different products counts as 3 lines.",
    )
    tenure = c3.number_input("Days since first purchase", 0, 400, p["tenure"], key=f"t-{preset}")

    problems = []
    if tenure < recency:
        problems.append("Days since first purchase can't be less than days since last purchase.")
    if total_lines < frequency:
        problems.append("Every order has at least one product line, so lines must be at least the number of orders.")
    if total_quantity < total_lines:
        problems.append("Every product line has at least one item, so items must be at least the number of lines.")

    if problems:
        for msg in problems:
            st.warning(msg)
    else:
        st.caption(f"Calculated: average order value £{monetary / frequency:,.2f} · {total_quantity / frequency:,.1f} items per order")
        show_result(derive_features(recency, frequency, monetary, total_quantity, total_lines, tenure))

# ------------------------------------------------------------------ look up
with tab_lookup:
    scores = tables["scores"]
    st.subheader("Customers scored as of 10 Dec 2011 (end of the data)")
    left, right = st.columns([1, 2])
    band_filter = left.multiselect("Risk band", list(RISK_BANDS), default=list(RISK_BANDS))
    seg_filter = right.multiselect("Segment", sorted(scores["Segment"].unique()), default=sorted(scores["Segment"].unique()))
    view = scores[scores["RiskBand"].isin(band_filter) & scores["Segment"].isin(seg_filter)]
    st.caption(f"{len(view):,} customers")
    st.dataframe(
        view[["CustomerID", "Segment", "RiskBand", "ChurnProbability", "Recency", "Frequency", "Monetary"]]
        .sort_values("ChurnProbability", ascending=False)
        .round({"ChurnProbability": 3, "Monetary": 2}),
        width="stretch", hide_index=True, height=320,
    )
    cid = st.selectbox("Customer ID", scores["CustomerID"].sort_values().tolist())
    row = scores[scores["CustomerID"] == cid].iloc[0]
    show_result(derive_features(row["Recency"], row["Frequency"], row["Monetary"],
                                row["TotalQuantity"], row["TotalLines"], row["TenureDays"]))

# ------------------------------------------------------------------ segments
with tab_segments:
    prof = tables["profiles"].set_index("Segment")
    st.subheader("Segment profiles (customers as of 11 Sep 2011, churn measured over the next 90 days)")
    show = prof[["Customers", "AvgRecency", "AvgFrequency", "AvgMonetary", "AvgOrderValue", "ChurnRate"]].copy()
    show["ChurnRate"] = show["ChurnRate"] * 100
    st.dataframe(show.round(1), width="stretch")
    st.markdown("**Actual 90-day churn rate by segment (%)**")
    st.bar_chart(show["ChurnRate"].sort_values(), horizontal=True)
    for name, (about, action) in SEGMENT_DESCRIPTIONS.items():
        st.markdown(f"- **{name}**: {about} *Action:* {action}")

# ------------------------------------------------------------------ model
with tab_model:
    st.subheader("How the churn model was validated")
    st.markdown(
        "- **Trained** on customers as of **13 Jun 2011** (label: no purchase by 10 Sep 2011).\n"
        "- **Model chosen** by 5-fold cross-validation on that training snapshot only.\n"
        "- **Tested once** on customers as of **11 Sep 2011** (label: no purchase by 9 Dec 2011), a later period the model never saw."
    )
    st.markdown("**Out-of-time test results**")
    st.dataframe(tables["test"].set_index("Model").style.format(precision=3, na_rep="–"), width="stretch")
    st.markdown("**5-fold cross-validation on the training snapshot (ROC-AUC)**")
    st.dataframe(tables["cv"].set_index("Model").round(3), width="stretch")
    st.markdown("**Permutation importance (drop in ROC-AUC when a feature is shuffled)**")
    st.bar_chart(tables["importance"].set_index("Feature")["Importance"], horizontal=True)
    st.caption(
        "Purchase frequency carries most of the signal; the other features are strongly correlated with it. "
        "The 20% of customers ranked riskiest churned at "
        f"{m['Churn rate in top 20%']:.0%} vs 43% overall."
    )
